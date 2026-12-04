"""Reusable forecasting pipeline used by the Streamlit app (app.py).

Mirrors the feature engineering and LightGBM setup in deman_forecasting.py,
updated for current pandas / LightGBM APIs. Can also be run on its own:

    python forecasting.py            # validate, train final model, write submission
    python forecasting.py --rounds 2000
"""
import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "datasets"
MODEL_DIR = ROOT / "models"
CACHE_DIR = ROOT / "cache"

# Bump when build_features changes so stale cached features are not reused.
FEATURE_VERSION = 2

LAGS = [91, 98, 105, 112, 119, 126, 182, 364, 546, 728]
ROLL_WINDOWS = [365, 546]
EWM_ALPHAS = [0.95, 0.9, 0.8, 0.7, 0.5]
EWM_LAGS = [91, 98, 105, 112, 180, 270, 365, 546, 728]

VAL_START, VAL_END = "2017-01-01", "2017-04-01"

DEFAULT_PARAMS = {
    "objective": "regression",
    "metric": "mae",
    "num_leaves": 10,
    "learning_rate": 0.02,
    "feature_fraction": 0.8,
    "max_depth": 5,
    "verbose": -1,
    "num_threads": -1,
}
DEFAULT_NUM_BOOST_ROUND = 10000
DEFAULT_EARLY_STOPPING = 200


def load_raw():
    train = pd.read_csv(DATA_DIR / "train.csv", parse_dates=["date"])
    test = pd.read_csv(DATA_DIR / "test.csv", parse_dates=["date"])
    return train, test


# --------------------------------------------------------------------------
# Feature engineering
# --------------------------------------------------------------------------
def create_date_features(df):
    df["month"] = df.date.dt.month
    df["day_of_month"] = df.date.dt.day
    df["day_of_year"] = df.date.dt.day_of_year
    df["week_of_year"] = df.date.dt.isocalendar().week.astype(int)
    df["day_of_week"] = df.date.dt.day_of_week
    df["year"] = df.date.dt.year
    df["is_wknd"] = (df.date.dt.day_of_week >= 5).astype(int)  # Sat/Sun
    df["is_month_start"] = df.date.dt.is_month_start.astype(int)
    df["is_month_end"] = df.date.dt.is_month_end.astype(int)
    return df


def _noise(rng, n):
    return rng.normal(scale=1.6, size=n)


def build_features(train, test, seed=42):
    """Concatenate train/test and add date, lag, rolling-mean and EWM features."""
    rng = np.random.default_rng(seed)
    df = pd.concat([train, test], ignore_index=True)
    df = create_date_features(df)
    df = df.sort_values(["store", "item", "date"]).reset_index(drop=True)

    grouped = df.groupby(["store", "item"])["sales"]
    new_cols = {}
    for lag in LAGS:
        new_cols[f"sales_lag_{lag}"] = grouped.shift(lag) + _noise(rng, len(df))
    for window in ROLL_WINDOWS:
        new_cols[f"sales_roll_mean_{window}"] = grouped.transform(
            lambda x: x.shift(1).rolling(window=window, min_periods=10, win_type="triang").mean()
        ) + _noise(rng, len(df))
    for alpha in EWM_ALPHAS:
        for lag in EWM_LAGS:
            name = f"sales_ewm_alpha_{str(alpha).replace('.', '')}_lag_{lag}"
            new_cols[name] = grouped.transform(lambda x: x.shift(lag).ewm(alpha=alpha).mean())

    df = pd.concat([df, pd.DataFrame(new_cols).astype("float32")], axis=1)
    df = pd.get_dummies(df, columns=["store", "item", "day_of_week", "month"], dtype="uint8")
    df["sales"] = np.log1p(df["sales"])
    return df


def load_or_build_features(seed=42, train=None, test=None):
    """Return the feature frame, reading it from cache/ when it was built before."""
    path = CACHE_DIR / f"features_v{FEATURE_VERSION}_seed{seed}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    if train is None or test is None:
        train, test = load_raw()
    df = build_features(train, test, seed=seed)
    CACHE_DIR.mkdir(exist_ok=True)
    df.to_parquet(path, index=False)
    return df


def feature_columns(df):
    return [c for c in df.columns if c not in ("date", "id", "sales", "year")]


# --------------------------------------------------------------------------
# Metric
# --------------------------------------------------------------------------
def smape(preds, target):
    preds, target = np.asarray(preds), np.asarray(target)
    n = len(preds)
    mask = ~((preds == 0) & (target == 0))
    preds, target = preds[mask], target[mask]
    return 200 * np.sum(np.abs(preds - target) / (np.abs(preds) + np.abs(target))) / n


def lgbm_smape(preds, train_data):
    labels = train_data.get_label()
    return "SMAPE", smape(np.expm1(preds), np.expm1(labels)), False


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------
def train_validation_model(df, params, num_boost_round, early_stopping_rounds, callback=None):
    """Train on data before 2017 and validate on 2017 Q1."""
    cols = feature_columns(df)
    train = df.loc[df["date"] < VAL_START]
    val = df.loc[(df["date"] >= VAL_START) & (df["date"] < VAL_END)]

    lgbtrain = lgb.Dataset(train[cols], label=train["sales"], feature_name=cols)
    lgbval = lgb.Dataset(val[cols], label=val["sales"], reference=lgbtrain, feature_name=cols)

    history = {}
    callbacks = [
        lgb.early_stopping(early_stopping_rounds, verbose=False),
        lgb.record_evaluation(history),
    ]
    if callback is not None:
        callbacks.append(callback)

    model = lgb.train(
        params,
        lgbtrain,
        num_boost_round=num_boost_round,
        valid_sets=[lgbval],
        valid_names=["valid"],
        feval=lgbm_smape,
        callbacks=callbacks,
    )
    val_pred = np.expm1(model.predict(val[cols], num_iteration=model.best_iteration))
    val_out = val[["date", "sales"]].copy()
    val_out["sales"] = np.expm1(val_out["sales"])
    val_out["pred"] = val_pred
    val_out["store"] = _undummy(val, "store")
    val_out["item"] = _undummy(val, "item")
    return model, history, val_out.reset_index(drop=True)


def train_final_model(df, params, num_boost_round, callback=None):
    """Train on all labelled data and predict 2018 Q1."""
    cols = feature_columns(df)
    train = df.loc[df["sales"].notna()]
    test = df.loc[df["sales"].isna()]
    model = lgb.train(params, lgb.Dataset(train[cols], label=train["sales"], feature_name=cols),
                      num_boost_round=num_boost_round,
                      callbacks=[callback] if callback is not None else None)
    preds = np.expm1(model.predict(test[cols]))
    out = pd.DataFrame({
        "id": test["id"].astype("int64").values,
        "date": test["date"].values,
        "store": _undummy(test, "store"),
        "item": _undummy(test, "item"),
        "sales": preds,
    })
    return model, out.sort_values("id").reset_index(drop=True)


def _undummy(df, prefix):
    """Recover the original id column (e.g. store) from its one-hot columns."""
    cols = [c for c in df.columns if c.startswith(prefix + "_")]
    ids = np.array([int(c.split("_")[-1]) for c in cols])
    return ids[df[cols].to_numpy().argmax(axis=1)]


def feature_importance(model):
    gain = model.feature_importance("gain")
    return (
        pd.DataFrame({
            "feature": model.feature_name(),
            "split": model.feature_importance("split"),
            "gain": 100 * gain / gain.sum(),
        })
        .sort_values("gain", ascending=False)
        .reset_index(drop=True)
    )


# --------------------------------------------------------------------------
# Persisting runs (so the app does not retrain on every reload)
# --------------------------------------------------------------------------
def save_validation_run(model, history, val_out, params, num_boost_round, early_stopping_rounds,
                        seconds, seed=42):
    MODEL_DIR.mkdir(exist_ok=True)
    model.save_model(MODEL_DIR / "validation_model.txt", num_iteration=model.best_iteration)
    val_out.to_parquet(MODEL_DIR / "validation_predictions.parquet", index=False)
    (MODEL_DIR / "validation_history.json").write_text(json.dumps(history))
    meta = {
        "params": params,
        "num_boost_round": num_boost_round,
        "early_stopping_rounds": early_stopping_rounds,
        "best_iteration": int(model.best_iteration),
        "val_smape": float(smape(val_out["pred"], val_out["sales"])),
        "n_features": len(model.feature_name()),
        "train_seconds": round(seconds, 1),
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "feature_version": FEATURE_VERSION,
        "seed": seed,
    }
    (MODEL_DIR / "validation_meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def load_validation_run():
    """Return (model, history, val_out, meta) or None if nothing has been trained yet."""
    meta_path = MODEL_DIR / "validation_meta.json"
    if not meta_path.exists():
        return None
    meta = json.loads(meta_path.read_text())
    model = lgb.Booster(model_file=str(MODEL_DIR / "validation_model.txt"))
    history = json.loads((MODEL_DIR / "validation_history.json").read_text())
    val_out = pd.read_parquet(MODEL_DIR / "validation_predictions.parquet")
    return model, history, val_out, meta


def save_final_run(model, forecast, params, num_boost_round, seconds, seed=42,
                   validation_trained_at=None):
    MODEL_DIR.mkdir(exist_ok=True)
    model.save_model(MODEL_DIR / "final_model.txt")
    forecast.to_csv(MODEL_DIR / "forecast.csv", index=False)
    forecast[["id", "sales"]].to_csv(MODEL_DIR / "submission.csv", index=False)
    meta = {
        "params": params,
        "num_boost_round": num_boost_round,
        "train_seconds": round(seconds, 1),
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "seed": seed,
        "validation_trained_at": validation_trained_at,
    }
    (MODEL_DIR / "final_meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def load_final_run():
    """Return (forecast, meta) or None if no final model has been trained yet."""
    meta_path = MODEL_DIR / "final_meta.json"
    if not meta_path.exists():
        return None
    forecast = pd.read_csv(MODEL_DIR / "forecast.csv", parse_dates=["date"])
    return forecast, json.loads(meta_path.read_text())


# --------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rounds", type=int, default=DEFAULT_NUM_BOOST_ROUND,
                        help="maximum boosting rounds for the validation model")
    parser.add_argument("--early-stopping", type=int, default=DEFAULT_EARLY_STOPPING)
    parser.add_argument("--seed", type=int, default=42, help="seed for the lag-feature noise")
    args = parser.parse_args()

    t = time.time()
    df = load_or_build_features(seed=args.seed)
    print(f"Features ready: {df.shape[0]:,} rows x {len(feature_columns(df))} features "
          f"({time.time() - t:.0f}s)")

    def log_every(env, every=500):
        if (env.iteration + 1) % every == 0:
            scores = ", ".join(f"{name} {value:.4f}" for _, name, value, *_ in env.evaluation_result_list)
            print(f"  [{env.iteration + 1}] {scores}")

    params = dict(DEFAULT_PARAMS)
    t = time.time()
    model, history, val_out = train_validation_model(df, params, args.rounds, args.early_stopping,
                                                     callback=log_every)
    meta = save_validation_run(model, history, val_out, params, args.rounds, args.early_stopping,
                               time.time() - t, seed=args.seed)
    print(f"Validation SMAPE (2017 Q1): {meta['val_smape']:.4f} at iteration "
          f"{meta['best_iteration']} ({meta['train_seconds']:.0f}s)")

    t = time.time()
    final_model, forecast = train_final_model(df, params, meta["best_iteration"])
    save_final_run(final_model, forecast, params, meta["best_iteration"], time.time() - t,
                   seed=args.seed, validation_trained_at=meta["trained_at"])
    print(f"Wrote {MODEL_DIR / 'submission.csv'} ({len(forecast):,} rows, {time.time() - t:.0f}s)")


if __name__ == "__main__":
    main()
