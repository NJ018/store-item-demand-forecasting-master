# Store Item Demand Forecasting with LightGBM

Forecasts daily sales of 50 items across 10 stores for January–March 2018, using five years
of history (2013–2017) from the Kaggle
[Store Item Demand Forecasting Challenge](https://www.kaggle.com/competitions/demand-forecasting-kernels-only).
The model is LightGBM trained on lag, rolling-mean and exponentially weighted features, and
a Streamlit app lets you explore the data, train and validate the model, and download the
forecast.

## Project layout

| Path | What it is |
|---|---|
| `app.py` | Streamlit front end |
| `forecasting.py` | The pipeline: feature engineering, training, validation, forecasting. Also runs from the command line. |
| `deman_forecasting.py` | The original exploratory script this project grew from, kept for reference. It also needs `matplotlib` and `seaborn`. |
| `datasets/train.csv`, `datasets/test.csv` | Kaggle data: `date, store, item, sales` and `id, date, store, item` |
| `cache/` | Built features, cached as Parquet (created on first run) |
| `models/` | Saved models, validation results, `forecast.csv` and `submission.csv` (created on first run) |

## Setup

Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On macOS, LightGBM needs the OpenMP runtime: `brew install libomp`. On Apple Silicon this
must be the native Homebrew in `/opt/homebrew`; an Intel Homebrew running under Rosetta installs
an Intel library that LightGBM cannot load.

## Run the app

```bash
streamlit run app.py
```

Then open http://localhost:8501.

1. **Explore data**: sales over time and by weekday, month, store and item. Use the Store
   and Item pickers at the top to drill into one series or look at the totals.
2. **Validation**: set model parameters in the sidebar and click **Train & validate**. The
   model trains on 2013–2016 and is scored on January–March 2017. It shows overall and
   per-selection SMAPE, actual vs predicted, the learning curve, and error by store and item.
3. **Feature importance**: the features the model relies on most, ranked by gain.
4. **2018 forecast**: click **Generate 2018 forecast** to retrain on all data with the
   validated settings, then view the forecast and download `submission.csv`.

The first training run builds the features (under a minute on an Apple Silicon Mac). They are
cached in `cache/`, so later runs skip this step. With the default settings, validation training
takes about 3½ minutes and the final model about 4. Lower **Max boosting rounds** for quicker
experiments. Trained runs are saved in `models/` and reload when the app restarts.

## Run without the app

```bash
python forecasting.py                 # original settings: up to 10,000 rounds, early stopping 200
python forecasting.py --rounds 2000   # quicker run
```

This writes the same files to `models/`, including the Kaggle-format `models/submission.csv`.

## How the model works

- **Target**: `log1p(sales)`, converted back with `expm1` for predictions.
- **Calendar features**: month, day of month/year, ISO week, weekday, weekend and
  month-start/end flags.
- **Lag features**: sales 91–728 days back, per store–item. The shortest lag is 91 days, so
  every feature is available across the whole 90-day forecast window without feeding
  predictions back in. A little random noise is added to lags and rolling means to reduce
  overfitting, as in the original script.
- **Rolling and EWM features**: triangular-window rolling means over 365 and 546 days, and
  exponentially weighted means at five smoothing levels and nine lags.
- **One-hot encoding** of store, item, weekday and month.
- **Validation**: train before 2017, validate on 2017 Q1 with SMAPE, the competition metric,
  and early stopping. The final model retrains on all data for the best iteration count.

With the default settings the validation SMAPE on January–March 2017 is about 13.52, matching
the original script. The original script reports a Kaggle score of 12.88 SMAPE for its
submission.

## Credits

Built on the original analysis in
[ugursaricam/store-item-demand-forecasting](https://github.com/ugursaricam/store-item-demand-forecasting).
