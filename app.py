"""Streamlit front end for the store-item demand forecast.

Run with:  streamlit run app.py
"""
import time

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import forecasting as fc

st.set_page_config(page_title="Store Item Demand Forecasting", page_icon="📈", layout="wide")

# Categorical slots 1 and 2 of the reference palette (validated CVD-safe as a pair).
ACTUAL = "#257de0"
PREDICTED = "#f47230"
ALL = "All"


# --------------------------------------------------------------------------
# Cached loaders
# --------------------------------------------------------------------------
@st.cache_data(show_spinner="Loading sales data…")
def load_raw():
    return fc.load_raw()


@st.cache_resource(show_spinner=False)
def load_features(seed):
    train, test = load_raw()
    return fc.load_or_build_features(seed, train, test)


def get_features(seed):
    cached = (fc.CACHE_DIR / f"features_v{fc.FEATURE_VERSION}_seed{seed}.parquet").exists()
    msg = ("Loading cached features…" if cached else
           "Building lag / rolling / EWM features. This takes a few minutes the first time "
           "and is cached afterwards…")
    with st.spinner(msg):
        return load_features(seed)


def _token(name):
    path = fc.MODEL_DIR / name
    return path.stat().st_mtime if path.exists() else None


@st.cache_resource(show_spinner=False)
def validation_run(token):
    return fc.load_validation_run() if token else None


@st.cache_data(show_spinner=False)
def final_run(token):
    return fc.load_final_run() if token else None


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def filter_rows(df, store, item):
    if store != ALL:
        df = df[df["store"] == store]
    if item != ALL:
        df = df[df["item"] == item]
    return df


def daily_totals(df, store, item, value_cols):
    return filter_rows(df, store, item).groupby("date", as_index=False)[value_cols].sum()


def selection_label(store, item):
    s = "all stores" if store == ALL else f"store {store}"
    i = "all items" if item == ALL else f"item {item}"
    return f"{i}, {s}"


def smape_by(val_out, key):
    return pd.Series({k: fc.smape(g["pred"], g["sales"]) for k, g in val_out.groupby(key)})


def style(fig, y_title, height=360, legend=True):
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=10 if not legend else 40, b=10),
        hovermode="x unified",
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title=None),
        yaxis_title=y_title,
        barcornerradius=4,
        bargap=0.25,
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="rgba(128,128,128,0.18)", zeroline=False, rangemode="tozero")
    return fig


def add_line(fig, x, y, name, color, dash=None, fmt=",.1f"):
    fig.add_trace(go.Scatter(
        x=x, y=y, name=name, mode="lines",
        line=dict(color=color, width=2, dash=dash),
        hovertemplate=f"%{{y:{fmt}}}",
    ))


def bar_chart(x, y, y_title, hover_x, fmt=",.1f", horizontal=False, height=320):
    if horizontal:
        trace = go.Bar(x=y, y=x, orientation="h", marker_color=ACTUAL,
                       hovertemplate=f"%{{y}}: %{{x:{fmt}}}<extra></extra>")
    else:
        trace = go.Bar(x=x, y=y, marker_color=ACTUAL,
                       hovertemplate=f"{hover_x} %{{x}}: %{{y:{fmt}}}<extra></extra>")
    fig = style(go.Figure(trace), y_title, height=height, legend=False)
    fig.update_layout(hovermode="closest")
    if horizontal:
        fig.update_layout(xaxis_title=y_title, yaxis_title=None)
        fig.update_yaxes(autorange="reversed", rangemode="normal", gridcolor="rgba(0,0,0,0)")
        fig.update_xaxes(showgrid=True, gridcolor="rgba(128,128,128,0.18)")
    else:
        fig.update_xaxes(type="category", title=hover_x.capitalize())
    return fig


def show(fig):
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def progress_callback(bar, total, every=25):
    def _cb(env):
        i = env.iteration + 1
        if i % every and i != env.end_iteration:
            return
        scores = {name: value for _, name, value, *_ in env.evaluation_result_list}
        text = f"Iteration {i:,} of up to {total:,}"
        if "SMAPE" in scores:
            text += f" · validation SMAPE {scores['SMAPE']:.3f}"
        bar.progress(min(i / total, 1.0), text=text)
    return _cb


# --------------------------------------------------------------------------
# Page
# --------------------------------------------------------------------------
train_raw, test_raw = load_raw()

st.title("Store Item Demand Forecasting")
st.caption(
    f"LightGBM forecast of daily sales for {train_raw['item'].nunique()} items across "
    f"{train_raw['store'].nunique()} stores. History runs "
    f"{train_raw['date'].min():%b %Y} – {train_raw['date'].max():%b %Y}; the forecast covers "
    f"{test_raw['date'].min():%d %b} – {test_raw['date'].max():%d %b %Y}."
)

with st.sidebar:
    st.header("Model settings")
    with st.form("params"):
        num_leaves = st.slider("Leaves per tree (num_leaves)", 4, 64, fc.DEFAULT_PARAMS["num_leaves"])
        max_depth = st.slider("Max tree depth (max_depth)", 2, 12, fc.DEFAULT_PARAMS["max_depth"])
        learning_rate = st.select_slider(
            "Learning rate", options=[0.005, 0.01, 0.02, 0.05, 0.1, 0.2],
            value=fc.DEFAULT_PARAMS["learning_rate"])
        feature_fraction = st.slider(
            "Feature fraction", 0.3, 1.0, fc.DEFAULT_PARAMS["feature_fraction"], 0.05,
            help="Share of features sampled for each tree.")
        num_boost_round = st.number_input(
            "Max boosting rounds", 100, 20000, fc.DEFAULT_NUM_BOOST_ROUND, step=500)
        early_stopping = st.number_input(
            "Early stopping rounds", 10, 2000, fc.DEFAULT_EARLY_STOPPING, step=50,
            help="Stop when validation error has not improved for this many rounds.")
        seed = st.number_input(
            "Lag-feature noise seed", 0, 10_000, 42,
            help="Changing this rebuilds the features (a few minutes).")
        train_clicked = st.form_submit_button("Train & validate", type="primary",
                                              width="stretch")
    st.caption(
        "Training uses 2013–2016 and is scored on Jan–Mar 2017 with SMAPE "
        "(lower is better). Defaults match the original notebook.")

c1, c2, _ = st.columns([1, 1, 4])
store = c1.selectbox("Store", [ALL] + sorted(train_raw["store"].unique().tolist()))
item = c2.selectbox("Item", [ALL] + sorted(train_raw["item"].unique().tolist()))
label = selection_label(store, item)

# ---- Training (runs before the tabs so they show the new results) -------
if train_clicked:
    params = {
        **fc.DEFAULT_PARAMS,
        "num_leaves": int(num_leaves),
        "max_depth": int(max_depth),
        "learning_rate": float(learning_rate),
        "feature_fraction": float(feature_fraction),
    }
    with st.status("Training validation model…", expanded=True) as status:
        df = get_features(int(seed))
        st.write(f"{len(fc.feature_columns(df))} features ready.")
        bar = st.progress(0.0, text="Starting…")
        t = time.time()
        model, history, val_out = fc.train_validation_model(
            df, params, int(num_boost_round), int(early_stopping),
            callback=progress_callback(bar, int(num_boost_round)))
        meta = fc.save_validation_run(model, history, val_out, params, int(num_boost_round),
                                      int(early_stopping), time.time() - t, seed=int(seed))
        bar.progress(1.0, text=f"Done: best iteration {meta['best_iteration']:,}")
        status.update(label=f"Validation SMAPE {meta['val_smape']:.3f} "
                            f"(best iteration {meta['best_iteration']:,}, "
                            f"{meta['train_seconds']:.0f}s)",
                      state="complete", expanded=False)

tab_data, tab_val, tab_imp, tab_fc = st.tabs(
    ["Explore data", "Validation", "Feature importance", "2018 forecast"])

# ---- Explore -------------------------------------------------------------
with tab_data:
    sales = daily_totals(train_raw, store, item, ["sales"])
    by_year = sales.groupby(sales["date"].dt.year)["sales"].sum()
    growth = by_year.loc[2017] / by_year.loc[2016] - 1

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total units sold", f"{sales['sales'].sum():,.0f}")
    m2.metric("Average per day", f"{sales['sales'].mean():,.1f}")
    m3.metric("Busiest day", f"{sales.loc[sales['sales'].idxmax(), 'date']:%d %b %Y}")
    m4.metric("2017 vs 2016", f"{growth:+.1%}")

    st.subheader(f"Sales over time · {label}")
    freq = st.radio("Granularity", ["Daily", "Weekly", "Monthly"], index=1, horizontal=True,
                    label_visibility="collapsed")
    rule = {"Daily": "D", "Weekly": "W", "Monthly": "MS"}[freq]
    series = sales.set_index("date")["sales"].resample(rule).sum()
    if freq == "Weekly":  # drop partial weeks at the edges
        series = series.iloc[1:-1]
    fig = go.Figure()
    add_line(fig, series.index, series.values, "Units sold", ACTUAL, fmt=",.0f")
    show(style(fig, f"Units sold ({freq.lower()})", legend=False))

    weekday_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                   "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    by_dow = sales.groupby(sales["date"].dt.day_of_week)["sales"].mean()
    by_month = sales.groupby(sales["date"].dt.month)["sales"].mean()

    left, right = st.columns(2)
    with left:
        st.subheader("Average daily sales by weekday")
        show(bar_chart([weekday_names[d] for d in by_dow.index], by_dow.values,
                       "Units per day", "weekday"))
    with right:
        st.subheader("Average daily sales by month")
        show(bar_chart([month_names[m - 1] for m in by_month.index], by_month.values,
                       "Units per day", "month"))

    left, right = st.columns(2)
    with left:
        st.subheader("Total sales by store" + ("" if item == ALL else f" · item {item}"))
        rows = train_raw if item == ALL else train_raw[train_raw["item"] == item]
        totals = rows.groupby("store")["sales"].sum()
        show(bar_chart(totals.index, totals.values, "Units sold", "store", fmt=",.0f"))
    with right:
        st.subheader("Total sales by item" + ("" if store == ALL else f" · store {store}"))
        rows = train_raw if store == ALL else train_raw[train_raw["store"] == store]
        totals = rows.groupby("item")["sales"].sum()
        show(bar_chart(totals.index, totals.values, "Units sold", "item", fmt=",.0f"))

val = validation_run(_token("validation_meta.json"))

# ---- Validation ----------------------------------------------------------
with tab_val:
    if val is None:
        st.info("No model trained yet. Pick settings in the sidebar and click **Train & validate**.")
    else:
        model, history, val_out, meta = val
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Validation SMAPE (all series)", f"{meta['val_smape']:.3f}")
        sel = filter_rows(val_out, store, item)
        m2.metric(f"SMAPE · {label}", f"{fc.smape(sel['pred'], sel['sales']):.3f}")
        m3.metric("Best iteration", f"{meta['best_iteration']:,}")
        m4.metric("Training time", f"{meta['train_seconds']:.0f}s")
        p = meta["params"]
        st.caption(
            f"Trained {meta['trained_at'].replace('T', ' ')} · num_leaves {p['num_leaves']}, "
            f"max_depth {p['max_depth']}, learning_rate {p['learning_rate']}, "
            f"feature_fraction {p['feature_fraction']} · {meta['n_features']} features · "
            f"seed {meta.get('seed', 42)}")

        st.subheader(f"Actual vs predicted, Jan–Mar 2017 · {label}")
        daily = daily_totals(val_out, store, item, ["sales", "pred"])
        fig = go.Figure()
        add_line(fig, daily["date"], daily["sales"], "Actual", ACTUAL)
        add_line(fig, daily["date"], daily["pred"], "Predicted", PREDICTED)
        show(style(fig, "Units sold per day"))

        st.subheader("Learning curve")
        curve = pd.Series(history["valid"]["SMAPE"], index=range(1, len(history["valid"]["SMAPE"]) + 1))
        fig = go.Figure()
        add_line(fig, curve.index, curve.values, "Validation SMAPE", ACTUAL, fmt=".3f")
        fig.add_vline(x=meta["best_iteration"], line=dict(color="gray", width=1, dash="dot"),
                      annotation_text=f"best {meta['best_iteration']:,}",
                      annotation_position="top left")
        fig = style(fig, "Validation SMAPE", legend=False)
        fig.update_yaxes(range=[curve.min() * 0.97, curve.min() * 1.5], rangemode="normal")
        fig.update_xaxes(title="Boosting iteration")
        show(fig)
        st.caption("Y axis is zoomed to the converged range; early iterations sit above it.")

        left, right = st.columns(2)
        with left:
            st.subheader("Error by store")
            s = smape_by(val_out, "store")
            show(bar_chart(s.index, s.values, "SMAPE", "store", fmt=".2f"))
        with right:
            st.subheader("Error by item")
            s = smape_by(val_out, "item")
            show(bar_chart(s.index, s.values, "SMAPE", "item", fmt=".2f"))

# ---- Feature importance --------------------------------------------------
with tab_imp:
    if val is None:
        st.info("Train a model first to see which features it relies on.")
    else:
        imp = fc.feature_importance(val[0])
        top_n = st.slider("Features shown", 5, min(60, len(imp)), 20)
        top = imp.head(top_n)
        st.subheader(f"Top {top_n} features by share of total gain")
        show(bar_chart(top["feature"], top["gain"], "Share of total gain (%)", "feature",
                       fmt=".2f", horizontal=True, height=max(320, 22 * top_n)))
        with st.expander("All features"):
            st.dataframe(
                imp.rename(columns={"feature": "Feature", "split": "Splits", "gain": "Gain (%)"}),
                hide_index=True, width="stretch",
                column_config={"Gain (%)": st.column_config.NumberColumn(format="%.3f")})

# ---- Forecast ------------------------------------------------------------
with tab_fc:
    if val is None:
        st.info("Train & validate a model first. The final model reuses its settings and best "
                "iteration count.")
    else:
        vmeta = val[3]
        if st.button("Generate 2018 forecast", type="primary",
                     help=f"Retrains on all data through 2017 for {vmeta['best_iteration']:,} "
                          "rounds using the validated settings."):
            with st.status("Training final model on 2013–2017…", expanded=True) as status:
                df = get_features(int(vmeta.get("seed", 42)))
                bar = st.progress(0.0, text="Starting…")
                t = time.time()
                final_model, forecast = fc.train_final_model(
                    df, vmeta["params"], vmeta["best_iteration"],
                    callback=progress_callback(bar, vmeta["best_iteration"]))
                fc.save_final_run(final_model, forecast, vmeta["params"], vmeta["best_iteration"],
                                  time.time() - t, seed=int(vmeta.get("seed", 42)),
                                  validation_trained_at=vmeta["trained_at"])
                status.update(label=f"Forecast ready ({time.time() - t:.0f}s)", state="complete",
                              expanded=False)

        final = final_run(_token("final_meta.json"))
        if final is None:
            st.info("No forecast yet. Click **Generate 2018 forecast**.")
        else:
            forecast, fmeta = final
            if fmeta.get("validation_trained_at") != vmeta["trained_at"]:
                st.warning("This forecast was made with an earlier model. Click **Generate 2018 "
                           "forecast** to refresh it with the current settings.")

            fsel = daily_totals(forecast, store, item, ["sales"])
            hist = daily_totals(train_raw, store, item, ["sales"])
            last_year = hist[(hist["date"] >= "2017-01-01") & (hist["date"] < "2017-04-01")]
            change = fsel["sales"].sum() / last_year["sales"].sum() - 1

            m1, m2, m3 = st.columns(3)
            m1.metric("Forecast units, Jan–Mar 2018", f"{fsel['sales'].sum():,.0f}")
            m2.metric("Forecast average per day", f"{fsel['sales'].mean():,.1f}")
            m3.metric("vs Jan–Mar 2017 actual", f"{change:+.1%}")

            st.subheader(f"Daily sales: 2017 actual and 2018 Q1 forecast · {label}")
            recent = hist[hist["date"] >= "2017-01-01"]
            fig = go.Figure()
            add_line(fig, recent["date"], recent["sales"], "Actual", ACTUAL)
            add_line(fig, fsel["date"], fsel["sales"], "Forecast", PREDICTED)
            show(style(fig, "Units sold per day"))

            with st.expander(f"Forecast table · {label}"):
                st.dataframe(fsel.rename(columns={"date": "Date", "sales": "Forecast units"}),
                             hide_index=True, width="stretch",
                             column_config={
                                 "Date": st.column_config.DateColumn(format="ddd D MMM YYYY"),
                                 "Forecast units": st.column_config.NumberColumn(format="%.1f")})

            d1, d2, _ = st.columns([1, 1, 2])
            d1.download_button(
                "Download Kaggle submission (id, sales)",
                forecast[["id", "sales"]].to_csv(index=False), "submission.csv", "text/csv",
                width="stretch")
            d2.download_button(
                "Download full forecast",
                forecast.to_csv(index=False, date_format="%Y-%m-%d"), "forecast.csv", "text/csv",
                width="stretch")
            st.caption(f"Final model trained {fmeta['trained_at'].replace('T', ' ')} for "
                       f"{fmeta['num_boost_round']:,} rounds in {fmeta['train_seconds']:.0f}s.")
