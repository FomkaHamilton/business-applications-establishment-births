"""
Helper for Addendum 6 stream D (pre_analysis_plan_addendum_6.md, item D):
the panel, the national BED series and a general version of the Phase 5
forecast loop that also supports the D1 benchmark variants (no state
indicators, rolling window, excluded training quarters, BIC lag order,
two-step national + deviation).

The loop applies the common procedure: pooled OLS with a constant, refit
for each target quarter t on rows whose own target quarter is t - 3 or
earlier, state and quarter-of-year indicators (dropped-first dummies, as in
run_phase5_evaluation.build_design). With the default options it reproduces
run_phase5_evaluation.expanding_window_predict exactly (checked in
run_addendum6_d_select.py).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

from run_phase5_evaluation import (
    ALL_QUARTERS,
    LABEL_LAG_MIN,
    PROCESSED_DIR,
    TARGET,
    qdate,
)

NSA = "Not seasonally adjusted"
EVAL_FIRST_YEAR, EVAL_LAST_YEAR = 2010, 2025
# Addendum 3 / make_live_forecasts.py: training labels with target year in
# 2020-2022 are set to missing (the rows' lagged features are kept).
EXCLUDED_YEARS = (2020, 2022)
US_BIRTHS_SERIES = "BDU0000000000000000120007LQ5"  # BED U.S. total, NSA births, level (thousands)


def load_panel() -> pd.DataFrame:
    """NSA forecast panel with own lags 3..8 of births_yoy rebuilt on the
    complete state-quarter grid (lags 3-5 checked against the committed
    columns) and the quarter code qd."""
    fc = pd.read_csv(PROCESSED_DIR / "forecast_dataset.csv")
    df = fc[fc["seasonal_adj"] == NSA].copy()
    df["qd"] = qdate(df["year"], df["quarter"])
    df = df.sort_values(["geo", "qd"]).reset_index(drop=True)
    span = df.groupby("geo")["qd"].agg(["min", "max", "size"])
    if not ((span["max"] - span["min"] + 1) == span["size"]).all():
        raise RuntimeError("panel is not a complete quarterly grid")
    g = df.groupby("geo")[TARGET]
    for lag in range(1, 9):
        name = f"own_lag{lag}"
        df[name] = g.shift(lag)
    for lag in (3, 4, 5):
        a, b = df[f"own_lag{lag}"].to_numpy(float), df[f"births_yoy_lag{lag}"].to_numpy(float)
        if not np.allclose(a, b, rtol=0, atol=1e-15, equal_nan=True):
            raise RuntimeError(f"rebuilt own lag {lag} differs from forecast_dataset.csv")
    return df


def national_births() -> pd.DataFrame:
    """BED U.S. total NSA establishment births (thousands, as published in
    the BED series BDU0000000000000000120007LQ5) and its YoY log change,
    on a complete quarter grid, with lags 1..8."""
    bed = pd.read_csv(PROCESSED_DIR / "bed_state_establishment_births_deaths.csv", dtype={"state_code": str})
    us = bed[(bed["series_id"] == US_BIRTHS_SERIES)][["year", "quarter", "value"]].dropna()
    us["qd"] = qdate(us["year"], us["quarter"])
    grid = pd.DataFrame({"qd": np.arange(us["qd"].min(), us["qd"].max() + 1)})
    us = grid.merge(us, on="qd", how="left")
    us["year"], us["quarter"] = (us["qd"] - 1) // 4, (us["qd"] - 1) % 4 + 1
    logv = np.log(us["value"].where(us["value"] > 0))
    us["nat_yoy"] = logv - logv.shift(4)
    for lag in range(1, 9):
        us[f"nat_lag{lag}"] = us["nat_yoy"].shift(lag)
    return us.rename(columns={"value": "us_births_thousands"})


def design(df: pd.DataFrame, cols: list[str], states: list[str] | None, include_quarter: bool) -> pd.DataFrame:
    """Regressors + quarter dummies (q2-q4) + state dummies (all but the
    first state), matching run_phase5_evaluation.build_design's column order."""
    parts = [df[cols].astype(float)]
    if include_quarter:
        q = pd.Categorical(df["quarter_target"] if "quarter_target" in df else df["quarter"],
                           categories=ALL_QUARTERS)
        qd = pd.get_dummies(q, prefix="q", drop_first=True).astype(float)
        qd.index = df.index
        parts.append(qd)
    if states is not None:
        s = pd.Categorical(df["geo"], categories=states)
        sd = pd.get_dummies(s, prefix="st", drop_first=True).astype(float)
        sd.index = df.index
        parts.append(sd)
    return pd.concat(parts, axis=1)


def ols_fit(X: pd.DataFrame, y: np.ndarray):
    return sm.OLS(y, sm.add_constant(X.to_numpy(float), has_constant="add")).fit()


def ols_predict(res, X: pd.DataFrame) -> np.ndarray:
    return res.predict(sm.add_constant(X.to_numpy(float), has_constant="add"))


def train_rows(df: pd.DataFrame, t: int, window: int | None, start_qd: int | None = None) -> pd.Series:
    """Rows usable as training for target quarter t: own target quarter
    <= t - 3; with window=W only the W most recent such target quarters
    (t - 3 - W + 1 .. t - 3); with start_qd, only target quarters >= start_qd."""
    top = t - LABEL_LAG_MIN
    m = df["qd"] <= top
    if window is not None:
        m &= df["qd"] >= top - window + 1
    if start_qd is not None:
        m &= df["qd"] >= start_qd
    return m


def forecast_loop(
    df: pd.DataFrame,
    cols: list[str],
    label_col: str,
    states: list[str] | None,
    eval_q: list[int],
    include_quarter: bool = True,
    window: int | None = None,
    start_qd: int | None = None,
    min_train: int = 50,
) -> pd.DataFrame:
    """One forecast per row with target quarter t in eval_q; label_col is
    the training label (it may be masked, e.g. for excluded years).
    states=None drops the state indicators."""
    out = []
    for t in sorted(eval_q):
        tr = df[train_rows(df, t, window, start_qd)].dropna(subset=cols + [label_col])
        te = df[df["qd"] == t].dropna(subset=cols)
        if len(tr) < min_train or len(te) == 0:
            continue
        Xtr = design(tr, cols, states, include_quarter)
        Xte = design(te, cols, states, include_quarter).reindex(columns=Xtr.columns, fill_value=0)
        res = ols_fit(Xtr, tr[label_col].to_numpy(float))
        o = te[["geo", "year", "quarter", "qd"]].copy()
        o["prediction"] = ols_predict(res, Xte)
        o["train_n"] = len(tr)
        out.append(o)
    return pd.concat(out, ignore_index=True)


def bic_order_loop(
    df: pd.DataFrame, states: list[str], eval_q: list[int], orders=(1, 2, 3, 4), first_lag: int = 3
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """D1(e): at each origin choose p in orders by BIC (statsmodels OLS .bic)
    with own lags first_lag..first_lag+p-1, state and quarter indicators.
    BIC is compared on a common training sample (rows with all lags up to
    the largest order); the chosen model is then fit on its own full
    training sample (as the common procedure does) and used to forecast.
    Ties go to the smaller order."""
    maxcols = [f"own_lag{first_lag + j}" for j in range(max(orders))]
    out, chosen = [], []
    for t in sorted(eval_q):
        common = df[train_rows(df, t, None)].dropna(subset=maxcols + [TARGET])
        bics = {}
        for p in orders:
            cols = [f"own_lag{first_lag + j}" for j in range(p)]
            bics[p] = ols_fit(design(common, cols, states, True), common[TARGET].to_numpy(float)).bic
        p_star = min(orders, key=lambda p: (bics[p], p))
        cols = [f"own_lag{first_lag + j}" for j in range(p_star)]
        o = forecast_loop(df, cols, TARGET, states, [t])
        o["ar_order"] = p_star
        out.append(o)
        chosen.append({"qd": t, "year": (t - 1) // 4, "quarter": (t - 1) % 4 + 1, "ar_order": p_star,
                       "bic_common_n": len(common), **{f"bic_p{p}": bics[p] for p in orders}})
    return pd.concat(out, ignore_index=True), pd.DataFrame(chosen)
