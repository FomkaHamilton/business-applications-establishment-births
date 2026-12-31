"""
Pre-analysis plan Addendum 6, section F (pre_analysis_plan_addendum_6.md):
state versus national information. Not pre-specified (chosen after the main,
over-time, Addendum 5 and audit results were known). Item F3 (two-step
forecast) is in a separate script; it depends on benchmark D1(f).

  F1. Nested test: benchmark + national application growth (N) against
      N + the state's deviation from national growth (N+D). Clark-West
      (primary) and squared/absolute error; leads 0 and 3; by period.
  F2. Relative errors: forecasts and actuals demeaned by their cross-state
      mean in each quarter; MSE of the relative errors for the benchmark,
      the state-applications model, the national model (N) and N+D.
  F4. Heterogeneous slopes: the state-applications model with a random
      slope on applications by state (linear mixed model, statsmodels
      MixedLM), refit at each origin; leads 0 and 3; by period.
  F5. Share of the benchmark's MSE due to the cross-state mean error, by
      period. Descriptive.

Definitions reused, not re-derived:
  - national application growth = YoY log change of the NSA U.S. total of
    all applications (BA_BA, geo "US"), quarterly sums with all three
    months, exactly as Addendum 5 item G1 (run_addendum5.item_g1); the
    national-model forecasts are checked against a5_G1_predictions.csv;
  - the benchmark and the state-applications model (all applications,
    leads 0 and 3) are the committed over-time forecasts in
    phase5x_overtime_predictions.csv (pred_benchmark, pred_econ_h0/h3).

All inference uses a6_inference.standard_comparison.

Outputs (outputs/tables/):
  a6_F1_predictions.csv, a6_F1_nested_test.csv
  a6_F2_relative_mse.csv, a6_F2_comparisons.csv
  a6_F4_predictions.csv, a6_F4_origins.csv, a6_F4_comparisons.csv
  a6_F5_error_decomposition.csv

Usage (from src/analysis):
    PYTHONUTF8=1 python run_addendum6_f.py
"""

from __future__ import annotations

import time
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.regression.mixed_linear_model import MixedLM
from statsmodels.tools.sm_exceptions import ConvergenceWarning

from a6_inference import DESCRIPTIVE_PERIODS, PERIODS, standard_comparison
from run_addendum5 import NSA, quarterly_yoy_lags
from run_phase5_evaluation import (
    BENCHMARK_COLS,
    KEYS,
    LABEL_LAG_MIN,
    PROCESSED_DIR,
    TABLE_DIR,
    TARGET,
    build_design,
    expanding_window_predict,
    fit_predict_ols,
    qdate,
)

LEADS = [0, 3]
EVAL_START_YEAR = 2010
BOUNDARY_TOL = 1e-8  # random-slope variance / residual variance below this = boundary (pre-stated)


# ---------------------------------------------------------------- helpers

def period_subset(df: pd.DataFrame, y0: int, y1: int) -> pd.DataFrame:
    return df[(df["year"] >= y0) & (df["year"] <= y1)]


def compare_by_period(df: pd.DataFrame, target: str, ref: str, model: str, kinds: list[str],
                      meta: dict) -> list[dict]:
    rows = []
    for pname, y0, y1 in PERIODS:
        sub = period_subset(df, y0, y1)
        for kind in kinds:
            r = standard_comparison(sub, target, ref, model, kind, descriptive=pname in DESCRIPTIVE_PERIODS)
            rows.append({**meta, "period": pname, "kind": kind, "reference": ref, "model": model, **r})
    return rows


def load_panel() -> tuple[pd.DataFrame, list[str], list[int]]:
    fc = pd.read_csv(PROCESSED_DIR / "forecast_dataset.csv")
    states = sorted(fc["geo"].unique())
    nsa = fc[fc["seasonal_adj"] == NSA].copy()
    qd = qdate(nsa["year"], nsa["quarter"])
    eval_q = sorted(qd[nsa["year"] >= EVAL_START_YEAR].unique())
    # National application growth: identical construction to run_addendum5.item_g1.
    bfs = pd.read_csv(PROCESSED_DIR / "bfs_state_applications.csv")
    us = bfs[(bfs["series"] == "BA_BA") & (bfs["seasonal_adj"] == NSA) & (bfs["geo"] == "US")]
    nat = quarterly_yoy_lags(us, "NAT").drop(columns="geo")
    df = nsa.merge(nat, on=["year", "quarter"], how="left")
    for h in LEADS:
        df[f"DEV_yoy_lag{h}"] = df[f"BA_BA_yoy_lag{h}"] - df[f"NAT_yoy_lag{h}"]
    return df, states, eval_q


# ---------------------------------------------------------------- F1

def item_f1(df: pd.DataFrame, states: list[str], eval_q: list[int], over: pd.DataFrame) -> pd.DataFrame:
    preds = over[KEYS + [TARGET, "pred_benchmark", "pred_econ_h0", "pred_econ_h3"]].copy()
    for h in LEADS:
        for name, cols in [("N", [f"NAT_yoy_lag{h}"]), ("ND", [f"NAT_yoy_lag{h}", f"DEV_yoy_lag{h}"])]:
            p = expanding_window_predict(df, BENCHMARK_COLS + cols, TARGET, states, fit_predict_ols,
                                         eval_quarters=eval_q)
            preds = preds.merge(p[KEYS + ["prediction"]].rename(columns={"prediction": f"pred_{name}_h{h}"}),
                                on=KEYS, how="left")

    # Check: N must reproduce the committed Addendum 5 G1 national forecasts.
    g1 = pd.read_csv(TABLE_DIR / "a5_G1_predictions.csv")
    chk = preds.merge(g1[KEYS + ["pred_NAT_h0", "pred_NAT_h3", "pred_BA_h0", "pred_BA_h3"]], on=KEYS)
    diffs = {f"N_h{h}": float(np.max(np.abs(chk[f"pred_N_h{h}"] - chk[f"pred_NAT_h{h}"]))) for h in LEADS}
    diffs.update({f"econ_h{h}_vs_G1_BA": float(np.max(np.abs(chk[f"pred_econ_h{h}"] - chk[f"pred_BA_h{h}"])))
                  for h in LEADS})
    if len(chk) != len(g1) or len(preds) != len(g1) or max(diffs.values()) > 1e-9 or preds.isna().any().any():
        raise RuntimeError(f"F1 reproduction check failed: rows {len(chk)}/{len(g1)}, diffs {diffs}")
    print(f"[F1] check passed: national model reproduces a5_G1_predictions.csv on {len(chk)} rows "
          f"(max abs diff {max(diffs.values()):.1e})", flush=True)
    preds.to_csv(TABLE_DIR / "a6_F1_predictions.csv", index=False)

    rows = []
    for h in LEADS:
        rows += compare_by_period(preds, TARGET, f"pred_N_h{h}", f"pred_ND_h{h}", ["cw", "mse", "mae"],
                                  {"item": "F1", "lead": h, "comparison": "N+D vs N"})
    out = pd.DataFrame(rows)
    out.to_csv(TABLE_DIR / "a6_F1_nested_test.csv", index=False)
    return preds


# ---------------------------------------------------------------- F2

def demean(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = df[KEYS].copy()
    g = df.groupby(["year", "quarter"])
    for c in cols:
        out[c] = df[c] - g[c].transform("mean")
    return out


def item_f2(preds: pd.DataFrame) -> None:
    model_cols = {"benchmark": "pred_benchmark"}
    for h in LEADS:
        model_cols.update({f"state_apps_h{h}": f"pred_econ_h{h}", f"national_h{h}": f"pred_N_h{h}",
                           f"N+D_h{h}": f"pred_ND_h{h}"})
    cols = [TARGET] + list(model_cols.values())
    # Every quarter must have all 51 states for each column before demeaning.
    counts = preds.groupby(["year", "quarter"])[cols].count()
    if not (counts == 51).all().all():
        raise RuntimeError("F2: unbalanced quarter")
    dm = demean(preds, cols)

    levels = []
    for pname, y0, y1 in PERIODS:
        sub = period_subset(dm, y0, y1)
        for label, c in model_cols.items():
            e = sub[TARGET] - sub[c]
            levels.append({"period": pname, "model": label, "column": c, "n": len(e),
                           "relative_mse": float((e**2).mean()), "relative_mae": float(e.abs().mean())})
    pd.DataFrame(levels).to_csv(TABLE_DIR / "a6_F2_relative_mse.csv", index=False)

    rows = []
    for h in LEADS:
        pairs = [("state apps vs benchmark", "pred_benchmark", f"pred_econ_h{h}"),
                 ("national vs benchmark", "pred_benchmark", f"pred_N_h{h}"),
                 ("state apps vs national", f"pred_N_h{h}", f"pred_econ_h{h}"),
                 ("N+D vs N", f"pred_N_h{h}", f"pred_ND_h{h}")]
        for label, ref, model in pairs:
            rows += compare_by_period(dm, TARGET, ref, model, ["mse", "mae"],
                                      {"item": "F2", "lead": h, "comparison": label, "errors": "relative"})
    pd.DataFrame(rows).to_csv(TABLE_DIR / "a6_F2_comparisons.csv", index=False)


# ---------------------------------------------------------------- F4

def fit_mixed_origin(train: pd.DataFrame, test: pd.DataFrame, app: str, states: list[str]) -> dict:
    feats = BENCHMARK_COLS + [app]
    X_tr = sm.add_constant(build_design(train, feats, states), has_constant="add")
    X_te = sm.add_constant(build_design(test, feats, states), has_constant="add").reindex(
        columns=X_tr.columns, fill_value=0)
    info = {"n_train": len(train), "n_test": len(test), "converged": False, "fallback": True,
            "error": "", "warnings": "", "slope_var": np.nan, "scale": np.nan, "fe_slope": np.nan,
            "blup_sd": np.nan, "boundary": np.nan, "pred": None, "ols_pred": None}
    # Sanity: the same fixed-effects design fitted by OLS is the pooled model.
    info["ols_pred"] = sm.OLS(train[TARGET].values, X_tr.values).fit().predict(X_te.values)
    with warnings.catch_warnings(record=True) as wlist:
        warnings.simplefilter("always")
        try:
            res = MixedLM(train[TARGET].values, X_tr.values, groups=train["geo"].values,
                          exog_re=train[[app]].values).fit(reml=True)
        except Exception as exc:  # noqa: BLE001 - pre-stated rule: any exception -> fallback
            info["error"] = f"{type(exc).__name__}: {exc}"
            res = None
    info["warnings"] = " | ".join(sorted({str(w.message)[:80] for w in wlist
                                          if issubclass(w.category, (ConvergenceWarning, RuntimeWarning, UserWarning))}))
    if res is None:
        return info
    info["converged"] = bool(res.converged)
    fe = np.asarray(res.fe_params, float)
    re = res.random_effects
    blup = np.array([float(np.asarray(re[g])[0]) if g in re else np.nan for g in test["geo"]])
    pred = X_te.values @ fe + test[app].values * blup
    info["slope_var"] = float(np.asarray(res.cov_re)[0, 0])
    info["scale"] = float(res.scale)
    info["fe_slope"] = float(fe[list(X_tr.columns).index(app)])
    info["blup_sd"] = float(np.std([float(np.asarray(v)[0]) for v in re.values()]))
    info["boundary"] = bool(info["slope_var"] < BOUNDARY_TOL * info["scale"])
    ok = info["converged"] and np.all(np.isfinite(fe)) and np.all(np.isfinite(blup)) and np.all(np.isfinite(pred))
    if ok:
        info["fallback"] = False
        info["pred"] = pred
    return info


def item_f4(df: pd.DataFrame, states: list[str], eval_q: list[int], over: pd.DataFrame) -> None:
    d = df.copy()
    d["qd"] = qdate(d["year"], d["quarter"])
    pred_tab = over[KEYS + [TARGET, "pred_benchmark", "pred_econ_h0", "pred_econ_h3"]].copy()
    origin_rows = []
    max_ols_diff = 0.0
    for h in LEADS:
        app = f"BA_BA_yoy_lag{h}"
        feats = BENCHMARK_COLS + [app]
        col = f"pred_mixed_h{h}"
        pieces = []
        for t in eval_q:
            train = d[d["qd"] <= t - LABEL_LAG_MIN].dropna(subset=feats + [TARGET])
            test = d[d["qd"] == t].dropna(subset=feats)
            if len(train) < 50 or len(test) == 0:
                continue
            t0 = time.time()
            info = fit_mixed_origin(train, test, app, states)
            out = test[KEYS].copy()
            committed = test[KEYS].merge(over[KEYS + [f"pred_econ_h{h}"]], on=KEYS, how="left")[f"pred_econ_h{h}"].values
            max_ols_diff = max(max_ols_diff, float(np.max(np.abs(info["ols_pred"] - committed))))
            out[col] = committed if info["fallback"] else info["pred"]
            pieces.append(out)
            origin_rows.append({"lead": h, "year": (t - 1) // 4, "quarter": (t - 1) % 4 + 1,
                                **{k: v for k, v in info.items() if k not in ("pred", "ols_pred")},
                                "seconds": round(time.time() - t0, 2)})
        pred_tab = pred_tab.merge(pd.concat(pieces), on=KEYS, how="left")
        o = pd.DataFrame([r for r in origin_rows if r["lead"] == h])
        print(f"[F4] lead {h}: {len(o)} origins, not converged/failed (fallback) {int(o['fallback'].sum())}, "
              f"boundary {int(o['boundary'].fillna(False).sum())}", flush=True)
    if max_ols_diff > 1e-9:
        raise RuntimeError(f"F4: fixed-effects design by OLS does not reproduce pred_econ (max diff {max_ols_diff})")
    print(f"[F4] check passed: OLS on the MixedLM fixed-effects design reproduces committed pred_econ_h0/h3 "
          f"(max abs diff {max_ols_diff:.1e})", flush=True)
    if pred_tab.isna().any().any():
        raise RuntimeError("F4: missing predictions")
    pred_tab.to_csv(TABLE_DIR / "a6_F4_predictions.csv", index=False)
    pd.DataFrame(origin_rows).to_csv(TABLE_DIR / "a6_F4_origins.csv", index=False)

    rows = []
    for h in LEADS:
        rows += compare_by_period(pred_tab, TARGET, f"pred_econ_h{h}", f"pred_mixed_h{h}", ["mse", "mae"],
                                  {"item": "F4", "lead": h, "comparison": "mixed vs pooled state apps"})
        rows += compare_by_period(pred_tab, TARGET, "pred_benchmark", f"pred_mixed_h{h}", ["mse", "mae"],
                                  {"item": "F4", "lead": h, "comparison": "mixed vs benchmark"})
    pd.DataFrame(rows).to_csv(TABLE_DIR / "a6_F4_comparisons.csv", index=False)


# ---------------------------------------------------------------- F5

def item_f5(over: pd.DataFrame) -> None:
    e = over[KEYS].assign(err=over[TARGET] - over["pred_benchmark"])
    rows = []
    for pname, y0, y1 in PERIODS:
        sub = period_subset(e, y0, y1)
        qm = sub.groupby(["year", "quarter"])["err"].agg(["mean", "count"])
        mse = float((sub["err"] ** 2).mean())
        # Balanced panel (51 states every quarter), so MSE = mean_t(ebar_t^2) + mean_t(within-quarter variance).
        mean_sq = float((qm["mean"] ** 2).mean())
        rows.append({"item": "F5", "period": pname, "n": len(sub), "n_quarters": len(qm),
                     "states_per_quarter_min": int(qm["count"].min()), "states_per_quarter_max": int(qm["count"].max()),
                     "benchmark_mse": mse, "mean_sq_cross_state_mean_error": mean_sq,
                     "share_cross_state_mean": mean_sq / mse,
                     "squared_bias": float(sub["err"].mean() ** 2),
                     "share_squared_bias": float(sub["err"].mean() ** 2) / mse})
    pd.DataFrame(rows).to_csv(TABLE_DIR / "a6_F5_error_decomposition.csv", index=False)


# ---------------------------------------------------------------- main

def show(df: pd.DataFrame, cols: list[str]) -> None:
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(df[cols].round(4).to_string(index=False))


def main() -> None:
    t0 = time.time()
    df, states, eval_q = load_panel()
    over = pd.read_csv(TABLE_DIR / "phase5x_overtime_predictions.csv")
    if len(over) != 51 * len(eval_q):
        raise RuntimeError("unexpected over-time prediction table size")

    preds = item_f1(df, states, eval_q, over)
    item_f2(preds)
    item_f5(over)
    item_f4(df, states, eval_q, over)

    pc = ["period", "lead", "kind", "n_quarters", "gain_pct", "two_way_p", "wcb_p", "fixedb_p", "ewc_p", "qtz_p",
          "significant_conservative"]
    f1 = pd.read_csv(TABLE_DIR / "a6_F1_nested_test.csv")
    print("\n[F1] N+D vs N (gain % of N's loss):")
    show(f1[f1["kind"].isin(["cw", "mse"])], pc)
    f2 = pd.read_csv(TABLE_DIR / "a6_F2_comparisons.csv")
    print("\n[F2] relative-error comparisons (squared error):")
    show(f2[f2["kind"] == "mse"], ["comparison"] + pc)
    f4 = pd.read_csv(TABLE_DIR / "a6_F4_comparisons.csv")
    print("\n[F4] mixed model (squared error):")
    show(f4[f4["kind"] == "mse"], ["comparison"] + pc)
    print("\n[F5]")
    show(pd.read_csv(TABLE_DIR / "a6_F5_error_decomposition.csv"),
         ["period", "n_quarters", "benchmark_mse", "share_cross_state_mean", "share_squared_bias"])
    print(f"\nDone in {time.time() - t0:.0f} s.", flush=True)


if __name__ == "__main__":
    main()
