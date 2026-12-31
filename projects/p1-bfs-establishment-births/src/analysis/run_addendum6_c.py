"""
Pre-analysis plan Addendum 6, items C1-C5 (pre_analysis_plan_addendum_6.md,
"C. Is the over-time pattern robust?"). Not pre-specified (see the addendum's
status section); the decision rules R2 and R5 were fixed before this ran.

  C1. Quarter-level decomposition of the committed over-time forecasts.
  C2. Giacomini-Rossi (2010) Fluctuation test, with a simulated Bonferroni
      critical value.
  C3. Over-time run with targets free of the 2020 base effect:
      (a) QoQ log change of SA births / SA applications;
      (b) eight-quarter log change of NSA births / NSA applications.
  C4. Evaluation-sample exclusions on the committed forecasts.
  C5. Over-time run extended back to target quarters 2008Q3-2009Q4.

Inputs: committed processed data and the committed prediction tables
(phase5x_overtime_predictions.csv, phase5_predictions.csv,
rq2_predictions.csv, a5_E_pbf_predictions.csv). Inference from a6_inference.

Usage (from src/analysis):
    PYTHONUTF8=1 python run_addendum6_c.py
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from a6_inference import DESCRIPTIVE_PERIODS, PERIODS, nw_lrv, pooled_series, standard_comparison
from run_phase5_evaluation import (
    BENCHMARK_COLS,
    KEYS,
    LABEL_LAG_MIN,
    PROCESSED_DIR,
    TABLE_DIR,
    TARGET,
    expanding_window_predict,
    fit_predict_ols,
    qdate,
)

NSA, SA = "Not seasonally adjusted", "Seasonally adjusted"
EVAL_START, EVAL_END = qdate(2010, 1), qdate(2025, 4)
EVAL_Q = list(range(EVAL_START, EVAL_END + 1))  # 64 target quarters

# C2 constants (addendum, item C2).
FLUCT_M = 20
FLUCT_NW_LAGS = 3            # Newey-West weights 1 - j/4, j = 1..3
GR_CV_5 = 3.012              # Giacomini-Rossi Table 1, mu = 0.3, two-sided 5%
GR_CHECK_TOL = 0.02
BONF_LEVEL = 0.01            # 0.05 / 5 tests, two-sided
SIM_DRAWS = 100_000
SIM_STEPS = 12_800           # mu*N is an integer for mu = 0.3 (3,840) and 20/64 (4,000)
SIM_SEED = 20261231
SIM_BATCH = 250

C1_MODELS = ["BA_h0", "BA_h3", "HBA_h0", "HBA_h3", "WBA_h0", "WBA_h3", "CBA_h0", "CBA_h3", "PBF_h0"]
C2_MODELS = ["BA_h0", "BA_h3", "HBA_h0", "HBA_h3", "PBF_h0"]
C4_MODELS = [f"BA_h{h}" for h in range(5)]
SERIES_COLS = {"BA": "BA_BA", "HBA": "BA_HBA", "WBA": "BA_WBA", "CBA": "BA_CBA"}


def qlabel(qd) -> str:
    qd = int(qd)
    return f"{(qd - 1) // 4}Q{(qd - 1) % 4 + 1}"


def period_rows(df: pd.DataFrame, y0: int, y1: int) -> pd.DataFrame:
    return df[(df["year"] >= y0) & (df["year"] <= y1)]


def compare_periods(df: pd.DataFrame, target: str, models: list[str], kinds: list[str],
                    periods=PERIODS, **extra) -> list[dict]:
    rows = []
    for name, y0, y1 in periods:
        sub = period_rows(df, y0, y1)
        for m in models:
            for kind in kinds:
                r = standard_comparison(sub, target, "pred_benchmark", f"pred_{m}", kind,
                                        descriptive=name in DESCRIPTIVE_PERIODS)
                rows.append({**extra, "period": name, "model": m, "statistic": kind, **r})
    return rows


def maxdiff(a: pd.Series, b: pd.Series) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if not np.array_equal(np.isnan(a), np.isnan(b)):
        return np.inf
    return float(np.nanmax(np.abs(a - b)))


# ---------------------------------------------------------------- committed forecasts

def load_committed() -> tuple[pd.DataFrame, list[dict]]:
    """One frame with the committed over-time forecasts: all applications
    (phase5x), HBA/WBA/CBA (rq2), Census projections (a5_E). Checks that the
    files share the same rows, actuals and benchmark."""
    ba = pd.read_csv(TABLE_DIR / "phase5x_overtime_predictions.csv")
    rq2 = pd.read_csv(TABLE_DIR / "rq2_predictions.csv")
    pbf = pd.read_csv(TABLE_DIR / "a5_E_pbf_predictions.csv")
    over = ba.rename(columns={f"pred_econ_h{h}": f"pred_BA_h{h}" for h in range(5)})
    checks = []
    for name, other, cols in [
        ("rq2_predictions.csv", rq2, [TARGET, "pred_benchmark"] + [f"pred_BA_h{h}" for h in range(5)]),
        ("a5_E_pbf_predictions.csv", pbf, [TARGET, "pred_benchmark"]),
    ]:
        m = over[KEYS + cols].merge(other[KEYS + cols], on=KEYS, suffixes=("", "_o"))
        d = max(maxdiff(m[c], m[f"{c}_o"]) for c in cols)
        checks.append({"check": f"phase5x vs {name}: rows, actuals, benchmark (and BA)", "rows_matched": len(m),
                       "rows_expected": len(over), "max_abs_diff": d})
        if len(m) != len(over) or d > 1e-12:
            raise RuntimeError(f"committed files disagree: {name} ({len(m)} rows, max diff {d})")
    keep = [f"pred_{s}_h{h}" for s in ["HBA", "WBA", "CBA"] for h in range(5)]
    over = over.merge(rq2[KEYS + keep], on=KEYS, how="left").merge(
        pbf[KEYS + [f"pred_PBF_h{h}" for h in range(5)]], on=KEYS, how="left")
    over["qd"] = qdate(over["year"], over["quarter"])
    return over.sort_values(["qd", "geo"]).reset_index(drop=True), checks


# ---------------------------------------------------------------- C1

def item_c1(over: pd.DataFrame) -> None:
    qrows, lrows = [], []
    for m in C1_MODELS:
        e_b2 = (over[TARGET] - over["pred_benchmark"]) ** 2
        e_m2 = (over[TARGET] - over[f"pred_{m}"]) ** 2
        base = over[KEYS + ["qd"]].assign(d=e_b2 - e_m2, b=e_b2)
        if base[["d", "b"]].isna().any().any():
            raise RuntimeError(f"C1: missing values for {m}")
        for name, y0, y1 in PERIODS:
            sub = period_rows(base, y0, y1)
            sum_d, sum_b = sub["d"].sum(), sub["b"].sum()
            gain = 100 * sum_d / sum_b
            q = sub.groupby("qd").agg(R=("d", "mean"), bench_msq=("b", "mean"), n=("d", "size"),
                                      sum_d=("d", "sum")).reset_index()
            for r in q.itertuples():
                qrows.append({"model": m, "period": name, "quarter": qlabel(r.qd), "n_states": r.n,
                              "mean_sq_err_diff_R": r.R, "benchmark_mean_sq_err": r.bench_msq,
                              "contribution_pct_of_period_benchmark_mse": 100 * r.sum_d / sum_b,
                              "share_of_period_net_gain": r.sum_d / sum_d,
                              "period_gain_pct": gain})
            loq = {qlabel(qd): 100 * (sum_d - g["d"].sum()) / (sum_b - g["b"].sum())
                   for qd, g in sub.groupby("qd")}
            los = {geo: 100 * (sum_d - g["d"].sum()) / (sum_b - g["b"].sum())
                   for geo, g in sub.groupby("geo")}
            loq_s, los_s = pd.Series(loq), pd.Series(los)
            top = q.loc[q["sum_d"].idxmax()]
            lrows.append({"model": m, "period": name, "n": len(sub), "n_quarters": sub["qd"].nunique(),
                          "gain_pct": gain,
                          "loqo_min_pct": loq_s.min(), "loqo_min_dropped": loq_s.idxmin(),
                          "loqo_max_pct": loq_s.max(), "loqo_max_dropped": loq_s.idxmax(),
                          "loso_min_pct": los_s.min(), "loso_min_dropped": los_s.idxmin(),
                          "loso_max_pct": los_s.max(), "loso_max_dropped": los_s.idxmax(),
                          "largest_quarter": qlabel(top["qd"]),
                          "largest_quarter_share_of_net_gain": top["sum_d"] / sum_d})
    pd.DataFrame(qrows).to_csv(TABLE_DIR / "a6_C1_quarterly.csv", index=False)
    l = pd.DataFrame(lrows)
    l.to_csv(TABLE_DIR / "a6_C1_leave_one_out.csv", index=False)
    print("\n[C1] Period gains (% of benchmark MSE) with leave-one-quarter/state-out ranges:")
    print(l[["model", "period", "gain_pct", "loqo_min_pct", "loqo_max_pct", "loso_min_pct", "loso_max_pct",
             "largest_quarter", "largest_quarter_share_of_net_gain"]].round(2).to_string(index=False))


# ---------------------------------------------------------------- C2

def simulate_fluctuation_cv() -> pd.DataFrame:
    """Limit of the two-sided Fluctuation statistic (GR 2010, eq. 3):
    sup_{tau in [mu, 1]} |B(tau) - B(tau - mu)| / sqrt(mu), standard Brownian
    motion on a SIM_STEPS grid. Both mu values use the same paths."""
    mus = {"0.3": 0.3, "20/64": FLUCT_M / 64}
    w = {k: int(round(v * SIM_STEPS)) for k, v in mus.items()}
    for k, v in mus.items():
        if abs(w[k] - v * SIM_STEPS) > 1e-9:
            raise RuntimeError("mu * steps must be an integer")
    rng = np.random.default_rng(SIM_SEED)
    out = {k: np.empty(SIM_DRAWS) for k in mus}
    dt = 1.0 / SIM_STEPS
    for s in range(0, SIM_DRAWS, SIM_BATCH):
        inc = rng.standard_normal((SIM_BATCH, SIM_STEPS)) * np.sqrt(dt)
        B = np.zeros((SIM_BATCH, SIM_STEPS + 1))
        np.cumsum(inc, axis=1, out=B[:, 1:])
        for k, mu in mus.items():
            out[k][s:s + SIM_BATCH] = np.abs(B[:, w[k]:] - B[:, :-w[k]]).max(axis=1) / np.sqrt(mu)
    rows = []
    for k, mu in mus.items():
        for level in [0.10, 0.05, 0.01]:
            rows.append({"mu": k, "mu_value": mu, "level_two_sided": level,
                         "simulated_cv": float(np.quantile(out[k], 1 - level)),
                         "draws": SIM_DRAWS, "steps": SIM_STEPS, "seed": SIM_SEED})
    return pd.DataFrame(rows)


def item_c2(over: pd.DataFrame) -> dict:
    sim = simulate_fluctuation_cv()
    sim_03 = float(sim[(sim["mu"] == "0.3") & (sim["level_two_sided"] == 0.05)]["simulated_cv"].iloc[0])
    check_ok = abs(sim_03 - GR_CV_5) <= GR_CHECK_TOL
    bonf = float(sim[(sim["mu"] == "20/64") & (sim["level_two_sided"] == BONF_LEVEL)]["simulated_cv"].iloc[0])
    sim["gr_table_cv5_mu0.3"] = GR_CV_5
    sim["check_abs_diff_mu0.3_5pct"] = abs(sim_03 - GR_CV_5)
    sim["check_passed"] = check_ok
    sim.to_csv(TABLE_DIR / "a6_C2_simulation.csv", index=False)
    bonf_cv = bonf if check_ok else np.nan
    print(f"\n[C2] Simulated 5% two-sided cv at mu=0.3: {sim_03:.4f} (table {GR_CV_5}); "
          f"check {'PASSED' if check_ok else 'FAILED'}; Bonferroni (0.01) cv at mu=20/64: {bonf:.4f}"
          + ("" if check_ok else " -- NOT USED"))

    paths, summ = [], []
    sub = over[(over["qd"] >= EVAL_START) & (over["qd"] <= EVAL_END)]
    for m in C2_MODELS:
        d = (sub[TARGET] - sub["pred_benchmark"]) ** 2 - (sub[TARGET] - sub[f"pred_{m}"]) ** 2
        R = pooled_series(sub, d)
        x = R.to_numpy()
        P = len(x)
        if P != 64:
            raise RuntimeError(f"C2: expected 64 quarters, got {P}")
        labels = [f"{y}Q{q}" for y, q in R.index]
        sig_c = np.sqrt(nw_lrv(x, FLUCT_NW_LAGS))                  # demeaned (primary)
        g = [np.dot(x[j:], x[:P - j]) / P for j in range(FLUCT_NW_LAGS + 1)]
        sig_u = np.sqrt(g[0] + 2 * sum((1 - j / (FLUCT_NW_LAGS + 1)) * g[j] for j in range(1, FLUCT_NW_LAGS + 1)))
        stats = []
        for s0 in range(P - FLUCT_M + 1):
            wm = x[s0:s0 + FLUCT_M].mean()
            F = np.sqrt(FLUCT_M) * wm / sig_c
            Fu = np.sqrt(FLUCT_M) * wm / sig_u
            stats.append((F, Fu))
            paths.append({"model": m, "window_start": labels[s0], "window_end": labels[s0 + FLUCT_M - 1],
                          "window_centre_gr": labels[s0 + FLUCT_M // 2], "window_mean_diff": wm,
                          "fluctuation_stat": F, "fluctuation_stat_uncentred_sigma": Fu})
        F = np.array([a for a, _ in stats])
        Fu = np.array([b for _, b in stats])
        i = int(np.argmax(np.abs(F)))
        summ.append({"model": m, "P": P, "m": FLUCT_M, "mu": FLUCT_M / P, "n_windows": len(F),
                     "sigma_nw3_demeaned": sig_c, "sigma_nw3_uncentred": sig_u,
                     "full_sample_mean_diff": x.mean(),
                     "max_abs_stat": float(np.abs(F[i])), "max_stat_signed": float(F[i]),
                     "argmax_window": f"{paths[-len(F) + i]['window_start']}-{paths[-len(F) + i]['window_end']}",
                     "min_stat": float(F.min()), "max_stat": float(F.max()),
                     "cv_5pct_gr_table": GR_CV_5, "reject_5pct": bool(np.abs(F).max() > GR_CV_5),
                     "cv_bonferroni_01": bonf_cv,
                     "reject_bonferroni": bool(np.abs(F).max() > bonf_cv) if check_ok else np.nan,
                     "n_windows_above_cv5": int((np.abs(F) > GR_CV_5).sum()),
                     "max_abs_stat_uncentred_sigma": float(np.abs(Fu).max()),
                     "reject_5pct_uncentred_sigma": bool(np.abs(Fu).max() > GR_CV_5)})
    pd.DataFrame(paths).to_csv(TABLE_DIR / "a6_C2_paths.csv", index=False)
    s = pd.DataFrame(summ)
    s.to_csv(TABLE_DIR / "a6_C2_summary.csv", index=False)
    print(s[["model", "max_abs_stat", "max_stat_signed", "argmax_window", "reject_5pct", "cv_bonferroni_01",
             "reject_bonferroni", "max_abs_stat_uncentred_sigma"]].round(3).to_string(index=False))
    return {"sim_03": sim_03, "check_ok": check_ok, "bonf": bonf}


# ---------------------------------------------------------------- C3

def build_change_frame(panel: pd.DataFrame, seasonal_adj: str, k: int, own_lags: list[int],
                       app_lags: list[int], series: list[str]) -> tuple[pd.DataFrame, list[str], dict]:
    """k-quarter log change of births (target 'y') and of quarterly
    application sums, with own lags of y and application lags, from the
    committed quarterly panel (quarterly sums require all three months)."""
    p = panel[(panel["seasonal_adj"] == seasonal_adj) & ~panel["geo"].isin(["US", "PR"])].copy()
    p = p.sort_values(["geo", "year", "quarter"]).reset_index(drop=True)
    p["qd"] = qdate(p["year"], p["quarter"])
    if not (p.groupby("geo")["qd"].diff().dropna() == 1).all():
        raise RuntimeError("panel has gaps")

    def chg(col):
        lv = np.log(p[col].where(p[col] > 0))
        return lv - lv.groupby(p["geo"]).shift(k)

    p["y"] = chg("births")
    own = [f"y_lag{l}" for l in own_lags]
    for l in own_lags:
        p[f"y_lag{l}"] = p.groupby("geo")["y"].shift(l)
    app = {}
    for s in series:
        p[f"{s}_chg"] = chg(s)
        for l in app_lags:
            p[f"{s}_chg_lag{l}"] = p.groupby("geo")[f"{s}_chg"].shift(l)
            app[(s, l)] = f"{s}_chg_lag{l}"
    p["quarter_target"] = p["quarter"]
    return p.drop(columns="qd"), own, app


def run_variant(df: pd.DataFrame, own: list[str], app: dict, include_quarter: bool,
                eval_q: list[int]) -> pd.DataFrame:
    merged = expanding_window_predict(df, own, "y", STATES, fit_predict_ols, include_quarter, eval_q)
    merged = merged[["geo", "state_name", "year", "quarter", "y", "prediction", "train_n"]].rename(
        columns={"prediction": "pred_benchmark", "train_n": "train_n_benchmark"})
    for (s, l), col in app.items():
        label = f"{s.removeprefix('BA_')}_h{l}"
        p = expanding_window_predict(df, own + [col], "y", STATES, fit_predict_ols, include_quarter, eval_q)
        if len(p) != len(merged):
            raise RuntimeError(f"{label}: {len(p)} rows vs benchmark {len(merged)}")
        merged = merged.merge(p[KEYS + ["prediction"]].rename(columns={"prediction": f"pred_{label}"}),
                              on=KEYS, how="left")
    return merged


def item_c3(panel: pd.DataFrame, fc_nsa: pd.DataFrame, over: pd.DataFrame) -> pd.DataFrame:
    series = ["BA_BA", "BA_HBA"]
    # Construction check: k = 4, NSA, own lags 3-5 with quarter indicators must
    # reproduce the committed features and over-time forecasts.
    chk_df, own4, app4 = build_change_frame(panel, NSA, 4, [3, 4, 5], [0, 3], ["BA_BA"])
    m = fc_nsa[KEYS + [TARGET, "births_yoy_lag3", "births_yoy_lag5", "BA_BA_yoy_lag0", "BA_BA_yoy_lag3"]].merge(
        chk_df[KEYS + ["y", "y_lag3", "y_lag5", "BA_BA_chg_lag0", "BA_BA_chg_lag3"]], on=KEYS)
    feat_diff = max(maxdiff(m[a], m[b]) for a, b in [(TARGET, "y"), ("births_yoy_lag3", "y_lag3"),
                                                      ("births_yoy_lag5", "y_lag5"),
                                                      ("BA_BA_yoy_lag0", "BA_BA_chg_lag0"),
                                                      ("BA_BA_yoy_lag3", "BA_BA_chg_lag3")])
    rep = run_variant(chk_df, own4, app4, True, EVAL_Q)
    mm = rep.merge(over[KEYS + ["pred_benchmark", "pred_BA_h0", "pred_BA_h3"]], on=KEYS, suffixes=("", "_c"))
    pred_diff = max(maxdiff(mm[c], mm[f"{c}_c"]) for c in ["pred_benchmark", "pred_BA_h0", "pred_BA_h3"])
    print(f"\n[C3] construction check (k=4 NSA): features max diff {feat_diff:.1e} over {len(m)} rows; "
          f"forecasts max diff {pred_diff:.1e} over {len(mm)} of {len(over)} rows")
    if len(m) != len(fc_nsa) or feat_diff > 1e-12 or len(mm) != len(over) or pred_diff > 1e-9:
        raise RuntimeError("C3 construction check failed")
    C3_CHECK.update({"c3_feature_max_diff": feat_diff, "c3_forecast_max_diff": pred_diff})

    variants = {
        "a_qoq_sa": dict(seasonal_adj=SA, k=1, own_lags=[3, 4, 5, 6], include_quarter=False),
        "b_8q_nsa": dict(seasonal_adj=NSA, k=8, own_lags=[3, 4, 5], include_quarter=True),
    }
    preds, rows = [], []
    for v, spec in variants.items():
        df, own, app = build_change_frame(panel, spec["seasonal_adj"], spec["k"], spec["own_lags"], [0, 3], series)
        merged = run_variant(df, own, app, spec["include_quarter"], EVAL_Q)
        nq = merged.groupby(["year", "quarter"]).size()
        print(f"  {v}: {len(merged)} state-quarters, {len(nq)} target quarters "
              f"(min {nq.min()} states), first-origin training rows {merged['train_n_benchmark'].min()}")
        preds.append(merged.assign(variant=v))
        rows += compare_periods(merged, "y", ["BA_h0", "BA_h3", "HBA_h0", "HBA_h3"], ["cw", "mse", "mae"],
                                variant=v)
    pd.concat(preds, ignore_index=True).rename(columns={"y": "actual"}).to_csv(
        TABLE_DIR / "a6_C3_predictions.csv", index=False)
    comp = pd.DataFrame(rows)
    comp.to_csv(TABLE_DIR / "a6_C3_comparisons.csv", index=False)

    acc = comp[comp["statistic"] == "mse"]
    r2b = []
    for v in variants:
        for mname in ["BA_h0", "BA_h3"]:
            g = acc[(acc["variant"] == v) & (acc["model"] == mname)].set_index("period")["gain_pct"]
            r2b.append({"variant": v, "model": mname, "gain_2010_19_pct": g["2010-19"],
                        "gain_2020_21_pct": g["2020-21"],
                        "r2b_holds": bool(g["2020-21"] > 0 and g["2020-21"] > g["2010-19"])})
    r2b = pd.DataFrame(r2b)
    r2b.to_csv(TABLE_DIR / "a6_C3_r2b.csv", index=False)
    print("[C3] squared-error gains by period (% of benchmark MSE):")
    print(acc.pivot_table(index=["variant", "model"], columns="period", values="gain_pct").round(2).to_string())
    print(r2b.round(3).to_string(index=False))
    return r2b


# ---------------------------------------------------------------- C4

def item_c4(over: pd.DataFrame) -> pd.DataFrame:
    test = pd.read_csv(TABLE_DIR / "phase5_predictions.csv")
    cols = ["births_yoy", "pred_benchmark"] + [f"pred_econ_h{h}" for h in range(5)]
    t = test[KEYS + cols].merge(
        over[KEYS + ["births_yoy", "pred_benchmark"] + [f"pred_BA_h{h}" for h in range(5)]].rename(
            columns={f"pred_BA_h{h}": f"pred_econ_h{h}" for h in range(5)}), on=KEYS, suffixes=("", "_o"))
    tw_diff = max(maxdiff(t[c], t[f"{c}_o"]) for c in cols)
    print(f"\n[C4] test window: phase5_predictions vs over-time 2023-25 rows: {len(t)} of {len(test)} matched, "
          f"max abs diff {tw_diff:.1e} (the 2023-25 period is the test window)")
    if len(t) != len(test) or tw_diff > 1e-12:
        raise RuntimeError("C4: test-window predictions differ from the over-time run")
    C3_CHECK["c4_testwindow_max_diff"] = tw_diff

    samples = {
        "full": over,
        "drop_TN": over[over["geo"] != "TN"],
        "drop_OR_WA": over[~over["geo"].isin(["OR", "WA"])],
        "drop_2025Q1_2025Q4": over[~over["qd"].isin([qdate(2025, 1), qdate(2025, 4)])],
    }
    rows = []
    for name, df in samples.items():
        rows += compare_periods(df, TARGET, C4_MODELS, ["cw", "mse", "mae"], sample=name)
    comp = pd.DataFrame(rows)
    comp.to_csv(TABLE_DIR / "a6_C4_comparisons.csv", index=False)

    full = comp[comp["sample"] == "full"].set_index(["period", "model", "statistic"])["gain_pct"]
    sc = comp[comp["sample"] != "full"].copy()
    sc["gain_full_pct"] = [full[(r.period, r.model, r.statistic)] for r in sc.itertuples()]
    sc["sign_change"] = np.sign(sc["gain_pct"]) != np.sign(sc["gain_full_pct"])
    sc = sc[["sample", "period", "model", "statistic", "n", "n_quarters", "gain_full_pct", "gain_pct", "sign_change",
             "wcb_p", "fixedb_p", "significant_conservative"]]
    sc.to_csv(TABLE_DIR / "a6_C4_sign_changes.csv", index=False)
    print("[C4] squared-error gains (% of benchmark MSE) by sample:")
    acc = comp[comp["statistic"] == "mse"]
    print(acc.pivot_table(index=["period", "model"], columns="sample", values="gain_pct").round(2).to_string())
    ch = sc[sc["sign_change"]]
    print(f"[C4] sign changes vs full sample: {len(ch)}")
    if len(ch):
        print(ch[["sample", "period", "model", "statistic", "gain_full_pct", "gain_pct"]].round(3).to_string(index=False))
    return sc


# ---------------------------------------------------------------- C5

def item_c5(fc_nsa: pd.DataFrame, over: pd.DataFrame) -> pd.DataFrame:
    eval_q = list(range(qdate(2008, 3), EVAL_END + 1))
    early = [q for q in eval_q if q < EVAL_START]
    df = fc_nsa.copy()
    df["qd"] = qdate(df["year"], df["quarter"])
    models = {"benchmark": BENCHMARK_COLS}
    for s, col in SERIES_COLS.items():
        for h in [0, 3]:
            models[f"{s}_h{h}"] = BENCHMARK_COLS + [f"{col}_yoy_lag{h}"]

    # Training-sample counts per origin, computed as expanding_window_predict does.
    counts = []
    for name, cols in models.items():
        for t in early:
            tr = df[df["qd"] <= t - LABEL_LAG_MIN].dropna(subset=cols + [TARGET])
            te = df[df["qd"] == t].dropna(subset=cols)
            counts.append({"model": name, "origin_target_quarter": qlabel(t), "train_rows": len(tr),
                           "train_quarters": tr["qd"].nunique(),
                           "first_train_quarter": qlabel(tr["qd"].min()) if len(tr) else "",
                           "last_train_quarter": qlabel(tr["qd"].max()) if len(tr) else "",
                           "test_rows": len(te), "skipped_by_len_lt_50": bool(len(tr) < 50 or len(te) == 0)})
    counts = pd.DataFrame(counts)
    counts.to_csv(TABLE_DIR / "a6_C5_training_counts.csv", index=False)

    merged = None
    for name, cols in models.items():
        p = expanding_window_predict(fc_nsa, cols, TARGET, STATES, fit_predict_ols, eval_quarters=eval_q)
        got = set(qdate(p["year"], p["quarter"]))
        if got != set(eval_q):
            raise RuntimeError(f"C5 {name}: origins silently dropped: {sorted(set(eval_q) - got)}")
        p = p.rename(columns={"prediction": f"pred_{name}", "train_n": f"train_n_{name}"})
        if merged is None:
            merged = p[["geo", "state_name", "year", "quarter", TARGET, f"pred_{name}", f"train_n_{name}"]]
        else:
            merged = merged.merge(p[KEYS + [f"pred_{name}", f"train_n_{name}"]], on=KEYS, how="left")
    merged["qd"] = qdate(merged["year"], merged["quarter"])

    # Reproduction of the committed 2010Q1+ forecasts.
    rep = []
    late = merged[merged["qd"] >= EVAL_START]
    for name in models:
        mm = late[KEYS + [f"pred_{name}"]].merge(over[KEYS + [f"pred_{name}"]], on=KEYS, suffixes=("", "_c"))
        src = ("phase5x_overtime_predictions.csv" if name in ("benchmark",) or name.startswith("BA_")
               else "rq2_predictions.csv")
        d = maxdiff(mm[f"pred_{name}"], mm[f"pred_{name}_c"])
        rep.append({"model": name, "committed_file": src, "rows_matched": len(mm), "rows_committed": len(over),
                    "max_abs_diff": d, "passed": bool(len(mm) == len(over) and d < 1e-9)})
    rep = pd.DataFrame(rep)
    rep.to_csv(TABLE_DIR / "a6_C5_reproduction.csv", index=False)
    print("\n[C5] reproduction of committed 2010Q1-2025Q4 forecasts:")
    print(rep.to_string(index=False))
    if not rep["passed"].all():
        raise RuntimeError("C5 reproduction failed")

    e = merged[merged["qd"] < EVAL_START].drop(columns="qd")
    e.to_csv(TABLE_DIR / "a6_C5_predictions.csv", index=False)
    rows = []
    for name in [m for m in models if m != "benchmark"]:
        for kind in ["mse", "mae"]:
            r = standard_comparison(e, TARGET, "pred_benchmark", f"pred_{name}", kind, descriptive=True)
            rows.append({"period": "2008-09", "model": name, "statistic": kind, **r})
        d = (e[TARGET] - e["pred_benchmark"]) ** 2 - (e[TARGET] - e[f"pred_{name}"]) ** 2
        R = pooled_series(e, d)
        bm = float(((e[TARGET] - e["pred_benchmark"]) ** 2).mean())
        for (y, q), v in R.items():
            rows.append({"period": f"{y}Q{q}", "model": name, "statistic": "mse_quarter",
                         "n": int(((e["year"] == y) & (e["quarter"] == q)).sum()),
                         "gain_pct": 100 * v / float(((e.loc[(e["year"] == y) & (e["quarter"] == q), TARGET]
                                                       - e.loc[(e["year"] == y) & (e["quarter"] == q),
                                                               "pred_benchmark"]) ** 2).mean()),
                         "contribution_pct_of_period_benchmark_mse": 100 * v / bm / len(R)})
    g = pd.DataFrame(rows)
    g.to_csv(TABLE_DIR / "a6_C5_gains.csv", index=False)
    print("[C5] training rows per origin (benchmark):",
          counts[counts["model"] == "benchmark"][["origin_target_quarter", "train_rows", "train_quarters"]]
          .to_string(index=False), sep="\n")
    print("[C5] 2008Q3-2009Q4 gains (% of benchmark loss), descriptive:")
    print(g[g["period"] == "2008-09"].pivot_table(index="model", columns="statistic", values="gain_pct")
          .round(2).to_string())
    return g


# ---------------------------------------------------------------- main

C3_CHECK: dict = {}
STATES: list[str] = []


def main() -> None:
    global STATES
    t0 = time.time()
    fc = pd.read_csv(PROCESSED_DIR / "forecast_dataset.csv")
    STATES = sorted(fc["geo"].unique())
    fc_nsa = fc[fc["seasonal_adj"] == NSA].copy()
    panel = pd.read_csv(PROCESSED_DIR / "analysis_panel_quarterly.csv")
    over, checks = load_committed()
    print(f"Committed over-time forecasts: {len(over)} state-quarters, {over['qd'].nunique()} quarters")

    item_c1(over)
    c2 = item_c2(over)
    r2b = item_c3(panel, fc_nsa, over)
    sc = item_c4(over)
    c5 = item_c5(fc_nsa, over)

    checks += [{"check": k, "max_abs_diff": v} for k, v in C3_CHECK.items()]
    pd.DataFrame(checks).to_csv(TABLE_DIR / "a6_C1_consistency_checks.csv", index=False)

    # Decision-rule inputs (factual).
    s2 = pd.read_csv(TABLE_DIR / "a6_C2_summary.csv").set_index("model")
    c5g = c5[(c5["period"] == "2008-09") & (c5["statistic"] == "mse")].set_index("model")["gain_pct"]
    print("\nDecision-rule inputs:")
    print(f"  R2(a) Fluctuation rejects at 5% for BA h0 / h3: {s2.loc['BA_h0', 'reject_5pct']} / "
          f"{s2.loc['BA_h3', 'reject_5pct']} (max |stat| {s2.loc['BA_h0', 'max_abs_stat']:.3f} / "
          f"{s2.loc['BA_h3', 'max_abs_stat']:.3f}; cv {GR_CV_5}); Bonferroni cv {c2['bonf']:.3f}")
    for r in r2b.itertuples():
        print(f"  R2(b) {r.variant} {r.model}: 2020-21 {r.gain_2020_21_pct:.2f}% vs 2010-19 "
              f"{r.gain_2010_19_pct:.2f}% -> {r.r2b_holds}")
    print(f"  R2(c) 2008-09 squared-error gain BA h0 {c5g['BA_h0']:.2f}%, BA h3 {c5g['BA_h3']:.2f}%")
    print(f"  R5 (C4) sign changes vs full sample: {int(sc['sign_change'].sum())} of {len(sc)}")
    print(f"\nDone in {time.time() - t0:.0f} s.")


if __name__ == "__main__":
    main()
