"""
Pre-analysis plan Addendum 6, items B1-B3 (pre_analysis_plan_addendum_6.md):
completing the pre-specified inference of the original plan (Sec. 6).

  B1. Inference sets (i) and (ii) (a6_inference.standard_comparison) for
      - the test window (2023Q1-2025Q4, phase5_predictions.csv): benchmark
        vs. all applications at leads 0-4, elastic net, random forest,
        gradient boosting, best ML and the combination ('cw' one-sided;
        'mse' and 'mae' two-sided); every model (benchmark included) vs. the
        no-change forecast (prediction 0, as in run_addendum5.item_a) on
        'mse' and 'mae'. Holm across the plan's primary family (econ_h0,
        econ_h3, best_ml; Clark-West), separately for the wild-bootstrap p
        and the fixed-b p (and the two-way p, as a reproduction check).
      - the over-time run: all applications (phase5x_overtime_predictions),
        HBA/WBA/CBA (rq2_predictions) and Census projections
        (a5_E_pbf_predictions), leads 0-4, vs. the benchmark ('cw', 'mse'),
        in 2010-19, 2020-21, 2022 (descriptive: gains only), 2023-25, 2022-25.
  B2. Model Confidence Set (Hansen, Lunde and Nason 2011; arch.bootstrap.MCS,
      method "R", size 0.10, stationary bootstrap, mean block length 3,
      10,000 reps, fixed seed) on the quarterly cross-state mean squared
      error: test window, and 2010-19 with the models that exist there.
  B3. 2020-21: the t(G-1) quarter-cluster p and the pooled-test p-values,
      compared with Addendum 5 item D (a5_D_inference_robustness.csv).

Inputs: committed prediction tables only (no model is re-estimated).
Outputs: outputs/tables/a6_B1_*.csv, a6_B2_*.csv, a6_B3_*.csv.

Usage (from this directory):
    PYTHONUTF8=1 python run_addendum6_b.py
"""

from __future__ import annotations

import time

import arch
import numpy as np
import pandas as pd
from arch.bootstrap import MCS

from a6_inference import PERIODS, DESCRIPTIVE_PERIODS, holm, standard_comparison
from run_phase5_evaluation import KEYS, TABLE_DIR, TARGET

TEST_MODELS = ["econ_h0", "econ_h1", "econ_h2", "econ_h3", "econ_h4",
               "elasticnet", "rf", "gb", "best_ml", "combo"]
PRIMARY_FAMILY = ["econ_h0", "econ_h3", "best_ml"]  # plan Sec. 7 as implemented (primary_holm)
LEADS = [0, 1, 2, 3, 4]
OVERTIME_PERIODS = [p for p in PERIODS]  # 2010-19, 2020-21, 2022 (descriptive), 2023-25, 2022-25
B3_PERIOD = "2020-21"

MCS_SIZE = 0.10
MCS_REPS = 10_000
MCS_BLOCK = 3
MCS_SEED = 20261231
MCS_MODELS = ["naive", "benchmark", "econ_h0", "econ_h1", "econ_h2", "econ_h3", "econ_h4",
              "elasticnet", "rf", "gb", "combo"]

# Comparisons the paper (draft v2) reports in Table 1 / Appendix Tables A1 and A3.
NON_NESTED = {"rf", "gb", "combo"}
PAPER_CW = {"econ_h0", "econ_h1", "econ_h2", "econ_h3", "econ_h4", "elasticnet"}


def p(name: str) -> str:
    return f"pred_{name}"


def max_abs_diff(a: pd.Series, b: pd.Series) -> float:
    return float(np.nanmax(np.abs(np.asarray(a, float) - np.asarray(b, float))))


# ---------------------------------------------------------------- B1, test window

def b1_test(test: pd.DataFrame) -> pd.DataFrame:
    t = test.assign(pred_naive=0.0)  # no-change: zero YoY change (run_addendum5.item_a)
    rows = []
    for m in TEST_MODELS:
        # Clark-West only for nested comparisons (Addendum 6, Common definitions):
        # random forest, gradient boosting and the combination are not nested in the benchmark.
        for kind in (["mse", "mae"] if m in NON_NESTED else ["cw", "mse", "mae"]):
            r = standard_comparison(t, TARGET, p("benchmark"), p(m), kind)
            rows.append({"window": "test 2023-25", "model": m, "reference": "benchmark", "kind": kind,
                         "in_paper_table": (kind != "cw") or (m in PAPER_CW), **r})
    for m in ["benchmark"] + TEST_MODELS:
        for kind in ["mse", "mae"]:
            r = standard_comparison(t, TARGET, p("naive"), p(m), kind)
            rows.append({"window": "test 2023-25", "model": m, "reference": "no-change", "kind": kind,
                         "in_paper_table": False, **r})
    return pd.DataFrame(rows)


def b1_holm(comp: pd.DataFrame) -> pd.DataFrame:
    fam = comp[(comp["reference"] == "benchmark") & (comp["kind"] == "cw") & comp["model"].isin(PRIMARY_FAMILY)]
    out = fam[["model", "gain_pct", "two_way_p", "wcb_p", "fixedb_p", "fixedb_reject5",
               "ewc_p", "qtz_p", "significant_conservative"]].copy()
    for col in ["wcb_p", "fixedb_p", "two_way_p"]:
        adj = holm(dict(zip(fam["model"], fam[col])))
        out[f"{col}_holm"] = out["model"].map(adj)
    out["significant_conservative_holm"] = (out["wcb_p_holm"] < 0.05) & (out["fixedb_p_holm"] < 0.05) \
        & out["fixedb_reject5"].astype(bool)
    out.insert(0, "family", "plan Sec. 7 primary (econ_h0, econ_h3, best_ml; Clark-West)")
    return out


def headline(comp: pd.DataFrame, hol: pd.DataFrame) -> pd.DataFrame:
    b = comp[comp["reference"] == "benchmark"].set_index(["model", "kind"])
    rows = []
    for m in TEST_MODELS:
        mse, mae = b.loc[(m, "mse")], b.loc[(m, "mae")]
        # Clark-West rows exist only for nested comparisons (not rf, gb, combo).
        cw = b.loc[(m, "cw")] if (m, "cw") in b.index else pd.Series(np.nan, index=b.columns)
        h = hol.set_index("model").reindex([m]).iloc[0]
        rows.append({
            "model": m, "n": int(mse["n"]), "n_quarters": int(mse["n_quarters"]),
            "cw_gain_pct": cw["gain_pct"], "cw_wcb_p": cw["wcb_p"], "cw_fixedb_p": cw["fixedb_p"],
            "cw_fixedb_reject5": cw["fixedb_reject5"], "cw_ewc_p": cw["ewc_p"], "cw_qtz_p": cw["qtz_p"],
            "cw_two_way_p": cw["two_way_p"],
            "cw_wcb_p_holm": h["wcb_p_holm"], "cw_fixedb_p_holm": h["fixedb_p_holm"],
            "cw_significant_gain": cw["significant_gain"],
            "cw_in_paper_table_A1": m in PAPER_CW,
            "mse_gain_pct": mse["gain_pct"], "mse_wcb_p": mse["wcb_p"], "mse_fixedb_p": mse["fixedb_p"],
            "mse_significant_gain": mse["significant_gain"], "mse_significant_loss": mse["significant_loss"],
            "mse_mde80_pct": mse["mde80_pct"],
            "mae_gain_pct": mae["gain_pct"], "mae_wcb_p": mae["wcb_p"], "mae_fixedb_p": mae["fixedb_p"],
            "mae_significant_gain": mae["significant_gain"], "mae_significant_loss": mae["significant_loss"],
        })
    return pd.DataFrame(rows)


def check_test_reproduction(comp: pd.DataFrame) -> pd.DataFrame:
    """Two-way and wild-bootstrap p-values against the committed tables."""
    rows = []
    p5 = pd.read_csv(TABLE_DIR / "phase5_comparisons.csv")
    for r in p5.itertuples():
        mine = comp[(comp["reference"] == "benchmark") & (comp["model"] == r.comparison) & (comp["kind"] == r.statistic)]
        if mine.empty:
            continue
        mine = mine.iloc[0]
        rows.append({"source": "phase5_comparisons.csv", "model": r.comparison, "reference": "benchmark",
                     "kind": r.statistic, "committed_gain_pct": r.mean_diff_pct_of_benchmark_mse,
                     "a6_gain_pct": mine["gain_pct"], "committed_two_way_p": r.two_way_p,
                     "a6_two_way_p": mine["two_way_p"], "committed_wcb_p": r.wcb_quarter_p, "a6_wcb_p": mine["wcb_p"]})
    a5 = pd.read_csv(TABLE_DIR / "a5_A_comparisons.csv")
    a5 = a5[(a5["window"] == "test 2023-25") & (a5["reference"] == "naive")]
    for r in a5.itertuples():
        mine = comp[(comp["reference"] == "no-change") & (comp["model"] == r.model) & (comp["kind"] == r.loss)]
        if mine.empty:
            continue
        mine = mine.iloc[0]
        rows.append({"source": "a5_A_comparisons.csv", "model": r.model, "reference": "no-change", "kind": r.loss,
                     "committed_gain_pct": r.diff_pct_of_reference, "a6_gain_pct": mine["gain_pct"],
                     "committed_two_way_p": r.two_way_p, "a6_two_way_p": mine["two_way_p"],
                     "committed_wcb_p": r.wcb_p, "a6_wcb_p": mine["wcb_p"]})
    out = pd.DataFrame(rows)
    for c in ["gain_pct", "two_way_p", "wcb_p"]:
        out[f"absdiff_{c}"] = (out[f"committed_{c}"] - out[f"a6_{c}"]).abs()
    return out


# ---------------------------------------------------------------- B1, over time

def load_overtime() -> tuple[pd.DataFrame, pd.DataFrame]:
    """One frame with every over-time forecast; and the benchmark-consistency check."""
    ba = pd.read_csv(TABLE_DIR / "phase5x_overtime_predictions.csv")
    rq2 = pd.read_csv(TABLE_DIR / "rq2_predictions.csv")
    pbf = pd.read_csv(TABLE_DIR / "a5_E_pbf_predictions.csv")
    test = pd.read_csv(TABLE_DIR / "phase5_predictions.csv")

    ba = ba.rename(columns={p(f"econ_h{h}"): p(f"BA_h{h}") for h in LEADS})
    keep = KEYS + [TARGET, p("benchmark")]
    m = ba[keep + [p(f"BA_h{h}") for h in LEADS]]
    m = m.merge(rq2[KEYS + [TARGET, p("benchmark")] + [p(f"{s}_h{h}") for s in ["BA", "HBA", "WBA", "CBA"] for h in LEADS]]
                .rename(columns={TARGET: "y_rq2", p("benchmark"): "bench_rq2",
                                 **{p(f"BA_h{h}"): f"BA_rq2_h{h}" for h in LEADS}}),
                on=KEYS, how="outer", validate="one_to_one")
    m = m.merge(pbf[KEYS + [TARGET, p("benchmark")] + [p(f"PBF_h{h}") for h in LEADS]]
                .rename(columns={TARGET: "y_pbf", p("benchmark"): "bench_pbf"}),
                on=KEYS, how="outer", validate="one_to_one")
    tw = test[KEYS + [TARGET, p("benchmark")] + [p(f"econ_h{h}") for h in LEADS]].rename(
        columns={TARGET: "y_test", p("benchmark"): "bench_test", **{p(f"econ_h{h}"): f"BA_test_h{h}" for h in LEADS}})
    mt = m.merge(tw, on=KEYS, how="inner")

    checks = [
        {"check": "rows phase5x / rq2 / pbf (outer merge)", "n_rows": len(m), "max_abs_diff": np.nan,
         "n_missing": int(m[[p("benchmark"), "bench_rq2", "bench_pbf"]].isna().any(axis=1).sum())},
        {"check": "benchmark: phase5x_overtime vs rq2", "n_rows": len(m),
         "max_abs_diff": max_abs_diff(m[p("benchmark")], m["bench_rq2"]), "n_missing": np.nan},
        {"check": "benchmark: phase5x_overtime vs a5_E_pbf", "n_rows": len(m),
         "max_abs_diff": max_abs_diff(m[p("benchmark")], m["bench_pbf"]), "n_missing": np.nan},
        {"check": "target: phase5x_overtime vs rq2", "n_rows": len(m),
         "max_abs_diff": max_abs_diff(m[TARGET], m["y_rq2"]), "n_missing": np.nan},
        {"check": "target: phase5x_overtime vs a5_E_pbf", "n_rows": len(m),
         "max_abs_diff": max_abs_diff(m[TARGET], m["y_pbf"]), "n_missing": np.nan},
        {"check": "all applications h0-4: phase5x_overtime vs rq2 BA", "n_rows": len(m),
         "max_abs_diff": max(max_abs_diff(m[p(f"BA_h{h}")], m[f"BA_rq2_h{h}"]) for h in LEADS), "n_missing": np.nan},
        {"check": "benchmark: phase5x_overtime 2023-25 vs phase5_predictions (test window)", "n_rows": len(mt),
         "max_abs_diff": max_abs_diff(mt[p("benchmark")], mt["bench_test"]), "n_missing": np.nan},
        {"check": "all applications h0-4: phase5x_overtime 2023-25 vs phase5_predictions", "n_rows": len(mt),
         "max_abs_diff": max(max_abs_diff(mt[p(f"BA_h{h}")], mt[f"BA_test_h{h}"]) for h in LEADS), "n_missing": np.nan},
        {"check": "target: phase5x_overtime 2023-25 vs phase5_predictions", "n_rows": len(mt),
         "max_abs_diff": max_abs_diff(mt[TARGET], mt["y_test"]), "n_missing": np.nan},
    ]
    return m, pd.DataFrame(checks)


OVERTIME_SOURCES = {"BA": "phase5x_overtime_predictions.csv", "HBA": "rq2_predictions.csv",
                    "WBA": "rq2_predictions.csv", "CBA": "rq2_predictions.csv", "PBF": "a5_E_pbf_predictions.csv"}


def b1_overtime(over: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, y0, y1 in OVERTIME_PERIODS:
        sub = over[(over["year"] >= y0) & (over["year"] <= y1)]
        desc = name in DESCRIPTIVE_PERIODS
        for s, src in OVERTIME_SOURCES.items():
            for h in LEADS:
                for kind in ["cw", "mse", "mae"]:
                    r = standard_comparison(sub, TARGET, p("benchmark"), p(f"{s}_h{h}"), kind, descriptive=desc)
                    rows.append({"period": name, "series": s, "lead": h, "model": f"{s}_h{h}", "kind": kind,
                                 "source_file": src, "descriptive_only": desc,
                                 "b3_report_only_tG1_and_pooled": name == B3_PERIOD, **r})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- B2

def quarterly_losses(df: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    L = pd.DataFrame({m: (df[TARGET] - df[p(m)]) ** 2 for m in models})
    L[["year", "quarter"]] = df[["year", "quarter"]]
    return L.groupby(["year", "quarter"])[models].mean().sort_index()


MCS_CALL = (f"arch.bootstrap.MCS(losses, size={MCS_SIZE}, reps={MCS_REPS}, block_size={MCS_BLOCK}, "
            f"method='R', bootstrap='stationary', seed={MCS_SEED}); .compute()")


def run_mcs(losses: pd.DataFrame, window: str, excluded: dict[str, str]) -> pd.DataFrame:
    mcs = MCS(losses, size=MCS_SIZE, reps=MCS_REPS, block_size=MCS_BLOCK, method="R",
              bootstrap="stationary", seed=MCS_SEED)
    mcs.compute()
    pv = mcs.pvalues["Pvalue"]
    included = set(mcs.included)
    rows = []
    for order, (mname, pval) in enumerate(pv.items(), start=1):
        rows.append({"window": window, "model": mname, "in_model_set": True, "T_quarters": len(losses),
                     "mean_quarterly_mse": float(losses[mname].mean()),
                     "elimination_order": order, "mcs_pvalue": float(pval),
                     "in_mcs90": mname in included, "excluded_reason": "", "call": MCS_CALL,
                     "arch_version": arch.__version__})
    for mname, why in excluded.items():
        rows.append({"window": window, "model": mname, "in_model_set": False, "T_quarters": len(losses),
                     "mean_quarterly_mse": np.nan, "elimination_order": np.nan, "mcs_pvalue": np.nan,
                     "in_mcs90": np.nan, "excluded_reason": why, "call": MCS_CALL, "arch_version": arch.__version__})
    return pd.DataFrame(rows)


def b2(test: pd.DataFrame, over: pd.DataFrame) -> pd.DataFrame:
    t = test.assign(pred_naive=0.0)
    out = [run_mcs(quarterly_losses(t, MCS_MODELS), "test 2023-25", {})]
    o = over[(over["year"] >= 2010) & (over["year"] <= 2019)].rename(
        columns={p(f"BA_h{h}"): p(f"econ_h{h}") for h in LEADS}).assign(pred_naive=0.0)
    avail = [m for m in MCS_MODELS if p(m) in o.columns]
    why = {"elasticnet": "ML models were run only in the 2023-25 test window; no committed 2010-19 predictions",
           "rf": "ML models were run only in the 2023-25 test window; no committed 2010-19 predictions",
           "gb": "ML models were run only in the 2023-25 test window; no committed 2010-19 predictions",
           "combo": "combination = (econ_h3 + best ML)/2; needs the ML forecast, not available for 2010-19"}
    excluded = {m: why[m] for m in MCS_MODELS if m not in avail}
    out.append(run_mcs(quarterly_losses(o, avail), "2010-19", excluded))
    return pd.concat(out, ignore_index=True)


def check_ml_2010_19() -> pd.DataFrame:
    """Does any committed table hold 2010-19 ML predictions?"""
    rows = []
    for f in sorted(TABLE_DIR.glob("*.csv")):
        if f.name.startswith("a6_"):
            continue
        cols = pd.read_csv(f, nrows=0).columns
        ml = [c for c in cols if c in {p("elasticnet"), p("rf"), p("gb"), p("best_ml"), p("combo")}]
        if not ml or "year" not in cols:
            continue
        years = pd.read_csv(f, usecols=["year"])["year"]
        rows.append({"file": f.name, "ml_columns": " ".join(ml), "year_min": int(years.min()),
                     "year_max": int(years.max()), "has_2010_19": bool(((years >= 2010) & (years <= 2019)).any())})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- B3

def b3(ot: pd.DataFrame) -> pd.DataFrame:
    s = ot[ot["period"] == B3_PERIOD]
    cols = ["period", "series", "lead", "model", "kind", "n", "n_quarters", "gain_pct",
            "quarter_cluster_tG1_p", "fixedb_t", "fixedb_cv5", "fixedb_reject5", "fixedb_p", "ewc_p", "qtz_p"]
    out = s[cols].copy()
    a5 = pd.read_csv(TABLE_DIR / "a5_D_inference_robustness.csv")
    a5 = a5[a5["window"] == B3_PERIOD].rename(columns={"model": "a5_model", "statistic": "kind"})
    a5["model"] = a5["a5_model"].str.replace("pred_", "", regex=False)
    out = out.merge(a5[["model", "kind", "two_way_p_t", "t_df", "hac_dm_hln_p", "hac_T"]]
                    .rename(columns={"two_way_p_t": "a5D_two_way_p_tG1", "t_df": "a5D_t_df",
                                     "hac_dm_hln_p": "a5D_hac_dm_hln_p", "hac_T": "a5D_hac_T"}),
                    on=["model", "kind"], how="left")
    out["in_a5D"] = out["a5D_two_way_p_tG1"].notna()
    return out


# ---------------------------------------------------------------- main

def main() -> None:
    t0 = time.time()
    test = pd.read_csv(TABLE_DIR / "phase5_predictions.csv")
    print(f"arch {arch.__version__}; test window rows {len(test)}", flush=True)
    print(f"best_ml == elasticnet in phase5_predictions: max abs diff "
          f"{max_abs_diff(test[p('best_ml')], test[p('elasticnet')]):.3g}", flush=True)

    # B1 test window
    comp = b1_test(test)
    comp.to_csv(TABLE_DIR / "a6_B1_test_window.csv", index=False)
    hol = b1_holm(comp)
    hol.to_csv(TABLE_DIR / "a6_B1_test_window_holm.csv", index=False)
    head = headline(comp, hol)
    head.to_csv(TABLE_DIR / "a6_B1_test_window_headline.csv", index=False)
    rep = check_test_reproduction(comp)
    rep.to_csv(TABLE_DIR / "a6_B1_reproduction_check.csv", index=False)
    print(f"[B1] test window: {len(comp)} comparisons; reproduction max |diff|: gain "
          f"{rep['absdiff_gain_pct'].max():.2e}, two-way p {rep['absdiff_two_way_p'].max():.2e}, "
          f"wcb p {rep['absdiff_wcb_p'].max():.2e}", flush=True)
    show = ["model", "cw_gain_pct", "cw_wcb_p", "cw_fixedb_p", "cw_ewc_p", "cw_qtz_p", "cw_wcb_p_holm",
            "cw_fixedb_p_holm", "mse_gain_pct", "mae_gain_pct", "cw_significant_gain"]
    print(head[show].round(4).to_string(index=False), flush=True)

    # B1 over time
    over, bcheck = load_overtime()
    bcheck.to_csv(TABLE_DIR / "a6_B1_benchmark_check.csv", index=False)
    print("[B1] benchmark consistency:\n" + bcheck.to_string(index=False), flush=True)
    ot = b1_overtime(over)
    ot.to_csv(TABLE_DIR / "a6_B1_overtime.csv", index=False)
    print(f"[B1] over time: {len(ot)} comparisons", flush=True)
    for kind in ["cw", "mse"]:
        piv = ot[ot["kind"] == kind].pivot_table(index="model", columns="period", values="gain_pct", sort=False)
        print(f"  {kind} gain %:\n" + piv.round(2).to_string(), flush=True)

    # B2
    mlchk = check_ml_2010_19()
    mlchk.to_csv(TABLE_DIR / "a6_B2_ml_availability_check.csv", index=False)
    mcs = b2(test, over)
    mcs.to_csv(TABLE_DIR / "a6_B2_mcs.csv", index=False)
    print("[B2] MCS:\n" + mcs[["window", "model", "mean_quarterly_mse", "mcs_pvalue", "in_mcs90"]]
          .round(4).to_string(index=False), flush=True)

    # B3
    b3t = b3(ot)
    b3t.to_csv(TABLE_DIR / "a6_B3_2020_21.csv", index=False)
    print(f"[B3] 2020-21: {len(b3t)} rows, {int(b3t['in_a5D'].sum())} overlapping Addendum 5 item D", flush=True)
    print(f"Done in {time.time() - t0:.0f} s.", flush=True)


if __name__ == "__main__":
    main()
