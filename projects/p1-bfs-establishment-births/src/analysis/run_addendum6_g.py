"""
Pre-analysis plan Addendum 6, item G (pre_analysis_plan_addendum_6.md):
machine-learning tuning sensitivity, reported as a sensitivity row in
Appendix Table A1. Not an analysis of its own; the other item G fixes are
implementation fixes in the existing scripts.

The committed tuning (run_phase5_evaluation.tune_ml) used every
development-window label, i.e. target quarters through 2022Q4. Under the
real-time label rule (training labels at least LABEL_LAG_MIN = 3 quarters
old), the first test origin, 2023Q1, can only use labels through 2022Q2.
This script:

  1. re-tunes elastic net, random forest and gradient boosting exactly as
     tune_ml does (same grids, same time-ordered folds, same seeds), on rows
     with target quarter <= 2022Q2 only;
  2. re-runs the test-window (2023Q1-2025Q4) forecasts with the re-tuned
     settings through run_models (same expanding window and real-time rule),
     which also rebuilds the best ML model (chosen by the re-tuning's CV
     error) and the combination ((all applications at lead 3 + best ML) / 2);
  3. compares each with the benchmark using a6_inference.standard_comparison:
     Clark-West for elastic net (the only ML model nested in the benchmark;
     Addendum 6 note 5) and squared and absolute error for all; and
  4. reports the same comparisons for the committed forecasts
     (phase5_predictions.csv) next to them.

Checks: the benchmark and application forecasts must reproduce the committed
ones (max abs difference < 1e-9).

Output: outputs/tables/a6_G_ml_retuned.csv

Usage (from src/analysis):
    PYTHONUTF8=1 python run_addendum6_g.py
"""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from a6_inference import standard_comparison
from run_phase5_evaluation import (
    BFS_LAGS,
    KEYS,
    PROCESSED_DIR,
    TABLE_DIR,
    TARGET,
    load_tuning,
    qdate,
    run_models,
    tune_ml,
)

NSA = "Not seasonally adjusted"
LAST_LABEL = (2022, 2)  # newest label usable at the first test origin, 2023Q1
ML_MODELS = ["elasticnet", "rf", "gb"]
MODELS = ML_MODELS + ["best_ml", "combo"]
NESTED = {"elasticnet"}  # Clark-West only for models nested in the benchmark
OUT = TABLE_DIR / "a6_G_ml_retuned.csv"


def kinds_for(model: str, best: str) -> list[str]:
    nested = model in NESTED or (model == "best_ml" and best in NESTED)
    return (["cw"] if nested else []) + ["mse", "mae"]


def comparisons(pred: pd.DataFrame, tuning: dict, label: str) -> list[dict]:
    best = min(tuning, key=lambda k: tuning[k]["cv_mse"])
    rows = []
    for m in MODELS:
        info = tuning.get(best if m == "best_ml" else m)
        for kind in kinds_for(m, best):
            r = standard_comparison(pred, TARGET, "pred_benchmark", f"pred_{m}", kind)
            rows.append({
                "tuning": label, "model": m, "kind": kind,
                "underlying_model": best if m == "best_ml" else (f"econ_h3 + {best}" if m == "combo" else m),
                "params": json.dumps(info["params"]) if info else "",
                "cv_mse": info["cv_mse"] if info else np.nan, **r,
            })
    return rows


def main() -> None:
    t0 = time.time()
    fc = pd.read_csv(PROCESSED_DIR / "forecast_dataset.csv")
    states = sorted(fc["geo"].unique())
    nsa = fc[fc["seasonal_adj"] == NSA].copy()
    qd = qdate(nsa["year"], nsa["quarter"])

    dev = nsa[qd <= qdate(*LAST_LABEL)]
    print(f"[G] re-tuning ML on {len(dev):,} rows with target quarter <= "
          f"{LAST_LABEL[0]}Q{LAST_LABEL[1]} (committed tuning: <= 2022Q4)", flush=True)
    retuned = tune_ml(dev, states)
    committed_tuning = load_tuning(TABLE_DIR / "phase5_ml_tuning.csv")
    for k in ML_MODELS:
        print(f"  {k}: committed {committed_tuning[k]['params']} (CV MSE {committed_tuning[k]['cv_mse']:.5f}); "
              f"re-tuned {retuned[k]['params']} (CV MSE {retuned[k]['cv_mse']:.5f})", flush=True)

    print("[G] test-window forecasts with the re-tuned settings", flush=True)
    new, _ = run_models(nsa, states, ml_tuning=retuned, verbose=False)
    old = pd.read_csv(TABLE_DIR / "phase5_predictions.csv")

    # Check: the regression forecasts must reproduce the committed ones.
    cols = ["pred_benchmark"] + [f"pred_econ_h{h}" for h in BFS_LAGS]
    chk = new[KEYS + cols].merge(old[KEYS + cols], on=KEYS, suffixes=("", "_c"))
    diff = max(float(np.max(np.abs(chk[c] - chk[f"{c}_c"]))) for c in cols)
    if len(chk) != len(old) or len(new) != len(old) or diff > 1e-9:
        raise RuntimeError(f"benchmark/application forecasts do not reproduce phase5_predictions.csv ({diff})")
    print(f"  check passed: benchmark and econ_h0-h4 reproduce phase5_predictions.csv on {len(chk)} rows "
          f"(max abs difference {diff:.1e})", flush=True)
    for k in ML_MODELS:
        if retuned[k]["params"] == committed_tuning[k]["params"]:
            m = new[KEYS + [f"pred_{k}"]].merge(old[KEYS + [f"pred_{k}"]], on=KEYS, suffixes=("", "_c"))
            print(f"  {k}: same settings as committed; max abs forecast difference "
                  f"{float(np.max(np.abs(m[f'pred_{k}'] - m[f'pred_{k}_c']))):.1e}", flush=True)

    rows = comparisons(old, committed_tuning, "committed (labels <= 2022Q4)")
    rows += comparisons(new, retuned, f"re-tuned (labels <= {LAST_LABEL[0]}Q{LAST_LABEL[1]})")
    out = pd.DataFrame(rows)
    out.insert(3, "best_ml_by_cv", out["tuning"].map({
        "committed (labels <= 2022Q4)": min(committed_tuning, key=lambda k: committed_tuning[k]["cv_mse"]),
        f"re-tuned (labels <= {LAST_LABEL[0]}Q{LAST_LABEL[1]})": min(retuned, key=lambda k: retuned[k]["cv_mse"]),
    }))
    out.to_csv(OUT, index=False)

    show = out.pivot_table(index=["model", "kind"], columns="tuning",
                           values=["gain_pct", "wcb_p", "fixedb_p"], aggfunc="first")
    print("\n[G] test window 2023-25, gain (% of benchmark MSE/MAE) and p-values:")
    print(show.round(3).to_string())
    print(f"\nWrote {OUT.name} ({len(out)} rows) in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
