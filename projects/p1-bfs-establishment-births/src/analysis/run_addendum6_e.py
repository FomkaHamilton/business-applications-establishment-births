"""
Pre-analysis plan Addendum 6 (pre_analysis_plan_addendum_6.md), section E:
data vintages. Not pre-specified (chosen after the main results were known);
the decision rule R5 was fixed before this script was run.

  E1. Current BFS vintage. The headline results re-run on the BFS file
      retrieved on 29 December 2026 (after Census's annual update of
      12 November 2026); BED unchanged. Table 1's applications rows
      (benchmark vs. all applications at leads 0-4, test window) and
      Table 2 for all applications and high-propensity applications at
      leads 0 and 3, by period. The application predictors are rebuilt
      in memory with the project's own cleaning and dataset code
      (clean_bfs.py, build_panel.py, build_forecast_dataset.py; nothing is
      written to data/processed/). The rebuild is first checked on the
      14 October file: it must reproduce the committed forecast_dataset.csv
      exactly, and the forecasts must reproduce the committed predictions.
  E2. Real-time BFS vintages from ALFRED (release 443). For each target
      quarter t in 2019Q2-2025Q4 and each series, the BFS data used for
      training and for the forecast are those of the first ALFRED vintage
      that contains all three months of t (quarterly series: the quarter),
      NSA. BED final. All applications and applications with planned wages
      (primary tier); high-propensity and corporate applications (separate
      tier). Leads 0 and 3. Real-time model vs. the benchmark and vs. the
      same model on final (14 October 2026) BFS: 2023-25 with inference,
      2019Q2-2022Q4 descriptive.
  E3. National BED revisions (descriptive): national SA establishment
      births as first published in the archived BED news releases (from
      May 2009) vs. current values (committed BED file): absolute revision
      of the year-over-year log change, by year.

All inference uses a6_inference.standard_comparison. Downloads are in
a6_e_fetch.py and are cached (re-used when the SHA-256 matches
SHA256SUMS.txt in the download folder).

Outputs: outputs/tables/a6_E1_*.csv, a6_E2_*.csv, a6_E3_*.csv.

Usage (from src/analysis):
    PYTHONUTF8=1 python run_addendum6_e.py
"""

from __future__ import annotations

import io
import re
import sys
import time
from html import unescape
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "cleaning"))

import a6_e_fetch as F  # noqa: E402
import build_forecast_dataset as bfd  # noqa: E402
import build_panel as bp  # noqa: E402
import clean_bfs as cb  # noqa: E402
from a6_inference import DESCRIPTIVE_PERIODS, PERIODS, standard_comparison  # noqa: E402
from run_phase5_evaluation import (  # noqa: E402
    BENCHMARK_COLS,
    BFS_LAGS,
    KEYS,
    PROCESSED_DIR,
    TABLE_DIR,
    TARGET,
    expanding_window_predict,
    fit_predict_ols,
    qdate,
)

PROJECT_ROOT = HERE.parents[1]
NSA = "Not seasonally adjusted"
SERIES = {"BA": "BA_BA", "HBA": "BA_HBA", "WBA": "BA_WBA", "CBA": "BA_CBA"}
RAW_OCT = PROJECT_ROOT / "data" / "raw" / "bfs" / "bfs_monthly_2026-10-14.csv"
STATES = sorted(g for g in bp.GEO_TO_NAME if g not in ("US", "PR"))
KINDS = ["cw", "mse", "mae"]
TOL = 1e-9

# E1: models re-run. Table 1: all applications at leads 0-4 (test window);
# Table 2: all applications and HBA at leads 0 and 3 (by period).
E1_MODELS = [("BA", h) for h in BFS_LAGS] + [("HBA", 0), ("HBA", 3)]
E1_TABLE2 = [("BA", 0), ("BA", 3), ("HBA", 0), ("HBA", 3)]

# E2
E2_FIRST_TARGET = (2019, 2)
E2_LAST_TARGET = (2025, 4)
E2_SERIES_TIER = {"BA": "primary", "WBA": "primary", "HBA": "separate tier", "CBA": "separate tier"}
E2_LEADS = [0, 3]
# Periods: as specified (2023-25 with inference; 2019Q2-2022Q4 descriptive),
# plus descriptive sub-periods of the latter (not in the spec; for R5).
E2_PERIODS = [
    ("2023-25", (2023, 1), (2025, 4), False, "specified"),
    ("2019Q2-2022Q4", (2019, 2), (2022, 4), True, "specified"),
    ("2019Q2-2019Q4", (2019, 2), (2019, 4), True, "supplementary"),
    ("2020-21", (2020, 1), (2021, 4), True, "supplementary"),
    ("2022", (2022, 1), (2022, 4), True, "supplementary"),
]

# E3
BLS_INDEX_URL = "https://www.bls.gov/bls/news-release/cewbd.htm"
BLS_ARCHIVE_URL = "https://www.bls.gov/news.release/archives/"
E3_FIRST_RELEASE = "2009-05-19"
MONTH_TO_Q = {"March": 1, "June": 2, "September": 3, "December": 4}


def qd_of(yq: tuple[int, int]) -> int:
    return yq[0] * 4 + yq[1]


def qlabel(qd: int) -> str:
    return f"{(qd - 1) // 4}Q{(qd - 1) % 4 + 1}"


# =====================================================================
# Rebuilding the forecast dataset from a raw BFS file (E1)
# =====================================================================

def _roundtrip(df: pd.DataFrame, **kw) -> pd.DataFrame:
    """Write to CSV in memory and read back, as the project's pipeline does
    between stages (so dtypes match the committed files exactly)."""
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    buf.seek(0)
    return pd.read_csv(buf, **kw)


def clean_bfs_in_memory(path: Path) -> pd.DataFrame:
    """clean_bfs.clean() without the write to data/processed/."""
    df = pd.read_csv(path, dtype=str)
    df = df[df["naics_sector"] == "TOTAL"].copy()
    long = df.melt(id_vars=["sa", "series", "geo", "year"], value_vars=cb.MONTH_COLS,
                   var_name="month_abbr", value_name="value")
    long["value"] = pd.to_numeric(long["value"], errors="coerce")
    month_map = {m: i + 1 for i, m in enumerate(cb.MONTH_COLS)}
    long["month"] = long["month_abbr"].map(month_map)
    long["year"] = long["year"].astype(int)
    long["seasonal_adj"] = long["sa"].map(cb.SEASONAL_LABELS)
    long["geo_type"] = long["geo"].map(cb._geo_type)
    out = long[["geo", "geo_type", "series", "seasonal_adj", "year", "month", "value"]].sort_values(
        ["geo", "series", "seasonal_adj", "year", "month"])
    return _roundtrip(out)


def panel_in_memory(bfs: pd.DataFrame) -> pd.DataFrame:
    """build_panel.build() without the write."""
    bed = pd.read_csv(PROCESSED_DIR / "bed_state_establishment_births_deaths.csv", dtype={"state_code": str})
    bfs_q = bp._bfs_to_quarterly(bfs)
    bed_w = bp._bed_wide(bed)
    bfs_q = bfs_q[bfs_q["geo"].isin(bp.GEO_TO_NAME)].copy()
    bfs_q["state_name"] = bfs_q["geo"].map(bp.GEO_TO_NAME)
    panel = bfs_q.merge(bed_w, on=["state_name", "seasonal_adj", "year", "quarter"], how="inner")
    panel["in_test_window"] = (panel["year"] > bp.DEVELOPMENT_END_YEAR) | (
        (panel["year"] == bp.DEVELOPMENT_END_YEAR) & (panel["quarter"] > bp.DEVELOPMENT_END_QUARTER))
    panel["date"] = pd.to_datetime(
        panel["year"].astype(str) + "-" + ((panel["quarter"] - 1) * 3 + 1).astype(str) + "-01")
    panel = panel.sort_values(["geo", "seasonal_adj", "year", "quarter"])
    return _roundtrip(panel)


def forecast_dataset_in_memory(panel: pd.DataFrame) -> pd.DataFrame:
    """build_forecast_dataset.build() without the write."""
    nsa = bfd._build_for_seasonal_adj(panel, "Not seasonally adjusted")
    sa = bfd._build_for_seasonal_adj(panel, "Seasonally adjusted")
    out = pd.concat([nsa, sa], ignore_index=True)
    keep_cols = (
        ["geo", "state_name", "seasonal_adj", "year", "quarter", "quarter_target",
         "in_test_window", "births_yoy", "births_yoy_w"]
        + [f"births_yoy_lag{l}" for l in bfd.OWN_LAGS]
        + [f"births_yoy_w_lag{l}" for l in bfd.OWN_LAGS]
        + [f"{s}_yoy_lag{l}" for s in bfd.BFS_SERIES for l in bfd.BFS_LAGS]
        + ["BA_BA_yoy_w_lag0"]
    )
    return _roundtrip(out[keep_cols].copy())


def rebuild(raw_path: Path) -> pd.DataFrame:
    return forecast_dataset_in_memory(panel_in_memory(clean_bfs_in_memory(raw_path)))


def app_cols() -> list[str]:
    return [f"{s}_yoy_lag{l}" for s in bfd.BFS_SERIES for l in bfd.BFS_LAGS] + ["BA_BA_yoy_w_lag0"]


# =====================================================================
# Forecasting and comparison helpers
# =====================================================================

def run_models(nsa: pd.DataFrame, models: list[tuple[str, int]], eval_q: list[int], states: list[str],
               rt_cols: dict | None = None) -> pd.DataFrame:
    """Benchmark and benchmark + series S lagged h, common procedure."""
    merged = expanding_window_predict(nsa, BENCHMARK_COLS, TARGET, states, fit_predict_ols,
                                      eval_quarters=eval_q).rename(columns={"prediction": "pred_benchmark"})
    merged = merged[["geo", "state_name", "year", "quarter", TARGET, "pred_benchmark"]]
    for s, h in models:
        col = f"{SERIES[s]}_yoy_lag{h}"
        p = expanding_window_predict(nsa, BENCHMARK_COLS + [col], TARGET, states, fit_predict_ols,
                                     eval_quarters=eval_q)
        merged = merged.merge(p[KEYS + ["prediction"]].rename(columns={"prediction": f"pred_{s}_h{h}"}),
                              on=KEYS, how="left")
    return merged


def max_abs_diff(a: pd.DataFrame, b: pd.DataFrame, pairs: list[tuple[str, str]]) -> tuple[int, float]:
    m = a[KEYS + [x for x, _ in pairs]].merge(
        b[KEYS + [y for _, y in pairs]].rename(columns={y: f"ref__{y}" for _, y in pairs}), on=KEYS)
    d = max(float(np.nanmax(np.abs(m[x] - m[f"ref__{y}"]))) for x, y in pairs)
    for x, y in pairs:
        if not m[x].isna().equals(m[f"ref__{y}"].isna()):
            d = np.inf
    return len(m), d


def comparison_row(df: pd.DataFrame, ref: str, model: str, kind: str, descriptive: bool) -> dict:
    r = standard_comparison(df, TARGET, ref, model, kind, descriptive=descriptive)
    if kind in ("mse", "mae"):
        sub = df.dropna(subset=[TARGET, ref, model])
        e1, e2 = sub[TARGET] - sub[ref], sub[TARGET] - sub[model]
        d = (e1**2 - e2**2) if kind == "mse" else (e1.abs() - e2.abs())
        r["share_states_model_better"] = float((d.groupby(sub["geo"]).mean() > 0).mean())
    return r


def in_years(df: pd.DataFrame, y0: int, y1: int) -> pd.DataFrame:
    return df[(df["year"] >= y0) & (df["year"] <= y1)]


def in_quarters(df: pd.DataFrame, q0: tuple[int, int], q1: tuple[int, int]) -> pd.DataFrame:
    qd = qdate(df["year"], df["quarter"])
    return df[(qd >= qd_of(q0)) & (qd <= qd_of(q1))]


P_COLS = ["n", "n_quarters", "gain_pct", "wcb_p", "fixedb_p", "fixedb_reject5", "ewc_p", "qtz_p",
          "two_way_p", "two_way_fallback", "quarter_cluster_tG1_p", "significant_conservative",
          "share_states_model_better"]


# =====================================================================
# E1
# =====================================================================

def e1() -> dict:
    print("\n[E1] Current BFS vintage (file retrieved 2026-12-29)", flush=True)
    dec_path = F.copy_bfs_december()
    dec_sha = F.sha256(dec_path)
    print(f"  {dec_path.name}  SHA-256 {dec_sha}")

    committed = pd.read_csv(PROCESSED_DIR / "forecast_dataset.csv")
    t0 = time.time()
    oct_fc = rebuild(RAW_OCT)
    # Replication check: the whole file, and the application columns in particular.
    same_shape = oct_fc.shape == committed.shape and list(oct_fc.columns) == list(committed.columns)
    full_equal = same_shape and oct_fc.equals(committed)
    app_equal = same_shape and oct_fc[["geo", "seasonal_adj", "year", "quarter"] + app_cols()].equals(
        committed[["geo", "seasonal_adj", "year", "quarter"] + app_cols()])
    print(f"  rebuild of the 14 October file vs. committed forecast_dataset.csv: "
          f"application columns identical = {app_equal}; whole file identical = {full_equal} "
          f"({time.time() - t0:.0f}s)", flush=True)
    if not app_equal:
        raise RuntimeError("E1 replication check failed: rebuilt application columns differ from committed file")

    dec_fc = rebuild(dec_path)
    if not (dec_fc[["geo", "seasonal_adj", "year", "quarter"]].equals(committed[["geo", "seasonal_adj", "year", "quarter"]])):
        raise RuntimeError("December rebuild has different rows from the committed dataset")
    non_app = [c for c in committed.columns if c not in app_cols()]
    bed_unchanged = dec_fc[non_app].equals(committed[non_app])
    print(f"  December rebuild: same rows; non-application (BED) columns identical = {bed_unchanged}")

    states = sorted(committed["geo"].unique())
    checks = [{"check": "rebuild_oct_application_columns_identical", "value": app_equal},
              {"check": "rebuild_oct_whole_file_identical", "value": full_equal},
              {"check": "dec_rows_identical_to_committed", "value": True},
              {"check": "dec_bed_columns_identical_to_committed", "value": bed_unchanged},
              {"check": "dec_file_sha256", "value": dec_sha}]

    preds = {}
    for label, fc in [("final_2026-10-14", oct_fc), ("current_2026-12-29", dec_fc)]:
        nsa = fc[fc["seasonal_adj"] == NSA].copy()
        qd = qdate(nsa["year"], nsa["quarter"])
        eval_q = sorted(qd[nsa["year"] >= 2010].unique())
        t0 = time.time()
        preds[label] = run_models(nsa, E1_MODELS, eval_q, states)
        print(f"  forecasts on {label}: {len(preds[label])} state-quarters ({time.time() - t0:.0f}s)", flush=True)

    # Reproduction of committed predictions from the 14 October rebuild.
    rq2 = pd.read_csv(TABLE_DIR / "rq2_predictions.csv")
    p5 = pd.read_csv(TABLE_DIR / "phase5_predictions.csv")
    pairs_rq2 = [("pred_benchmark", "pred_benchmark")] + [(f"pred_{s}_h{h}", f"pred_{s}_h{h}") for s, h in E1_MODELS]
    n1, d1 = max_abs_diff(preds["final_2026-10-14"], rq2, pairs_rq2)
    pairs_p5 = [("pred_benchmark", "pred_benchmark")] + [(f"pred_BA_h{h}", f"pred_econ_h{h}") for h in BFS_LAGS]
    n2, d2 = max_abs_diff(preds["final_2026-10-14"], p5, pairs_p5)
    nb, db = max_abs_diff(preds["current_2026-12-29"], rq2, [("pred_benchmark", "pred_benchmark")])
    print(f"  reproduction: rq2_predictions {n1} rows max|diff| {d1:.1e}; "
          f"phase5_predictions {n2} rows max|diff| {d2:.1e}; December benchmark vs committed {db:.1e}")
    if not (d1 < TOL and d2 < TOL and n1 == len(rq2) and n2 == len(p5)):
        raise RuntimeError("E1: rebuilt 14 October forecasts do not reproduce the committed predictions")
    checks += [{"check": "oct_forecasts_vs_rq2_predictions_max_abs_diff", "value": d1},
               {"check": "oct_forecasts_vs_phase5_predictions_max_abs_diff", "value": d2},
               {"check": "dec_benchmark_vs_committed_max_abs_diff", "value": db}]
    pd.DataFrame(checks).to_csv(TABLE_DIR / "a6_E1_checks.csv", index=False)

    # Comparisons with the standard inference set, both vintages.
    t1, t2 = [], []
    for label, pr in preds.items():
        test = in_years(pr, 2023, 2025)
        for h in BFS_LAGS:
            for kind in KINDS:
                r = comparison_row(test, "pred_benchmark", f"pred_BA_h{h}", kind, False)
                t1.append({"bfs_vintage": label, "window": "test 2023-25", "series": "BA", "lead": h,
                           "kind": kind, **r})
        for name, y0, y1 in PERIODS:
            sub = in_years(pr, y0, y1)
            for s, h in E1_TABLE2:
                for kind in KINDS:
                    r = comparison_row(sub, "pred_benchmark", f"pred_{s}_h{h}", kind, name in DESCRIPTIVE_PERIODS)
                    t2.append({"bfs_vintage": label, "period": name, "series": s, "lead": h, "kind": kind, **r})
    t1, t2 = pd.DataFrame(t1), pd.DataFrame(t2)

    # Committed values (paper's Tables 1 and 2) alongside.
    pc = pd.read_csv(TABLE_DIR / "phase5_comparisons.csv")
    pc = pc[pc["comparison"].str.startswith("econ_h")].assign(
        series="BA", lead=lambda x: x["comparison"].str[-1].astype(int))
    pc = pc.rename(columns={"statistic": "kind", "mean_diff_pct_of_benchmark_mse": "committed_gain_pct",
                            "two_way_p": "committed_two_way_p", "wcb_quarter_p": "committed_wcb_p"})
    t1 = t1.merge(pc[["series", "lead", "kind", "committed_gain_pct", "committed_two_way_p", "committed_wcb_p"]],
                  on=["series", "lead", "kind"], how="left")
    ab = pd.read_csv(TABLE_DIR / "a5_B_by_period.csv")
    rb = pd.read_csv(TABLE_DIR / "rq2_by_period.csv")
    rb = rb[rb["period"] == "post_pandemic"].assign(period="2022-25")
    cm = pd.concat([ab, rb], ignore_index=True).rename(columns={
        "statistic": "kind", "mean_diff_pct_of_benchmark_mse": "committed_gain_pct",
        "two_way_p": "committed_two_way_p", "wcb_quarter_p": "committed_wcb_p"})
    t2 = t2.merge(cm[["series", "lead", "period", "kind", "committed_gain_pct", "committed_two_way_p",
                      "committed_wcb_p"]], on=["series", "lead", "period", "kind"], how="left")
    t1.to_csv(TABLE_DIR / "a6_E1_table1.csv", index=False)
    t2.to_csv(TABLE_DIR / "a6_E1_table2.csv", index=False)

    # Side by side and sign changes (R5 input).
    rows = []
    for tab, keys in [(t1, ["window", "series", "lead", "kind"]), (t2, ["period", "series", "lead", "kind"])]:
        w = tab.pivot_table(index=keys, columns="bfs_vintage",
                            values=["gain_pct", "wcb_p", "fixedb_p", "significant_conservative"],
                            aggfunc="first")
        w.columns = [f"{a}__{b}" for a, b in w.columns]
        w = w.reset_index()
        if "window" in w:
            w = w.rename(columns={"window": "period"})
        rows.append(w)
    side = pd.concat(rows, ignore_index=True)
    g0, g1 = side["gain_pct__final_2026-10-14"], side["gain_pct__current_2026-12-29"]
    side["gain_change_pct_points"] = g1 - g0
    side["sign_change"] = np.sign(g0) != np.sign(g1)
    side.to_csv(TABLE_DIR / "a6_E1_side_by_side.csv", index=False)

    # Size of the BFS revisions in the predictors (descriptive).
    rev = []
    a = committed[committed["seasonal_adj"] == NSA]
    b = dec_fc[dec_fc["seasonal_adj"] == NSA]
    for s, col in SERIES.items():
        d = (b[f"{col}_yoy_lag0"] - a[f"{col}_yoy_lag0"]).abs()
        for y, g in d.groupby(a["year"]):
            if g.notna().any():
                rev.append({"series": s, "year": int(y), "n": int(g.notna().sum()),
                            "share_changed": float((g > 1e-12).mean()), "mean_abs_diff_yoy": float(g.mean()),
                            "max_abs_diff_yoy": float(g.max())})
    pd.DataFrame(rev).to_csv(TABLE_DIR / "a6_E1_predictor_revisions.csv", index=False)

    acc = side[side["kind"] == "mse"]
    print("  Accuracy gain vs. benchmark (% of MSE), 14 Oct -> 29 Dec BFS:")
    for _, r in acc.iterrows():
        print(f"    {r['period']:13s} {r['series']:3s} h={r['lead']}  {r['gain_pct__final_2026-10-14']:+7.2f} -> "
              f"{r['gain_pct__current_2026-12-29']:+7.2f}{'  SIGN CHANGE' if r['sign_change'] else ''}")
    return {"side": side}


# =====================================================================
# E2
# =====================================================================

def _read_alfred_csvs(paths: list[Path], sid: str) -> pd.DataFrame:
    """Long frame: own_vintage, obs_date, value."""
    frames = []
    for p in paths:
        df = pd.read_csv(p, dtype=str)
        df = df.melt(id_vars="observation_date", var_name="col", value_name="value")
        df["own_vintage"] = pd.to_datetime(df["col"].str.replace(f"{sid}_", "", regex=False), format="%Y%m%d")
        df["value"] = pd.to_numeric(df["value"], errors="coerce")
        frames.append(df[["own_vintage", "observation_date", "value"]])
    out = pd.concat(frames, ignore_index=True)
    out["obs_date"] = pd.to_datetime(out["observation_date"])
    return out.drop(columns="observation_date")


def load_alfred() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Download (or re-use) every series; return
    quarterly totals by (series, freq, geo, own_vintage, year, quarter) and
    the vintage list by series ID."""
    t0 = time.time()
    paths = F.fetch_all_alfred(STATES)
    print(f"  ALFRED files ready ({time.time() - t0:.0f}s)", flush=True)
    out, vlist = [], []
    for (label, freq, st), ps in paths.items():
        sid = f"{F.ALFRED_PREFIX[label][freq]}{st}"
        listed = F.alfred_vintage_dates(sid)
        vlist += [{"series": label, "freq": freq, "geo": st, "series_id": sid, "vintage": v} for v in listed]
        df = _read_alfred_csvs(ps, sid)
        df["year"], df["month"] = df["obs_date"].dt.year, df["obs_date"].dt.month
        if freq == "quarterly":
            if not df["month"].isin([1, 4, 7, 10]).all():
                raise RuntimeError(f"{sid}: quarterly observations not on quarter starts")
            df["quarter"] = (df["month"] - 1) // 3 + 1
            q = df[["own_vintage", "year", "quarter", "value"]]
        else:
            df["quarter"] = (df["month"] - 1) // 3 + 1
            q = (df.groupby(["own_vintage", "year", "quarter"])["value"]
                 .agg(lambda s: s.sum() if s.notna().sum() == 3 else np.nan).reset_index())
        q = q.assign(series=label, freq=freq, geo=st)
        out.append(q)
    return pd.concat(out, ignore_index=True), pd.DataFrame(vlist)


def as_of(q: pd.DataFrame, label: str, date: pd.Timestamp) -> pd.DataFrame:
    """Each state's quarterly series as published on `date`: its latest own
    vintage on or before `date` (ALFRED's as-of convention), within the
    series family (quarterly before February 2021, monthly after)."""
    sub = q[(q["series"] == label) & (q["own_vintage"] <= date)]
    if sub.empty:
        return sub
    latest = sub.groupby("geo")["own_vintage"].transform("max")
    return sub[sub["own_vintage"] == latest]


def vintage_lags(qv: pd.DataFrame, col: str) -> pd.DataFrame:
    """Quarterly totals of one vintage -> YoY log change -> lags 0-4 on a
    complete quarter grid (as run_addendum5.quarterly_yoy_lags)."""
    q = qv[["geo", "year", "quarter", "value"]].copy()
    q["qd"] = qdate(q["year"], q["quarter"])
    grid = pd.MultiIndex.from_product([sorted(q["geo"].unique()), range(int(q["qd"].min()), int(q["qd"].max()) + 1)],
                                      names=["geo", "qd"]).to_frame(index=False)
    q = grid.merge(q.drop(columns=["year", "quarter"]), on=["geo", "qd"], how="left").sort_values(["geo", "qd"])
    q["year"], q["quarter"] = (q["qd"] - 1) // 4, (q["qd"] - 1) % 4 + 1
    logv = np.log(q["value"].where(q["value"] > 0))
    q["yoy"] = logv - logv.groupby(q["geo"]).shift(4)
    for lag in BFS_LAGS:
        q[f"{col}_yoy_lag{lag}"] = q.groupby("geo")["yoy"].shift(lag)
    return q[["geo", "year", "quarter"] + [f"{col}_yoy_lag{lag}" for lag in BFS_LAGS]]



def level_yoy_check(a: pd.DataFrame, b: pd.DataFrame, y0: int, y1: int) -> dict:
    """Quarterly totals a vs b (geo, year, quarter, value): levels and the
    YoY log change of each (computed within each source)."""
    la, lb = vintage_lags(a, "x"), vintage_lags(b, "x")
    m = a.merge(b, on=["geo", "year", "quarter"], suffixes=("_a", "_b")).dropna(subset=["value_a", "value_b"])
    z = la.merge(lb, on=["geo", "year", "quarter"], suffixes=("_a", "_b")).dropna(
        subset=["x_yoy_lag0_a", "x_yoy_lag0_b"])
    m, z = in_years(m, y0, y1), in_years(z, y0, y1)
    ratio = m["value_a"] / m["value_b"]
    dy = z["x_yoy_lag0_a"] - z["x_yoy_lag0_b"]
    return {"n_state_quarters": len(m),
            "first_quarter": qlabel(int(qdate(m["year"], m["quarter"]).min())),
            "last_quarter": qlabel(int(qdate(m["year"], m["quarter"]).max())),
            "share_identical": float((m["value_a"] == m["value_b"]).mean()),
            "median_ratio": float(ratio.median()), "p05_ratio": float(ratio.quantile(0.05)),
            "p95_ratio": float(ratio.quantile(0.95)),
            "mean_abs_rel_diff": float((ratio - 1).abs().mean()), "max_abs_rel_diff": float((ratio - 1).abs().max()),
            "n_yoy": len(z), "mean_abs_yoy_diff": float(dy.abs().mean()), "max_abs_yoy_diff": float(dy.abs().max()),
            "corr_yoy": float(z["x_yoy_lag0_a"].corr(z["x_yoy_lag0_b"]))}


def predict_with_vintage(nsa_final: pd.DataFrame, lags: pd.DataFrame, col: str, h: int, t: int,
                         states: list[str]) -> pd.DataFrame:
    """Common procedure for one target quarter t, with the application
    predictor (training and forecast rows) taken from one vintage."""
    c = f"{col}_yoy_lag{h}"
    df = nsa_final.drop(columns=[c]).merge(lags[["geo", "year", "quarter", c]], on=["geo", "year", "quarter"],
                                           how="left")
    return expanding_window_predict(df, BENCHMARK_COLS + [c], TARGET, states, fit_predict_ols, eval_quarters=[t])


def e2() -> None:
    print("\n[E2] Real-time BFS vintages (ALFRED)", flush=True)
    q, vlist = load_alfred()
    committed = pd.read_csv(PROCESSED_DIR / "forecast_dataset.csv")
    nsa = committed[committed["seasonal_adj"] == NSA].copy()
    states = sorted(committed["geo"].unique())
    targets = list(range(qd_of(E2_FIRST_TARGET), qd_of(E2_LAST_TARGET) + 1))

    # ---- vintage lists (consistency across states)
    vl = vlist.groupby(["series", "freq", "vintage"])["geo"].nunique().reset_index(name="n_states_listing")
    vl.to_csv(TABLE_DIR / "a6_E2_vintage_lists.csv", index=False)

    # ---- check: quarterly-series totals vs sums of months (levels and YoY)
    chk = []
    for label in SERIES:
        qq = as_of(q[q["freq"] == "quarterly"], label, pd.Timestamp("2021-01-14"))
        mm = as_of(q[q["freq"] == "monthly"], label, pd.Timestamp("2021-02-10"))
        fin = final_quarterly(label)
        for name, other in [("sum of months, monthly vintage 2021-02-10", mm),
                            ("sum of months, final file 2026-10-14", fin)]:
            for scope, y0, y1 in [("all", 2004, 2020), ("2010-2020", 2010, 2020)]:
                chk.append({"series": label, "quarterly_series": "ALFRED quarterly vintage 2021-01-14",
                            "compared_with": name, "years": scope,
                            **level_yoy_check(qq, other, y0, y1)})
        # by year, against the first monthly vintage (descriptive detail)
        for y in range(2005, 2021):
            chk.append({"series": label, "quarterly_series": "ALFRED quarterly vintage 2021-01-14",
                        "compared_with": "sum of months, monthly vintage 2021-02-10", "years": str(y),
                        **level_yoy_check(qq, mm, y, y)})
    chk = pd.DataFrame(chk)
    chk.to_csv(TABLE_DIR / "a6_E2_quarterly_vs_monthly_check.csv", index=False)
    print(chk[chk["years"].isin(["all", "2010-2020"])][
        ["series", "compared_with", "years", "n_state_quarters", "share_identical", "median_ratio",
         "mean_abs_yoy_diff", "corr_yoy"]].round(4).to_string(index=False))

    # ---- first vintage containing each target quarter, per series
    union = {label: sorted(vlist.loc[vlist["series"] == label, "vintage"].unique()) for label in SERIES}
    vmap = []
    for label in SERIES:
        start = 0
        for t in targets:
            yr, qu = (t - 1) // 4, (t - 1) % 4 + 1
            rows_t = q[(q["series"] == label) & (q["year"] == yr) & (q["quarter"] == qu) & q["value"].notna()]
            have_t = set(zip(rows_t["freq"], rows_t["geo"], rows_t["own_vintage"]))
            chosen = None
            # first vintages are non-decreasing in t, so the scan resumes where the last one stopped
            for i in range(start, len(union[label])):
                v = union[label][i]
                d = pd.Timestamp(v)
                freq = "quarterly" if d < pd.Timestamp("2021-02-01") else "monthly"
                lst = vlist[(vlist["series"] == label) & (vlist["freq"] == freq) & (vlist["vintage"] <= v)]
                latest = lst.groupby("geo")["vintage"].max()  # each state's series as of date v
                n_have = sum((freq, g, pd.Timestamp(lv)) in have_t for g, lv in latest.items())
                if n_have == len(STATES):
                    chosen, start = (v, freq), i
                    break
            if chosen is None:
                raise RuntimeError(f"{label} {qlabel(t)}: no vintage contains the quarter for all states")
            vmap.append({"series": label, "target_quarter": qlabel(t), "qd": t, "vintage": chosen[0],
                         "family": chosen[1]})
    vmap = pd.DataFrame(vmap)
    vmap.drop(columns="qd").to_csv(TABLE_DIR / "a6_E2_vintage_map.csv", index=False)

    # ---- pipeline check: the same code fed final data reproduces rq2_predictions
    rq2 = pd.read_csv(TABLE_DIR / "rq2_predictions.csv")
    worst = 0.0
    for label in SERIES:
        col = SERIES[label]
        lags = vintage_lags(final_quarterly(label), col)
        for h in E2_LEADS:
            p = pd.concat([predict_with_vintage(nsa, lags, col, h, t, states) for t in targets], ignore_index=True)
            _, d = max_abs_diff(p.rename(columns={"prediction": "x"}), rq2, [("x", f"pred_{label}_h{h}")])
            worst = max(worst, d)
    print(f"  pipeline check (final data through the vintage code vs rq2_predictions): max|diff| {worst:.1e}")
    if worst > TOL:
        raise RuntimeError("E2 pipeline check failed")

    # ---- real-time forecasts
    base = rq2[(qdate(rq2["year"], rq2["quarter"]) >= targets[0]) & (qdate(rq2["year"], rq2["quarter"]) <= targets[-1])]
    merged = base[["geo", "state_name", "year", "quarter", TARGET, "pred_benchmark"]
                  + [f"pred_{s}_h{h}" for s in SERIES for h in E2_LEADS]].rename(
        columns={f"pred_{s}_h{h}": f"pred_final_{s}_h{h}" for s in SERIES for h in E2_LEADS})
    rev = []
    t0 = time.time()
    for label in SERIES:
        col = SERIES[label]
        cache = {}
        out = {h: [] for h in E2_LEADS}
        for r in vmap[vmap["series"] == label].itertuples():
            key = r.vintage
            if key not in cache:
                cache[key] = vintage_lags(as_of(q[q["freq"] == r.family], label, pd.Timestamp(r.vintage)), col)
            lags = cache[key]
            for h in E2_LEADS:
                p = predict_with_vintage(nsa, lags, col, h, r.qd, states)
                out[h].append(p[KEYS + ["prediction"]])
                # predictor revision at the forecast rows (real-time minus final)
                c = f"{col}_yoy_lag{h}"
                rt_x = lags[(qdate(lags["year"], lags["quarter"]) == r.qd)][["geo", c]]
                fin_x = nsa[qdate(nsa["year"], nsa["quarter"]) == r.qd][["geo", c]]
                m = rt_x.merge(fin_x, on="geo", suffixes=("_rt", "_final"))
                dd = m[f"{c}_rt"] - m[f"{c}_final"]
                rev.append({"series": label, "lead": h, "target_quarter": r.target_quarter, "vintage": r.vintage,
                            "n": int(dd.notna().sum()), "mean_abs_revision_yoy": float(dd.abs().mean()),
                            "max_abs_revision_yoy": float(dd.abs().max()), "mean_revision_yoy": float(dd.mean()),
                            "corr_rt_final": float(m[f"{c}_rt"].corr(m[f"{c}_final"]))})
        for h in E2_LEADS:
            p = pd.concat(out[h], ignore_index=True).rename(columns={"prediction": f"pred_rt_{label}_h{h}"})
            merged = merged.merge(p, on=KEYS, how="left")
        print(f"  real-time forecasts {label} done ({time.time() - t0:.0f}s)", flush=True)
    merged.to_csv(TABLE_DIR / "a6_E2_predictions.csv", index=False)
    pd.DataFrame(rev).to_csv(TABLE_DIR / "a6_E2_predictor_revisions.csv", index=False)

    # ---- comparisons
    rows, qrows = [], []
    for label in SERIES:
        for h in E2_LEADS:
            rt, fin = f"pred_rt_{label}_h{h}", f"pred_final_{label}_h{h}"
            common = merged.dropna(subset=[TARGET, "pred_benchmark", rt, fin])
            for pname, q0, q1, desc, status in E2_PERIODS:
                sub = in_quarters(common, q0, q1)
                for comp, ref, mod, kinds in [("real-time vs benchmark", "pred_benchmark", rt, KINDS),
                                              ("final vs benchmark", "pred_benchmark", fin, KINDS),
                                              ("real-time vs final", fin, rt, ["mse", "mae"])]:
                    for kind in kinds:
                        r = comparison_row(sub, ref, mod, kind, desc)
                        rows.append({"series": label, "tier": E2_SERIES_TIER[label], "lead": h, "period": pname,
                                     "period_status": status, "comparison": comp, "kind": kind, **r})
            # quarter-level cross-state mean squared-error differentials (descriptive)
            e_b = (common[TARGET] - common["pred_benchmark"]) ** 2
            for nm, c in [("rt", rt), ("final", fin)]:
                common = common.assign(**{f"d_{nm}": e_b - (common[TARGET] - common[c]) ** 2})
            g = common.groupby(["year", "quarter"])[["d_rt", "d_final"]].mean().reset_index()
            g["bench_mse"] = e_b.groupby([common["year"], common["quarter"]]).mean().values
            for x in g.itertuples():
                qrows.append({"series": label, "lead": h, "target_quarter": f"{x.year}Q{x.quarter}",
                              "mean_sq_diff_rt_vs_benchmark": x.d_rt, "mean_sq_diff_final_vs_benchmark": x.d_final,
                              "benchmark_mse": x.bench_mse})
    comp = pd.DataFrame(rows)
    comp.to_csv(TABLE_DIR / "a6_E2_comparisons.csv", index=False)
    qr = pd.DataFrame(qrows).merge(vmap[["series", "target_quarter", "vintage"]], on=["series", "target_quarter"])
    qr.to_csv(TABLE_DIR / "a6_E2_quarterly.csv", index=False)

    # ---- side by side: real-time vs final gain against the benchmark (R5 input)
    a = comp[comp["comparison"] == "real-time vs benchmark"].set_index(["series", "lead", "period", "kind"])
    b = comp[comp["comparison"] == "final vs benchmark"].set_index(["series", "lead", "period", "kind"])
    side = pd.DataFrame({
        "tier": a["tier"], "period_status": a["period_status"], "n": a["n"],
        "gain_pct_final": b["gain_pct"], "gain_pct_realtime": a["gain_pct"],
        "wcb_p_final": b.get("wcb_p"), "wcb_p_realtime": a.get("wcb_p"),
        "fixedb_p_final": b.get("fixedb_p"), "fixedb_p_realtime": a.get("fixedb_p"),
        "significant_conservative_final": b.get("significant_conservative"),
        "significant_conservative_realtime": a.get("significant_conservative"),
        # direction-aware flags: the conservative flag alone also marks significant losses
        "significant_gain_final": b.get("significant_gain"), "significant_loss_final": b.get("significant_loss"),
        "significant_gain_realtime": a.get("significant_gain"), "significant_loss_realtime": a.get("significant_loss"),
    }).reset_index()
    side["revision_effect_pct_points"] = side["gain_pct_realtime"] - side["gain_pct_final"]
    side["sign_change"] = np.sign(side["gain_pct_final"]) != np.sign(side["gain_pct_realtime"])
    side.to_csv(TABLE_DIR / "a6_E2_side_by_side.csv", index=False)
    print("  Accuracy gain vs. benchmark (% of MSE), final -> real-time:")
    for r in side[side["kind"] == "mse"].itertuples():
        print(f"    {r.series:3s} h={r.lead} {r.period:14s} {r.gain_pct_final:+7.2f} -> {r.gain_pct_realtime:+7.2f}"
              f"{'  SIGN CHANGE' if r.sign_change else ''}")


_FINAL_Q: dict[str, pd.DataFrame] = {}


def final_quarterly(label: str) -> pd.DataFrame:
    """Quarterly NSA sums (all three months) of one series from the
    14 October 2026 file, 51 states, via the project's own aggregation."""
    if "bfs" not in _FINAL_Q:
        _FINAL_Q["bfs"] = clean_bfs_in_memory(RAW_OCT)
    bfs = _FINAL_Q["bfs"]
    b = bfs[(bfs["seasonal_adj"] == NSA) & bfs["geo"].isin(STATES)]
    wide = bp._bfs_to_quarterly(b)
    return wide[["geo", "year", "quarter", SERIES[label]]].rename(columns={SERIES[label]: "value"})


# =====================================================================
# E3
# =====================================================================

def parse_births_table(path: Path) -> pd.DataFrame:
    """National SA establishment births (levels, thousands) from the
    'establishment births and deaths, seasonally adjusted' table of a BED
    news release (preformatted text inside the HTML)."""
    raw = path.read_text(encoding="utf-8", errors="replace")
    text = unescape(re.sub(r"<[^>]+>", " ", raw))
    m = re.search(r"Table \d+\.\s*Private[- ]sector establishment births and deaths,\s*seasonally adjusted", text,
                  flags=re.I)
    if not m:
        raise RuntimeError(f"births table not found in {path.name}")
    body = text[m.end():]
    end = re.search(r"\n\s*\(1\)\s", body)  # the first footnote, at the start of a line
    body = body[:end.start()] if end else body
    rows, year = [], None
    for line in body.splitlines():
        mm = re.match(r"\s*(\d{4})?\s*(March|June|September|December)\s+(N/A|[\d,]+)", line)
        if not mm:
            continue
        if mm.group(1):
            year = int(mm.group(1))
        lvl = np.nan if mm.group(3) == "N/A" else float(mm.group(3).replace(",", ""))
        rows.append({"year": year, "quarter": MONTH_TO_Q[mm.group(2)], "births_sa_level": lvl})
    if not rows:
        raise RuntimeError(f"no rows parsed in {path.name}")
    return pd.DataFrame(rows)


def e3() -> None:
    print("\n[E3] National BED revisions (archived news releases)", flush=True)
    try:
        idx = F.bls_page(BLS_INDEX_URL, "index_cewbd.htm")
    except PermissionError as e:
        print(f"  BLS blocked access ({e}); E3 not run.")
        pd.DataFrame([{"status": f"blocked: {e}"}]).to_csv(TABLE_DIR / "a6_E3_status.csv", index=False)
        return
    html = idx.read_text(encoding="utf-8", errors="replace")
    names = sorted(set(re.findall(r"/news\.release/archives/(cewbd_\d{8}\.htm)", html)))
    rel = pd.DataFrame({"file": names})
    rel["release_date"] = pd.to_datetime(rel["file"].str[6:14], format="%m%d%Y")
    rel = rel[rel["release_date"] >= pd.Timestamp(E3_FIRST_RELEASE)].sort_values("release_date")
    print(f"  {len(rel)} releases from {rel['release_date'].min().date()} to {rel['release_date'].max().date()}")
    tabs = []
    for r in rel.itertuples():
        try:
            p = F.bls_page(BLS_ARCHIVE_URL + r.file, f"releases/{r.file}")
        except PermissionError as e:
            print(f"  BLS blocked access ({e}); stopping E3 downloads.")
            break
        t = parse_births_table(p).dropna(subset=["births_sa_level"])
        t["release_date"] = r.release_date
        t["release_file"] = r.file
        t["qd"] = qdate(t["year"], t["quarter"])
        t["newest_in_release"] = t["qd"] == t["qd"].max()
        # YoY log change within the same release
        lv = t.set_index("qd")["births_sa_level"]
        t["yoy_in_release"] = np.log(t["births_sa_level"].values) - np.log(lv.reindex(t["qd"] - 4).values)
        tabs.append(t)
    allrel = pd.concat(tabs, ignore_index=True)
    allrel.to_csv(TABLE_DIR / "a6_E3_release_values.csv", index=False)

    first = allrel.sort_values(["release_date", "qd"]).drop_duplicates("qd", keep="first").sort_values("qd")
    # Reference quarters whose first publication is the newest quarter of a
    # release (from the May 2009 release, whose newest quarter is 2008Q3).
    first = first[first["newest_in_release"]]

    bed = pd.read_csv(PROCESSED_DIR / "bed_state_establishment_births_deaths.csv", dtype={"state_code": str})
    cur = bed[(bed["state_code"] == "00") & (bed["dataclass"] == "Establishment Births")
              & (bed["seasonal_adj"] == "Seasonally adjusted") & (bed["ratelevel"] == "Level")]
    cur = cur.assign(qd=qdate(cur["year"], cur["quarter"])).set_index("qd")["value"].sort_index()
    cur_yoy = np.log(cur) - np.log(cur.reindex(cur.index - 4).values)
    first["births_current"] = first["qd"].map(cur)
    first["yoy_current"] = first["qd"].map(cur_yoy)
    first = first.rename(columns={"births_sa_level": "births_first_published", "yoy_in_release": "yoy_first_published"})
    first["revision_yoy"] = first["yoy_current"] - first["yoy_first_published"]
    first["revision_level_pct"] = 100 * (first["births_current"] / first["births_first_published"] - 1)
    first["ref_quarter"] = first["qd"].map(qlabel)
    first = first.dropna(subset=["yoy_current"])
    first[["ref_quarter", "year", "quarter", "release_date", "release_file", "births_first_published",
           "births_current", "yoy_first_published", "yoy_current", "revision_yoy", "revision_level_pct"]].to_csv(
        TABLE_DIR / "a6_E3_first_vs_current.csv", index=False)

    def summ(g):
        a = g["revision_yoy"].abs()
        return pd.Series({"n_quarters": len(g), "mean_abs_revision_yoy": a.mean(), "max_abs_revision_yoy": a.max(),
                          "median_abs_revision_yoy": a.median(),
                          "mean_revision_yoy": g["revision_yoy"].mean(),
                          "mean_abs_revision_level_pct": g["revision_level_pct"].abs().mean()})
    by_year = first.groupby("year").apply(summ, include_groups=False).reset_index()
    allr = summ(first).to_frame().T.assign(year="all")
    # 2025: first publication equals the current file (zero by construction).
    # 2013-14: BED's 2013Q1 births are not comparable with earlier quarters
    # (December 2013 release: home-based services reclassified out of NAICS
    # 814110), which also distorts 2014Q1's YoY.
    ex25 = summ(first[first["year"] != 2025]).to_frame().T.assign(year="all excl. 2025")
    ex = summ(first[~first["year"].isin([2013, 2014, 2025])]).to_frame().T.assign(year="all excl. 2013-14 and 2025")
    by_year["note"] = by_year["year"].map({2013: "2013Q1 comparability break (BLS)", 2014: "2014Q1 YoY base is 2013Q1",
                                           2025: "zero by construction"}).fillna("")
    out = pd.concat([by_year, allr, ex25, ex], ignore_index=True)
    out.to_csv(TABLE_DIR / "a6_E3_revisions_by_year.csv", index=False)
    print(out.round(4).to_string(index=False))
    missing = sorted(set(range(int(first["qd"].min()), int(first["qd"].max()) + 1)) - set(first["qd"]))
    print(f"  reference quarters {first['ref_quarter'].iloc[0]}-{first['ref_quarter'].iloc[-1]}; "
          f"quarters not first published as a release's newest quarter: {[qlabel(x) for x in missing]}")


def main() -> None:
    t0 = time.time()
    which = set(sys.argv[1:]) or {"e1", "e2", "e3"}
    if "e1" in which:
        e1()
    if "e2" in which:
        e2()
    if "e3" in which:
        e3()
    print(f"\nDone in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
