"""
Addendum 6, stream D, phase 2 (pre_analysis_plan_addendum_6.md, items D1-D4 and F3).

The strongest simple benchmark was fixed in phase 1 (run_addendum6_d_select.py,
committed 4a8311a): D1 (f), the two-step benchmark. Implementation choices for
this phase were written down before any model below was run (see the docstrings
and the stream report).

  D1  all applications (state, BA) and national applications (NAT) at leads 0
      and 3 added to the original benchmark and to each benchmark (a)-(f).
  D2  rich benchmark = D1 (f) + CES payroll employment + QCEW establishments;
      then + all applications / high-propensity applications at leads 0 and 3.
  D3  true horizons k = 1-3 (original benchmark form), + BA / HBA for quarter t.
  D4  all applications at leads 0-4 jointly vs the original benchmark.
  F3  D1 (f) with national applications in its national equation, vs the pooled
      state-applications model and vs D1 (f).

How regressors enter the two-step benchmark (f):
  national equation  national births YoY on its lags 3-5, quarter indicators,
                     constant, plus national regressors;
  deviation equation (state - national births YoY) on its lags 3-5, state and
                     quarter indicators, constant, plus state-minus-national
                     regressors.
  + NAT_h            NAT_h in the national equation only.
  + state BA_h       NAT_h in the national equation and (BA_h - NAT_h) in the
                     deviation equation (the state series split into national
                     + deviation). HBA likewise with national HBA.
  + CES, QCEW (D2)   national CES / QCEW in the national equation, state minus
                     national in the deviation equation.
  No-change (a) + x: y = beta * x (no constant, no indicators), the only model
                     that nests the zero forecast.
  BIC (e) + x:       the benchmark's BIC order at that origin (committed
                     a6_D1_bic_orders.csv), plus x.

Inference: a6_inference.standard_comparison for every comparison and period;
'cw' where the reference is nested in the model, 'mse' and 'mae' always.

Usage:
    python run_addendum6_d.py
"""

from __future__ import annotations

import gzip
import json

import numpy as np
import pandas as pd
import statsmodels.api as sm

from a6_d_models import design, load_panel, national_births
from a6_inference import DESCRIPTIVE_PERIODS, PERIODS, standard_comparison
from run_addendum5 import quarterly_yoy_lags
from run_addendum6_d_select import (
    CES_API_URL,
    CES_DIR,
    EXCLUDED_YEARS,
    QCEW_DIR,
    QCEW_YEARS,
    _cached,
    _Http,
    _record,
    state_codes,
)
from run_phase5_evaluation import KEYS, PROCESSED_DIR, TABLE_DIR, TARGET, qdate

NSA = "Not seasonally adjusted"
LEADS = [0, 3]
OWN = ["own_lag3", "own_lag4", "own_lag5"]
NATC = ["nat_lag3", "nat_lag4", "nat_lag5"]
DEVC = ["dev_lag3", "dev_lag4", "dev_lag5"]
NAT_CES_SERIES = "CEU0500000001"
NAT_CES_CHUNKS = [(2005, 2014), (2015, 2024), (2025, 2026)]
KINDS_NESTED = ["cw", "mse", "mae"]
KINDS_NONNESTED = ["mse", "mae"]


# ================================================================ data

def national_ces() -> pd.DataFrame:
    """National CES total private NSA (CEU0500000001), months 1-2 average, YoY (BLS API v1)."""
    http = None
    rows = []
    for a, b in NAT_CES_CHUNKS:
        name = f"ces_api_v1_{NAT_CES_SERIES}_{a}-{b}.json"
        if not _cached(CES_DIR, name):
            http = http or _Http()
            r = http.post(CES_API_URL, {"seriesid": [NAT_CES_SERIES], "startyear": str(a), "endyear": str(b)})
            if r.json().get("status") != "REQUEST_SUCCEEDED":
                raise RuntimeError(f"BLS API: {r.json().get('status')} {r.json().get('message')}")
            (CES_DIR / name).write_bytes(r.content)
            _record(CES_DIR, name)
            print(f"  downloaded {name}")
        for s in json.loads((CES_DIR / name).read_text(encoding="utf-8"))["Results"]["series"]:
            for d in s["data"]:
                if d["period"][0] == "M" and d["period"] != "M13":
                    rows.append({"year": int(d["year"]), "month": int(d["period"][1:]), "value": float(d["value"])})
    m = pd.DataFrame(rows).drop_duplicates()
    m = m[m["month"] % 3 != 0]
    m["quarter"] = (m["month"] - 1) // 3 + 1
    q = m.groupby(["year", "quarter"])["value"].agg(["mean", "count"]).reset_index()
    q["avg"] = q["mean"].where(q["count"] == 2)
    q["qd"] = qdate(q["year"], q["quarter"])
    q = q.set_index("qd").reindex(range(int(q["qd"].min()), int(q["qd"].max()) + 1))
    q["nat_ces_yoy"] = np.log(q["avg"]) - np.log(q["avg"].shift(4))
    return q.reset_index()[["qd", "nat_ces_yoy"]]


def national_qcew() -> pd.DataFrame:
    """Sum of the 51 states' QCEW private establishment counts by data quarter, YoY."""
    sc = set(state_codes()["state_code"])
    frames = []
    for y in QCEW_YEARS:
        with gzip.open(QCEW_DIR / f"qcew_{y}_qtrly_by_industry_10_total_all_industries.csv.gz", "rt",
                       encoding="utf-8", errors="replace") as f:
            q = pd.read_csv(f, dtype=str)
        est = "qtrly_estabs_count" if "qtrly_estabs_count" in q.columns else "qtrly_estabs"
        q = q[(q["own_code"] == "5") & (q["industry_code"] == "10") & (q["agglvl_code"] == "51")
              & (q["size_code"] == "0") & q["area_fips"].str.match(r"^\d{2}000$")]
        q = q[q["area_fips"].str[:2].isin(sc)]
        frames.append(pd.DataFrame({"year": q["year"].astype(int), "quarter": q["qtr"].astype(int),
                                    "estabs": pd.to_numeric(q[est])}))
    q = pd.concat(frames).groupby(["year", "quarter"])["estabs"].agg(["sum", "count"]).reset_index()
    if not (q["count"] == 51).all():
        raise RuntimeError("national QCEW: a quarter lacks 51 states")
    q["ref_qd"] = qdate(q["year"], q["quarter"])
    q = q.set_index("ref_qd").reindex(range(int(q["ref_qd"].min()), int(q["ref_qd"].max()) + 1))
    q["nat_qcew_yoy"] = np.log(q["sum"]) - np.log(q["sum"].shift(4))
    return q.reset_index()[["ref_qd", "nat_qcew_yoy"]]


def build_data():
    df = load_panel()
    states = sorted(df["geo"].unique())
    eval_q = sorted(df.loc[df["year"].between(2010, 2025), "qd"].unique())
    bfs = pd.read_csv(PROCESSED_DIR / "bfs_state_applications.csv")
    natapp = None
    for series, name in [("BA_BA", "NAT"), ("BA_HBA", "NATHBA")]:
        us = bfs[(bfs["series"] == series) & (bfs["seasonal_adj"] == NSA) & (bfs["geo"] == "US")]
        n = quarterly_yoy_lags(us, name).drop(columns="geo")
        natapp = n if natapp is None else natapp.merge(n, on=["year", "quarter"], how="outer")
    natapp["qd"] = qdate(natapp["year"], natapp["quarter"])
    natapp = natapp.drop(columns=["year", "quarter"])

    # timely indicators: state values (committed D2 file) and national counterparts
    ind = pd.read_csv(TABLE_DIR / "a6_D2_indicators.csv")
    ind["qd"] = qdate(ind["year"], ind["quarter"])
    ind["ref_qd"] = qdate(ind["qcew_ref_year"], ind["qcew_ref_quarter"])
    nat_ind = (ind[["qd", "ref_qd"]].drop_duplicates()
               .merge(national_ces(), on="qd", how="left").merge(national_qcew(), on="ref_qd", how="left"))
    if nat_ind["qd"].duplicated().any():
        raise RuntimeError("one QCEW reference quarter per target quarter expected")

    nat = national_births().merge(natapp, on="qd", how="left").merge(
        nat_ind[["qd", "nat_ces_yoy", "nat_qcew_yoy"]], on="qd", how="left")
    nat["geo"] = "US"

    df = df.merge(natapp, on="qd", how="left").merge(nat[["qd", "nat_yoy", "nat_ces_yoy", "nat_qcew_yoy"]],
                                                     on="qd", how="left")
    df = df.merge(ind[["geo", "qd", "ces_m12_yoy", "qcew_estabs_yoy"]], on=["geo", "qd"], how="left")
    df = df.sort_values(["geo", "qd"]).reset_index(drop=True)
    df["dev_yoy"] = df[TARGET] - df["nat_yoy"]
    g = df.groupby("geo")["dev_yoy"]
    for lag in (3, 4, 5):
        df[f"dev_lag{lag}"] = g.shift(lag)
    for h in range(5):
        df[f"DEVBA_lag{h}"] = df[f"BA_BA_yoy_lag{h}"] - df[f"NAT_yoy_lag{h}"]
        df[f"DEVHBA_lag{h}"] = df[f"BA_HBA_yoy_lag{h}"] - df[f"NATHBA_yoy_lag{h}"]
    df["dev_ces"] = df["ces_m12_yoy"] - df["nat_ces_yoy"]
    df["dev_qcew"] = df["qcew_estabs_yoy"] - df["nat_qcew_yoy"]
    nat_ind.merge(nat[["qd", "year", "quarter"]], on="qd").drop(columns=["qd", "ref_qd"]).to_csv(
        TABLE_DIR / "a6_D2_national_indicators.csv", index=False)
    return df, nat, states, eval_q


# ================================================================ forecast loops

def loop(df, cols, label, eval_q, states, quarter=True, const=True, window=None, gap=3,
         min_train=None, by_origin_cols=None):
    """Common procedure, generalized: training rows have target quarter <= t - gap
    (and >= t - gap - window + 1 with a rolling window). by_origin_cols: optional
    {t: cols} overriding cols per origin. Returns KEYS + prediction + train_n."""
    out = []
    for t in sorted(eval_q):
        c = by_origin_cols[t] if by_origin_cols is not None else cols
        top = t - gap
        m = df["qd"] <= top
        if window is not None:
            m &= df["qd"] >= top - window + 1
        tr = df[m].dropna(subset=c + [label])
        te = df[df["qd"] == t].dropna(subset=c)
        if len(te) == 0:
            continue
        if min_train is not None and len(tr) < min_train:
            raise RuntimeError(f"origin {t}: only {len(tr)} training rows")
        Xtr = design(tr, c, states, quarter)
        Xte = design(te, c, states, quarter).reindex(columns=Xtr.columns, fill_value=0)
        A, B = Xtr.to_numpy(float), Xte.to_numpy(float)
        if const:
            A, B = sm.add_constant(A, has_constant="add"), sm.add_constant(B, has_constant="add")
        if A.shape[0] <= A.shape[1]:
            raise RuntimeError(f"origin {t}: {A.shape[0]} rows for {A.shape[1]} parameters")
        res = sm.OLS(tr[label].to_numpy(float), A).fit()
        o = te[["geo", "year", "quarter", "qd"]].copy()
        o["prediction"] = res.predict(B)
        o["train_n"] = len(tr)
        o["train_k"] = A.shape[1]
        out.append(o)
    return pd.concat(out, ignore_index=True)


def two_step(df, nat, states, eval_q, nat_extra=(), dev_extra=(), nat_rows=None):
    """D1 (f) with optional extra regressors. nat_rows: optional boolean mask
    restricting the national training rows (same-sample sensitivity)."""
    n = nat if nat_rows is None else nat[nat_rows]
    nf = loop(n, NATC + list(nat_extra), "nat_yoy", eval_q, None, min_train=1)
    if len(nf) != len(eval_q):
        raise RuntimeError("national equation: missing origins")
    dfc = loop(df, DEVC + list(dev_extra), "dev_yoy", eval_q, states)
    out = dfc.merge(nf[["qd", "prediction", "train_n", "train_k"]].rename(
        columns={"prediction": "nat_fc", "train_n": "nat_train_n", "train_k": "nat_train_k"}), on="qd")
    out["prediction"] = out["prediction"] + out["nat_fc"]
    return out


# ================================================================ comparisons

def compare_all(preds, item, rows, ref, model, kinds, meta):
    for pname, y0, y1 in PERIODS:
        sub = preds[preds["year"].between(y0, y1)]
        for kind in kinds:
            r = standard_comparison(sub, TARGET, f"pred_{ref}", f"pred_{model}", kind,
                                    descriptive=pname in DESCRIPTIVE_PERIODS)
            rows.append({"item": item, **meta, "reference": ref, "model": model, "period": pname, "kind": kind, **r})


def main() -> None:
    df, nat, states, eval_q = build_data()
    base = df.loc[df["qd"].isin(eval_q), KEYS + ["state_name", "qd", TARGET]].copy()
    P = {}   # name -> prediction frame (KEYS + prediction)

    def put(name, p):
        P[name] = p[KEYS + ["prediction"] + [c for c in ("nat_train_n", "nat_train_k") if c in p]]

    d1 = pd.read_csv(TABLE_DIR / "a6_D1_benchmark_predictions.csv")
    bic = pd.read_csv(TABLE_DIR / "a6_D1_bic_orders.csv").set_index("qd")["ar_order"].to_dict()
    for k in ["orig", "a", "b", "c", "d", "e", "f"]:
        put(k, d1[KEYS + [f"pred_{k}"]].rename(columns={f"pred_{k}": "prediction"}))

    dx = df.copy()
    dx["label_excl"] = dx[TARGET].where(~dx["year"].between(*EXCLUDED_YEARS))
    print("[D1] applications added to each benchmark", flush=True)
    for h in LEADS:
        for s, x in [("BA", f"BA_BA_yoy_lag{h}"), ("NAT", f"NAT_yoy_lag{h}")]:
            put(f"orig+{s}{h}", loop(df, OWN + [x], TARGET, eval_q, states))
            put(f"a+{s}{h}", loop(df, [x], TARGET, eval_q, None, quarter=False, const=False))
            put(f"b+{s}{h}", loop(df, OWN + [x], TARGET, eval_q, None))
            put(f"c+{s}{h}", loop(df, OWN + [x], TARGET, eval_q, states, window=20))
            put(f"d+{s}{h}", loop(dx, OWN + [x], "label_excl", eval_q, states))
            put(f"e+{s}{h}", loop(df, None, TARGET, eval_q, states,
                                  by_origin_cols={t: [f"own_lag{3 + j}" for j in range(bic[t])] + [x] for t in eval_q}))
        put(f"f+NAT{h}", two_step(df, nat, states, eval_q, nat_extra=[f"NAT_yoy_lag{h}"]))
        put(f"f+BA{h}", two_step(df, nat, states, eval_q, nat_extra=[f"NAT_yoy_lag{h}"], dev_extra=[f"DEVBA_lag{h}"]))
        # supplementary: (f) with its national equation on the same rows as the national equation with NAT_h
        put(f"f_ss{h}", two_step(df, nat, states, eval_q, nat_rows=nat[f"NAT_yoy_lag{h}"].notna()))

    print("[D2] rich benchmark", flush=True)
    rich_n, rich_d = ["nat_ces_yoy", "nat_qcew_yoy"], ["dev_ces", "dev_qcew"]
    put("rich", two_step(df, nat, states, eval_q, nat_extra=rich_n, dev_extra=rich_d))
    for h in LEADS:
        put(f"rich+BA{h}", two_step(df, nat, states, eval_q, nat_extra=rich_n + [f"NAT_yoy_lag{h}"],
                                    dev_extra=rich_d + [f"DEVBA_lag{h}"]))
        put(f"rich+HBA{h}", two_step(df, nat, states, eval_q, nat_extra=rich_n + [f"NATHBA_yoy_lag{h}"],
                                     dev_extra=rich_d + [f"DEVHBA_lag{h}"]))

    print("[D3] true horizons", flush=True)
    for k in (1, 2, 3):
        own_k = [f"own_lag{k + 3}", f"own_lag{k + 4}", f"own_lag{k + 5}"]
        put(f"bench_k{k}", loop(df, own_k, TARGET, eval_q, states, gap=k + 3))
        put(f"bench_k{k}+BA", loop(df, own_k + [f"BA_BA_yoy_lag{k}"], TARGET, eval_q, states, gap=k + 3))
        put(f"bench_k{k}+HBA", loop(df, own_k + [f"BA_HBA_yoy_lag{k}"], TARGET, eval_q, states, gap=k + 3))

    print("[D4] joint leads 0-4", flush=True)
    put("orig+BA0-4", loop(df, OWN + [f"BA_BA_yoy_lag{h}" for h in range(5)], TARGET, eval_q, states))

    # assemble
    preds = base.copy()
    info = []
    for name, p in P.items():
        cols = {"prediction": f"pred_{name}"}
        preds = preds.merge(p[KEYS + ["prediction"]].rename(columns=cols), on=KEYS, how="left")
        if preds[f"pred_{name}"].isna().any():
            raise RuntimeError(f"{name}: missing forecasts")
        if "nat_train_n" in p:
            first = p.sort_values(["year", "quarter"]).iloc[0]
            info.append({"model": name, "nat_train_n_first_origin": int(first["nat_train_n"]),
                         "nat_params": int(first["nat_train_k"])})

    # reproduction checks against committed forecasts
    rq2 = pd.read_csv(TABLE_DIR / "rq2_predictions.csv")
    g1 = pd.read_csv(TABLE_DIR / "a5_G1_predictions.csv")
    chk = preds.merge(rq2[KEYS + ["pred_BA_h0", "pred_BA_h3", "pred_HBA_h0", "pred_HBA_h3"]], on=KEYS).merge(
        g1[KEYS + ["pred_NAT_h0", "pred_NAT_h3"]], on=KEYS)
    checks = []
    for mine, theirs, src in [("orig+BA0", "BA_h0", "rq2_predictions.csv"), ("orig+BA3", "BA_h3", "rq2_predictions.csv"),
                              ("orig+NAT0", "NAT_h0", "a5_G1_predictions.csv"),
                              ("orig+NAT3", "NAT_h3", "a5_G1_predictions.csv")]:
        checks.append({"model": mine, "committed": f"{src}:pred_{theirs}", "n": len(chk),
                       "max_abs_diff": float((chk[f"pred_{mine}"] - chk[f"pred_{theirs}"]).abs().max())})
    f_redo = two_step(df, nat, states, eval_q).merge(d1[KEYS + ["pred_f"]], on=KEYS)
    checks.append({"model": "f (re-generated)", "committed": "a6_D1_benchmark_predictions.csv:pred_f",
                   "n": len(f_redo), "max_abs_diff": float((f_redo["prediction"] - f_redo["pred_f"]).abs().max())})
    checks = pd.DataFrame(checks)
    print(checks.to_string(index=False))
    if (checks["max_abs_diff"] > 1e-9).any() or (checks["n"] != len(preds)).any():
        raise RuntimeError("reproduction check failed")
    # orig+BA_h are the committed over-time forecasts; use them as such
    committed = rq2[KEYS + [f"pred_BA_h{h}" for h in LEADS]].merge(g1[KEYS + [f"pred_NAT_h{h}" for h in LEADS]], on=KEYS)
    committed = committed.rename(columns={**{f"pred_BA_h{h}": f"pred_orig+BA{h}" for h in LEADS},
                                          **{f"pred_NAT_h{h}": f"pred_orig+NAT{h}" for h in LEADS}})
    preds = preds.drop(columns=[c for c in committed.columns if c not in KEYS]).merge(committed, on=KEYS, how="left")
    checks.to_csv(TABLE_DIR / "a6_D_reproduction_checks.csv", index=False)
    pd.DataFrame(info).to_csv(TABLE_DIR / "a6_D_national_equation_sizes.csv", index=False)
    preds.drop(columns="qd").to_csv(TABLE_DIR / "a6_D_predictions.csv", index=False)

    # ---------------------------------------------------------- comparisons
    print("[inference]", flush=True)
    d1r, d2r, d3r, d4r, f3r = [], [], [], [], []
    for k in ["orig", "a", "b", "c", "d", "e", "f"]:
        for h in LEADS:
            for s in ["BA", "NAT"]:
                compare_all(preds, "D1", d1r, k, f"{k}+{s}{h}", KINDS_NESTED,
                            {"benchmark": k, "series": s, "lead": h})
    for h in LEADS:   # supplementary same-sample references for (f)
        for s in ["BA", "NAT"]:
            compare_all(preds, "D1-supp", d1r, f"f_ss{h}", f"f+{s}{h}", KINDS_NESTED,
                        {"benchmark": "f same-sample", "series": s, "lead": h})
    pd.DataFrame(d1r).to_csv(TABLE_DIR / "a6_D1_comparisons.csv", index=False)
    print("  D1 done", flush=True)

    compare_all(preds, "D2-supp", d2r, "f", "rich", KINDS_NESTED, {"benchmark": "f", "series": "CES+QCEW", "lead": np.nan})
    for h in LEADS:
        for s in ["BA", "HBA"]:
            compare_all(preds, "D2", d2r, "rich", f"rich+{s}{h}", KINDS_NESTED, {"benchmark": "rich", "series": s, "lead": h})
    pd.DataFrame(d2r).to_csv(TABLE_DIR / "a6_D2_comparisons.csv", index=False)

    for k in (1, 2, 3):
        for s in ["BA", "HBA"]:
            compare_all(preds, "D3", d3r, f"bench_k{k}", f"bench_k{k}+{s}", KINDS_NESTED,
                        {"benchmark": f"benchmark, horizon {k}", "series": s, "horizon": k})
    pd.DataFrame(d3r).to_csv(TABLE_DIR / "a6_D3_comparisons.csv", index=False)

    compare_all(preds, "D4", d4r, "orig", "orig+BA0-4", KINDS_NESTED, {"benchmark": "orig", "series": "BA", "lead": "0-4"})
    pd.DataFrame(d4r).to_csv(TABLE_DIR / "a6_D4_comparisons.csv", index=False)

    for h in LEADS:
        compare_all(preds, "F3", f3r, f"orig+BA{h}", f"f+NAT{h}", KINDS_NONNESTED,
                    {"comparison": "vs pooled state-applications model", "lead": h})
        compare_all(preds, "F3", f3r, "f", f"f+NAT{h}", KINDS_NESTED, {"comparison": "vs D1 (f)", "lead": h})
        compare_all(preds, "F3-supp", f3r, f"f_ss{h}", f"f+NAT{h}", KINDS_NESTED,
                    {"comparison": "vs (f) on the same national rows (supplementary)", "lead": h})
    pd.DataFrame(f3r).to_csv(TABLE_DIR / "a6_F3_comparisons.csv", index=False)

    # ---------------------------------------------------------- decision-rule inputs
    r = []
    D1 = pd.DataFrame(d1r)
    D2 = pd.DataFrame(d2r)
    D3 = pd.DataFrame(d3r)
    for h in LEADS:
        for ref, tab, q in [("orig", D1, (D1["benchmark"] == "orig") & (D1["series"] == "BA")),
                            ("f (strongest simple)", D1, (D1["benchmark"] == "f") & (D1["series"] == "BA")),
                            ("rich", D2, (D2["benchmark"] == "rich") & (D2["series"] == "BA"))]:
            for kind in KINDS_NESTED:
                x = tab[q & (tab["lead"] == h) & (tab["period"] == "2023-25") & (tab["kind"] == kind)].iloc[0]
                # The rich benchmark (D2) is not part of R1 (orig and D1 (f) only); its rows are context.
                r.append({"rule": "R1" if ref != "rich" else "context (D2 rich; not an R1 input)", "reference": ref, "series": "BA", "lead_or_horizon": h, "period": "2023-25",
                          "kind": kind, "gain_pct": x["gain_pct"], "wcb_p": x["wcb_p"], "fixedb_p": x["fixedb_p"],
                          "significant_gain": x["significant_gain"], "mde80_pct": x.get("mde80_pct", np.nan)})
    for k in (1, 2, 3):
        for s in ["BA", "HBA"]:
            for per in ["2010-19", "2023-25"]:
                for kind in KINDS_NESTED:
                    x = D3[(D3["horizon"] == k) & (D3["series"] == s) & (D3["period"] == per) & (D3["kind"] == kind)].iloc[0]
                    # R3 reads the Clark-West row (nested comparison, Common definitions); mse/mae are context.
                    r.append({"rule": "R3" if kind == "cw" else "context (R3 uses cw)", "reference": f"benchmark horizon {k}", "series": s, "lead_or_horizon": k,
                              "period": per, "kind": kind, "gain_pct": x["gain_pct"], "wcb_p": x["wcb_p"],
                              "fixedb_p": x["fixedb_p"], "significant_gain": x["significant_gain"],
                              "mde80_pct": x.get("mde80_pct", np.nan)})
    r = pd.DataFrame(r)
    r.to_csv(TABLE_DIR / "a6_D_decision_rule_inputs.csv", index=False)
    print(r.round(4).to_string(index=False))
    print("Done.", flush=True)


if __name__ == "__main__":
    main()
