"""
Shared inference for pre-analysis plan Addendum 6
(pre_analysis_plan_addendum_6.md, "Common definitions"). Every Addendum 6
script uses these functions, so all items apply the same tests.

Standard inference set for a comparison of two forecasts:

  (i)  as in the paper: two-way clustering by state and quarter (Cameron,
       Gelbach and Miller), and the wild cluster bootstrap by quarter
       (Webb weights, null imposed, 9,999 draws). Clark-West for nested
       comparisons (one-sided), squared or absolute error otherwise
       (two-sided). Addendum 6 item G: a non-positive two-way variance
       falls back to the larger one-way variance (flagged), and confidence
       intervals and detectable effects are then left missing.
  (ii) the pooled panel test of Qu, Timmermann and Zhu (2024, Section 2.1):
       the loss differential averaged across states in each quarter (R_t),
       and a t-statistic for its mean, with
         - primary: Bartlett-kernel variance, bandwidth M = floor(T^(1/2)),
           weights 1 - j/M (lags 1..M-1), b = M/T; 5% decisions from the
           Kiefer-Vogelsang (2005) polynomial (Coroneo and Iacone 2020);
           p-values by simulating the fixed-b limit (100,000 draws of a
           2,000-step discretized Brownian motion, fixed seed);
         - alongside: equal-weighted cosine (EWC) variance, nu =
           floor(0.4 T^(2/3)), t_nu reference (Lazarus, Lewis, Stock and
           Watson 2018); and the QTZ original (Newey-West, lag
           floor(T^(1/3)), normal reference).
       Periods with fewer than 8 quarters get no p-values.

Conservative reading: significant only if p < 0.05 under both the wild
bootstrap of (i) and the fixed-b test of (ii).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm
from scipy.stats import t as tdist

from run_phase5_evaluation import cluster_robust_loss_test, wild_cluster_bootstrap

KV_ONE_SIDED_5 = (1.6449, 2.1859, 0.3142, -0.3427)
KV_TWO_SIDED_5 = (1.9600, 2.9694, 0.4160, -0.5324)
FIXEDB_DRAWS = 100_000
FIXEDB_STEPS = 2_000
FIXEDB_SEED = 20261231
MIN_QUARTERS_FOR_P = 8
WCB_DRAWS = 9_999

_FIXEDB_CACHE: dict[int, np.ndarray] = {}


def _ifloor(x: float) -> int:
    """Floor that is robust to floating-point error (64 ** (1/3) = 3.9999999999999996)."""
    return int(np.floor(x + 1e-9))


# ------------------------------------------------------------ fixed-b

def bartlett_lrv(x: np.ndarray, M: int) -> float:
    """Bartlett-kernel long-run variance, weights 1 - j/M for j < M."""
    x = np.asarray(x, float)
    T = len(x)
    u = x - x.mean()
    lrv = np.dot(u, u) / T
    for j in range(1, M):
        lrv += 2 * (1 - j / M) * np.dot(u[j:], u[:-j]) / T
    return float(lrv)


def kv_critical_value(b: float, two_sided: bool) -> float:
    a = KV_TWO_SIDED_5 if two_sided else KV_ONE_SIDED_5
    return a[0] + a[1] * b + a[2] * b**2 + a[3] * b**3


def _fixedb_draws(M_N: int) -> np.ndarray:
    """Draws of the Bartlett t-statistic for a mean, iid N(0,1) data of
    length FIXEDB_STEPS and bandwidth M_N: the discretized fixed-b limit."""
    if M_N in _FIXEDB_CACHE:
        return _FIXEDB_CACHE[M_N]
    N = FIXEDB_STEPS
    rng = np.random.default_rng(FIXEDB_SEED)
    w = np.zeros(N)
    w[0] = 1.0
    j = np.arange(1, M_N)
    w[j] = 2 * (1 - j / M_N)
    out = np.empty(FIXEDB_DRAWS)
    batch = 2_000
    nfft = 2 * N
    for s in range(0, FIXEDB_DRAWS, batch):
        e = rng.standard_normal((batch, N))
        m = e.mean(axis=1)
        u = e - m[:, None]
        f = np.fft.rfft(u, n=nfft, axis=1)
        acov = np.fft.irfft(f * np.conj(f), n=nfft, axis=1)[:, :N] / N
        lrv = acov @ w
        out[s:s + batch] = np.sqrt(N) * m / np.sqrt(lrv)
    _FIXEDB_CACHE[M_N] = out
    return out


def fixedb_pvalue(t: float, b: float, alternative: str) -> float:
    draws = _fixedb_draws(int(round(b * FIXEDB_STEPS)))
    if alternative == "greater":
        return float(np.mean(draws >= t))
    return float(np.mean(np.abs(draws) >= abs(t)))


def fixedb_simulated_cv(b: float, two_sided: bool) -> float:
    draws = _fixedb_draws(int(round(b * FIXEDB_STEPS)))
    return float(np.quantile(np.abs(draws), 0.95) if two_sided else np.quantile(draws, 0.95))


# ------------------------------------------------------------ pooled test

def pooled_series(df: pd.DataFrame, d: pd.Series) -> pd.Series:
    """Cross-state mean of a loss differential in each quarter (R_t), in time order."""
    g = df[["year", "quarter"]].assign(d=np.asarray(d, float)).groupby(["year", "quarter"])["d"].mean()
    return g.sort_index()


def ewc_lrv(x: np.ndarray, nu: int) -> float:
    x = np.asarray(x, float)
    T = len(x)
    t = np.arange(1, T + 1)
    lam = [np.sqrt(2 / T) * np.sum(x * np.cos(np.pi * j * (t - 0.5) / T)) for j in range(1, nu + 1)]
    return float(np.mean(np.square(lam)))


def nw_lrv(x: np.ndarray, L: int) -> float:
    """Newey-West: weights 1 - j/(L+1), j = 1..L."""
    x = np.asarray(x, float)
    T = len(x)
    u = x - x.mean()
    lrv = np.dot(u, u) / T
    for j in range(1, L + 1):
        lrv += 2 * (1 - j / (L + 1)) * np.dot(u[j:], u[:-j]) / T
    return float(lrv)


def pooled_panel_test(R: pd.Series | np.ndarray, alternative: str) -> dict:
    """Inference set (ii) on the quarterly series R_t. alternative is
    'greater' (H1: mean > 0, Clark-West) or 'two-sided'."""
    x = np.asarray(R, float)
    T = len(x)
    m = float(x.mean())
    M = int(np.floor(np.sqrt(T)))
    b = M / T
    nu = _ifloor(0.4 * T ** (2 / 3))
    L = _ifloor(T ** (1 / 3))
    two = alternative != "greater"
    out = {"T": T, "pooled_mean": m, "fixedb_M": M, "fixedb_b": b, "ewc_nu": nu, "qtz_nw_lag": L}

    def stat(lrv):
        return m / np.sqrt(lrv / T) if lrv > 0 else np.nan

    t_fb, t_ewc, t_qtz = stat(bartlett_lrv(x, M)), stat(ewc_lrv(x, nu)) if nu >= 1 else np.nan, stat(nw_lrv(x, L))
    cv = kv_critical_value(b, two)
    out.update({"fixedb_t": t_fb, "fixedb_cv5": cv, "ewc_t": t_ewc, "qtz_t": t_qtz})
    if T < MIN_QUARTERS_FOR_P:
        out.update({"fixedb_p": np.nan, "fixedb_reject5": np.nan, "ewc_p": np.nan, "qtz_p": np.nan})
        return out
    out["fixedb_p"] = fixedb_pvalue(t_fb, b, alternative)
    out["fixedb_reject5"] = bool((t_fb > cv) if not two else (abs(t_fb) > cv))
    if two:
        out["ewc_p"] = float(2 * tdist.sf(abs(t_ewc), nu)) if nu >= 1 else np.nan
        out["qtz_p"] = float(2 * norm.sf(abs(t_qtz)))
    else:
        out["ewc_p"] = float(tdist.sf(t_ewc, nu)) if nu >= 1 else np.nan
        out["qtz_p"] = float(norm.sf(t_qtz))
    return out


# ------------------------------------------------------------ clustered (set i)

def two_way_cluster_fixed(d: pd.Series, c1: pd.Series, c2: pd.Series) -> dict:
    """CGM two-way variance of a mean; if not positive, the larger one-way
    variance is used and the row is flagged (Addendum 6, item G)."""
    X = np.ones((len(d), 1))
    y = np.asarray(d, float)
    v1 = float(sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": np.asarray(c1)}).cov_params()[0, 0])
    v2 = float(sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": np.asarray(c2)}).cov_params()[0, 0])
    v0 = float(sm.OLS(y, X).fit(cov_type="HC1").cov_params()[0, 0])
    v = v1 + v2 - v0
    fallback = v <= 0
    if fallback:
        v = max(v1, v2)
    se = float(np.sqrt(v))
    return {"se": se, "t": float(y.mean()) / se, "fallback": bool(fallback),
            "below_one_way": bool(se < min(np.sqrt(v1), np.sqrt(v2)))}


def loss_diff(df: pd.DataFrame, target: str, ref: str, model: str, kind: str) -> pd.Series:
    """Reference loss minus model loss (positive = model better).
    kind: 'mse', 'mae', or 'cw' (Clark-West; ref nested in model)."""
    e1, e2 = df[target] - df[ref], df[target] - df[model]
    if kind == "mse":
        return e1**2 - e2**2
    if kind == "mae":
        return e1.abs() - e2.abs()
    if kind == "cw":
        return e1**2 - (e2**2 - (df[ref] - df[model]) ** 2)
    raise ValueError(kind)


def standard_comparison(df: pd.DataFrame, target: str, ref: str, model: str, kind: str,
                        descriptive: bool = False, wcb_draws: int = WCB_DRAWS) -> dict:
    """Both inference sets for one comparison. 'cw' is one-sided (H1: model
    better), 'mse' and 'mae' two-sided. Gains are % of the reference's MSE
    (for 'mse' and 'cw') or MAE ('mae')."""
    sub = df.dropna(subset=[target, ref, model])
    d = loss_diff(sub, target, ref, model, kind)
    alt = "greater" if kind == "cw" else "two-sided"
    e_ref = sub[target] - sub[ref]
    ref_loss = float(e_ref.abs().mean()) if kind == "mae" else float((e_ref**2).mean())
    pct = 100 / ref_loss
    qtr = sub["year"].astype(str) + "Q" + sub["quarter"].astype(str)
    R = pooled_series(sub, d)
    out = {"n": len(d), "n_quarters": int(qtr.nunique()), "reference_loss": ref_loss,
           "gain_pct": float(d.mean()) * pct}
    if descriptive or out["n_quarters"] < MIN_QUARTERS_FOR_P:
        out["pooled_mean_pct"] = float(R.mean()) * pct
        return out

    def p_of(t):
        return float(norm.sf(t)) if alt == "greater" else float(2 * norm.sf(abs(t)))

    tw = two_way_cluster_fixed(d, sub["geo"], qtr)
    wcb = wild_cluster_bootstrap(d.to_numpy(), qtr.to_numpy(), alt, B=wcb_draws)
    G = out["n_quarters"]
    t_q = cluster_robust_loss_test(d, qtr)["t_stat"]
    out.update({
        "two_way_p": p_of(tw["t"]),
        "two_way_fallback": tw["fallback"],
        "two_way_below_one_way": tw["below_one_way"],
        "quarter_cluster_tG1_p": float(tdist.sf(t_q, G - 1)) if alt == "greater" else float(2 * tdist.sf(abs(t_q), G - 1)),
        "wcb_p": wcb["p"],
    })
    if kind != "cw":
        ok = not tw["fallback"]
        out.update({
            "ci95_low_pct": (d.mean() - 1.96 * tw["se"]) * pct if ok else np.nan,
            "ci95_high_pct": (d.mean() + 1.96 * tw["se"]) * pct if ok else np.nan,
            "mde80_pct": 2.80 * tw["se"] * pct if ok else np.nan,
            "wcb_ci95_low_pct": wcb["ci_low"] * pct,
            "wcb_ci95_high_pct": wcb["ci_high"] * pct,
        })
    pt = pooled_panel_test(R, alt)
    out.update({k: v for k, v in pt.items() if k != "pooled_mean"})
    out["pooled_mean_pct"] = pt["pooled_mean"] * pct
    # The polynomial gives the 5% decision (Addendum 6); the simulated
    # p-value must agree. The simulated limit lies ~0.01-0.03 below the
    # polynomial, so requiring both is the stricter reading.
    out["significant_conservative"] = bool(out["wcb_p"] < 0.05 and pt["fixedb_p"] < 0.05 and pt["fixedb_reject5"])
    # The flag is direction-free for two-sided tests; a significant GAIN also needs a positive gain.
    out["significant_gain"] = bool(out["significant_conservative"] and out["gain_pct"] > 0)
    out["significant_loss"] = bool(out["significant_conservative"] and out["gain_pct"] < 0)
    return out


def holm(pvalues: dict[str, float]) -> dict[str, float]:
    """Holm adjustment; missing p-values are dropped from the family (item G)."""
    items = sorted(((k, p) for k, p in pvalues.items() if pd.notna(p)), key=lambda kv: kv[1])
    m = len(items)
    adjusted, running = {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min((m - i) * p, 1.0))
        adjusted[k] = running
    return {k: adjusted.get(k, np.nan) for k in pvalues}


def period_of(year: pd.Series) -> pd.Series:
    """Addendum 6 evaluation periods (2022-25 is an overlapping grouping, handled separately)."""
    return pd.cut(year, [2007, 2009, 2019, 2021, 2022, 2025],
                  labels=["2008-09", "2010-19", "2020-21", "2022", "2023-25"]).astype(str)


PERIODS = [("2010-19", 2010, 2019), ("2020-21", 2020, 2021), ("2022", 2022, 2022),
           ("2023-25", 2023, 2025), ("2022-25", 2022, 2025)]
DESCRIPTIVE_PERIODS = {"2022", "2008-09"}


if __name__ == "__main__":
    # Check required by Addendum 6: simulated fixed-b 5% critical values
    # against the Kiefer-Vogelsang polynomial. Writes a6_B_fixedb_check.csv.
    from run_phase5_evaluation import TABLE_DIR
    rows = []
    for T in [8, 12, 16, 40, 64]:
        M = int(np.floor(np.sqrt(T)))
        b = M / T
        for two in (True, False):
            sim, poly = fixedb_simulated_cv(b, two), kv_critical_value(b, two)
            rows.append({"T": T, "M": M, "b": b, "test": "two-sided" if two else "one-sided",
                         "simulated_cv5": sim, "polynomial_cv5": poly, "difference": sim - poly,
                         "ewc_nu": _ifloor(0.4 * T ** (2 / 3)), "qtz_nw_lag": _ifloor(T ** (1 / 3))})
            print(f"T={T:3d} M={M} b={b:.4f} {rows[-1]['test']}: simulated {sim:.3f} polynomial {poly:.3f} diff {sim - poly:+.3f}")
    pd.DataFrame(rows).to_csv(TABLE_DIR / "a6_B_fixedb_check.csv", index=False)
