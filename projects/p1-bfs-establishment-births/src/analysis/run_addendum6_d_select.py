"""
Addendum 6, stream D, phase 1 (pre_analysis_plan_addendum_6.md, item D):

  D1  benchmark suite (a)-(f) for target quarters 2010Q1-2025Q4 and the
      choice of the strongest simple benchmark by MSE over 2010-19 ONLY.
      No metric for any later target quarter is computed here: the plan
      fixes the choice before those results are examined.
  D2  data for the timely indicators (CES state total private NSA payroll
      employment, QCEW state private establishment counts, QCEW release
      dates) and the state-quarter indicator file. No relationship with
      births is examined here.

Benchmarks (each with the common procedure unless noted):
  orig  the paper's benchmark: own lags 3-5, state + quarter indicators
  a     no-change: forecast 0 (as run_addendum5.py item A)
  b     orig without state indicators
  c     orig on a rolling window: the 20 most recent target quarters <= t-3
  d     orig with training labels of target years 2020-2022 dropped
        (as make_live_forecasts.py, Addendum 3: label set to missing,
        lagged features kept)
  e     own lags 3..(3+p-1), p in 1..4 chosen at each origin by BIC
  f     two-step: national BED births YoY AR (own lags 3-5, quarter
        indicators) + orig estimated on state deviations from national
        YoY; forecast = national forecast + deviation forecast

Outputs (outputs/tables/):
  a6_D1_benchmark_predictions.csv   forecasts, all target quarters 2010-25
  a6_D1_bic_orders.csv              (e) chosen order and BICs per origin
  a6_D1_benchmark_selection.csv     MSE 2010-19 and the selected benchmark
  a6_D2_indicators.csv              CES and QCEW YoY log changes by state-quarter
  a6_D2_qcew_release_dates.csv      QCEW release dates and their sources
  a6_D2_indicator_coverage.csv      coverage of the two indicators

Usage:
    python run_addendum6_d_select.py            (D1 and D2 data)
    python run_addendum6_d_select.py --d1-only
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from a6_d_models import (
    EVAL_FIRST_YEAR,
    EVAL_LAST_YEAR,
    EXCLUDED_YEARS,
    bic_order_loop,
    forecast_loop,
    load_panel,
    national_births,
)
from run_phase5_evaluation import (
    BENCHMARK_COLS,
    KEYS,
    PROCESSED_DIR,
    TABLE_DIR,
    TARGET,
    expanding_window_predict,
    fit_predict_ols,
    qdate,
)

SELECTION_YEARS = (2010, 2019)  # the ONLY years any accuracy metric is computed for here
BENCHMARKS = {
    "orig": "original benchmark (own lags 3-5, state + quarter indicators)",
    "a": "no-change (zero YoY change)",
    "b": "benchmark without state indicators",
    "c": "benchmark, rolling window of the 20 most recent target quarters <= t-3",
    "d": "benchmark, training labels with target quarter in 2020-2022 excluded",
    "e": "AR order p in 1-4 by BIC at each origin (own lags 3..3+p-1)",
    "f": "two-step: national AR (lags 3-5, quarter ind.) + benchmark on state deviations",
}
OWN = ["own_lag3", "own_lag4", "own_lag5"]


def d1() -> pd.DataFrame:
    df = load_panel()
    states = sorted(df["geo"].unique())
    eval_q = sorted(df.loc[df["year"].between(EVAL_FIRST_YEAR, EVAL_LAST_YEAR), "qd"].unique())
    assert len(eval_q) == 64, len(eval_q)
    preds = df.loc[df["qd"].isin(eval_q), KEYS + ["state_name", "qd", TARGET]].copy()

    def add(name: str, p: pd.DataFrame, extra: list[str] | None = None) -> None:
        nonlocal preds
        cols = KEYS + ["prediction"] + (extra or [])
        p = p[cols].rename(columns={"prediction": f"pred_{name}"})
        preds = preds.merge(p, on=KEYS, how="left")
        if preds[f"pred_{name}"].isna().any():
            raise RuntimeError(f"{name}: missing forecasts")

    # original benchmark: committed over-time forecasts, re-generated twice as checks
    committed = pd.read_csv(TABLE_DIR / "rq2_predictions.csv")[KEYS + ["pred_benchmark"]]
    redo = expanding_window_predict(df, BENCHMARK_COLS, TARGET, states, fit_predict_ols, eval_quarters=eval_q)
    mine = forecast_loop(df, OWN, TARGET, states, eval_q)
    chk = committed.merge(redo[KEYS + ["prediction"]], on=KEYS).merge(
        mine[KEYS + ["prediction"]].rename(columns={"prediction": "mine"}), on=KEYS)
    d_redo = float((chk["pred_benchmark"] - chk["prediction"]).abs().max())
    d_mine = float((chk["pred_benchmark"] - chk["mine"]).abs().max())
    print(f"  original benchmark: {len(chk)} rows; max |committed - expanding_window_predict| = {d_redo:.2e}; "
          f"max |committed - a6_d_models.forecast_loop| = {d_mine:.2e}")
    if len(chk) != len(preds) or d_redo > 1e-9 or d_mine > 1e-9:
        raise RuntimeError("original benchmark not reproduced")
    preds = preds.merge(committed.rename(columns={"pred_benchmark": "pred_orig"}), on=KEYS, how="left")

    # (a) no-change
    preds["pred_a"] = 0.0
    # (b) no state indicators (quarter indicators and constant kept)
    add("b", forecast_loop(df, OWN, TARGET, None, eval_q))
    # (c) rolling 20-quarter window
    add("c", forecast_loop(df, OWN, TARGET, states, eval_q, window=20))
    # (d) training labels of target years 2020-2022 dropped (features kept)
    dx = df.copy()
    dx["label_excl"] = dx[TARGET].where(~dx["year"].between(*EXCLUDED_YEARS))
    add("d", forecast_loop(dx, OWN, "label_excl", states, eval_q))
    # (e) BIC order
    pe, orders = bic_order_loop(df, states, eval_q)
    add("e", pe, ["ar_order"])
    preds = preds.rename(columns={"ar_order": "e_ar_order"})
    orders.to_csv(TABLE_DIR / "a6_D1_bic_orders.csv", index=False)
    # (f) two-step
    nat = national_births()
    natcols = ["nat_lag3", "nat_lag4", "nat_lag5"]
    nat_fc = forecast_loop(nat.assign(geo="US"), natcols, "nat_yoy", None, eval_q)
    if len(nat_fc) != len(eval_q):
        raise RuntimeError("national AR: an origin was skipped")
    dev = df.merge(nat[["qd", "nat_yoy"]], on="qd", how="left")
    dev["dev_yoy"] = dev[TARGET] - dev["nat_yoy"]
    g = dev.sort_values(["geo", "qd"]).groupby("geo")["dev_yoy"]
    dev = dev.sort_values(["geo", "qd"])
    for lag in (3, 4, 5):
        dev[f"dev_lag{lag}"] = g.shift(lag)
    dev_fc = forecast_loop(dev, ["dev_lag3", "dev_lag4", "dev_lag5"], "dev_yoy", states, eval_q)
    f = dev_fc.merge(nat_fc[["qd", "prediction", "train_n"]].rename(
        columns={"prediction": "f_nat_forecast", "train_n": "f_nat_train_n"}), on="qd", how="left")
    f["f_dev_forecast"] = f["prediction"]
    f["prediction"] = f["f_nat_forecast"] + f["f_dev_forecast"]
    add("f", f, ["f_nat_forecast", "f_dev_forecast", "f_nat_train_n"])
    preds = preds.merge(nat[["qd", "nat_yoy"]], on="qd", how="left")

    first_nat = int(nat.dropna(subset=natcols + ["nat_yoy"])["qd"].min())
    print(f"  (f) national series: BED U.S. total (thousands); first national training row "
          f"{(first_nat - 1) // 4}Q{(first_nat - 1) % 4 + 1}; national train n at first origin "
          f"{int(nat_fc['train_n'].iloc[0])}")
    # data check (not a forecast metric): U.S. total vs. sum of the 51 states
    bed = pd.read_csv(PROCESSED_DIR / "bed_state_establishment_births_deaths.csv", dtype={"state_code": str})
    b = bed[(bed["dataclass"] == "Establishment Births") & (bed["seasonal_adj"] == "Not seasonally adjusted")
            & (bed["ratelevel"] == "Level") & ~bed["state_code"].isin(["00", "72", "78"])].dropna(subset=["value"])
    st = b.groupby(qdate(b["year"], b["quarter"]))["value"].agg(["sum", "count"])
    st = st[st["count"] == 51]["sum"]
    sy = np.log(st) - np.log(st.shift(4))
    cmp_ = pd.DataFrame({"nat": nat.set_index("qd")["nat_yoy"], "sum51": sy}).dropna()
    cmp_ = cmp_[cmp_.index >= qdate(2005, 3)]
    diff = (cmp_["nat"] - cmp_["sum51"]).abs()
    print(f"  data check: |YoY(U.S. total) - YoY(sum of 51 states)|, 2005Q3-2025Q4: "
          f"mean {diff.mean():.4f}, max {diff.max():.4f} (natural-log units)")

    preds = preds.sort_values(["qd", "geo"]).reset_index(drop=True)
    preds.drop(columns="qd").to_csv(TABLE_DIR / "a6_D1_benchmark_predictions.csv", index=False)
    return preds


def selection(preds: pd.DataFrame) -> pd.DataFrame:
    sub = preds[preds["year"].between(*SELECTION_YEARS)]   # 2010-19 only
    assert sub["year"].max() <= 2019 and sub["year"].min() >= 2010
    rows = []
    for k, desc in BENCHMARKS.items():
        e = sub[TARGET] - sub[f"pred_{k}"]
        rows.append({"benchmark": k, "description": desc, "n": int(e.notna().sum()),
                     "n_quarters": int(sub["qd"].nunique()), "mse_2010_19": float((e ** 2).mean())})
    out = pd.DataFrame(rows)
    cand = out[out["benchmark"] != "orig"]
    best = cand.loc[cand["mse_2010_19"].idxmin(), "benchmark"]
    out["candidate"] = out["benchmark"] != "orig"
    out["selected"] = out["benchmark"] == best
    out["mse_pct_of_orig"] = 100 * out["mse_2010_19"] / float(out.loc[out["benchmark"] == "orig", "mse_2010_19"].iloc[0])
    out.to_csv(TABLE_DIR / "a6_D1_benchmark_selection.csv", index=False)
    print("\n[D1] MSE over target quarters 2010Q1-2019Q4 (selection sample):")
    print(out[["benchmark", "n", "mse_2010_19", "mse_pct_of_orig", "selected"]].to_string(index=False))
    print(f"  strongest simple benchmark: ({best}) {BENCHMARKS[best]}")
    return out


# ====================================================================== D2 data

RETRIEVAL = "2026-12-31"     # dated raw-data folders (downloads are cached there)
RAW = PROCESSED_DIR.parent / "raw"
CES_DIR = RAW / "ces" / RETRIEVAL
QCEW_DIR = RAW / "qcew" / RETRIEVAL
CES_URL = "https://download.bls.gov/pub/time.series/sm/sm.data.56.TotalPrivate.Current"
CES_API_URL = "https://api.bls.gov/publicAPI/v1/timeseries/data/"
CES_API_YEARS = (2005, 2008)
QCEW_ZIP_URL ="https://data.bls.gov/cew/data/files/{y}/csv/{y}_qtrly_by_industry.zip"
QCEW_YEARS = range(2004, 2026)
ARCHIVE_URL = "https://www.bls.gov/bls/news-release/cewqtr.htm"
CALENDAR_URL = "https://www.bls.gov/cew/release-calendar.htm"
# Forecast date for target quarter t: 14 days after quarter t ends
# (April 14, July 14, October 14, January 14 of the next year).
FORECAST_DAY = {1: (4, 14), 2: (7, 14), 3: (10, 14), 4: (1, 14)}
CALENDAR_FIRST = (2017, 4)   # spec: release calendar from 2017Q4, news-release dates before
QUARTER_WORDS = {"First": 1, "Second": 2, "Third": 3, "Fourth": 4}
MONTHS = {m: i + 1 for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"])}


def _sha256(path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sums(folder) -> dict:
    f = folder / "SHA256SUMS.txt"
    if not f.exists():
        return {}
    return {line.split("  ", 1)[1].strip(): line.split("  ", 1)[0]
            for line in f.read_text(encoding="utf-8").splitlines() if line.strip()}


def _record(folder, name: str) -> None:
    sums = _sums(folder)
    sums[name] = _sha256(folder / name)
    (folder / "SHA256SUMS.txt").write_text(
        "".join(f"{v}  {k}\n" for k, v in sorted(sums.items())), encoding="utf-8")


def _cached(folder, name: str) -> bool:
    sums = _sums(folder)
    path = folder / name
    if path.exists() and name in sums:
        if _sha256(path) != sums[name]:
            raise RuntimeError(f"{path} does not match SHA256SUMS.txt")
        return True
    return False


class _Http:
    """Polite BLS client: User-Agent with contact (user_agent.py), >= 1.2 s
    between requests, retries with backoff."""

    def __init__(self):
        import requests
        sys.path.insert(0, str(PROCESSED_DIR.parents[1] / "src" / "acquisition"))
        from user_agent import user_agent
        self.s = requests.Session()
        self.s.headers["User-Agent"] = user_agent()
        self.last = 0.0

    def get(self, url, headers=None, expect=(200,)):
        import time
        err = ""
        for attempt in range(5):
            wait = 1.2 - (time.time() - self.last)
            if wait > 0:
                time.sleep(wait)
            self.last = time.time()
            try:
                r = self.s.get(url, headers=headers or {}, timeout=180)
                if r.status_code in expect:
                    return r
                err = f"HTTP {r.status_code}"
            except Exception as e:  # network error
                err = repr(e)
            time.sleep(5 * 2 ** attempt)
        raise RuntimeError(f"download failed: {url} ({err})")

    def post(self, url, payload):
        import time
        wait = 1.2 - (time.time() - self.last)
        if wait > 0:
            time.sleep(wait)
        self.last = time.time()
        r = self.s.post(url, json=payload, timeout=180)
        if r.status_code != 200:
            raise RuntimeError(f"POST {url}: HTTP {r.status_code}")
        return r


class _RangeFile:
    """Seekable read-only view of a remote file through HTTP range requests,
    so one member of a large zip archive can be extracted without
    downloading the whole archive."""

    def __init__(self, http, url):
        self.http, self.url, self.pos = http, url, 0
        r = http.get(url, headers={"Range": "bytes=0-0"}, expect=(206,))
        self.size = int(r.headers["Content-Range"].split("/")[1])
        self.closed = False

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    READ_AHEAD = 8 << 20   # fetch at least 8 MB per request (one member is ~5 MB compressed)

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b""
        buf_start, buf = getattr(self, "_buf", (0, b""))
        if not (buf_start <= self.pos and self.pos + n <= buf_start + len(buf)):
            end = min(self.pos + max(n, self.READ_AHEAD), self.size) - 1
            buf = self.http.get(self.url, headers={"Range": f"bytes={self.pos}-{end}"}, expect=(206,)).content
            buf_start = self.pos
            self._buf = (buf_start, buf)
        b = buf[self.pos - buf_start:self.pos - buf_start + n]
        self.pos += len(b)
        return b


def download_all() -> None:
    import gzip
    import re
    import zipfile
    http = None
    for folder in (CES_DIR, QCEW_DIR):
        folder.mkdir(parents=True, exist_ok=True)
    # CES: BLS flat file of all total-private SM series
    name = CES_URL.rsplit("/", 1)[1]
    if not _cached(CES_DIR, name):
        http = http or _Http()
        (CES_DIR / name).write_bytes(http.get(CES_URL).content)
        _record(CES_DIR, name)
        print(f"  downloaded {name}")
    # CES before 2007: the "Current" flat file starts in January 2007, so
    # 2005-2008 come from the BLS public API v1 (keyless; 2007-2008 overlap
    # with the flat file is used as a consistency check).
    ids = [f"SMU{s}000000500000001" for s in sorted(state_codes()["state_code"])]
    for k in range(0, len(ids), 25):
        name = f"ces_api_v1_{CES_API_YEARS[0]}-{CES_API_YEARS[1]}_part{k // 25 + 1}.json"
        if not _cached(CES_DIR, name):
            http = http or _Http()
            r = http.post(CES_API_URL, {"seriesid": ids[k:k + 25], "startyear": str(CES_API_YEARS[0]),
                                        "endyear": str(CES_API_YEARS[1])})
            if r.json().get("status") != "REQUEST_SUCCEEDED":
                raise RuntimeError(f"BLS API: {r.json().get('status')} {r.json().get('message')}")
            (CES_DIR / name).write_bytes(r.content)
            _record(CES_DIR, name)
            print(f"  downloaded {name}")
    # QCEW release dates: news-release archive and release calendar pages
    for url, name in [(ARCHIVE_URL, "bls_news_release_archive_cewqtr.htm"),
                      (CALENDAR_URL, "bls_qcew_release_calendar.htm")]:
        if not _cached(QCEW_DIR, name):
            http = http or _Http()
            (QCEW_DIR / name).write_bytes(http.get(url).content)
            _record(QCEW_DIR, name)
            print(f"  downloaded {name}")
    # QCEW: the "10 Total, all industries" member of each annual by-industry zip
    prov = []
    for y in QCEW_YEARS:
        name = f"qcew_{y}_qtrly_by_industry_10_total_all_industries.csv.gz"
        url = QCEW_ZIP_URL.format(y=y)
        if not _cached(QCEW_DIR, name):
            http = http or _Http()
            rf = _RangeFile(http, url)
            z = zipfile.ZipFile(rf)
            members = [i for i in z.infolist()
                       if re.search(r" 10 (10 )?Total, all industries\.csv$", i.filename)]
            if len(members) != 1:
                raise RuntimeError(f"{url}: expected one industry-10 member, found {len(members)}")
            m = members[0]
            data = z.read(m)          # zipfile checks the CRC-32
            with open(QCEW_DIR / name, "wb") as f:
                with gzip.GzipFile(filename="", mode="wb", fileobj=f, mtime=0) as g:
                    g.write(data)
            _record(QCEW_DIR, name)
            prov.append({"file": name, "source_zip": url, "member": m.filename, "member_bytes": m.file_size,
                         "member_crc32": f"{m.CRC:08x}", "zip_bytes": rf.size})
            print(f"  extracted {m.filename} ({m.file_size:,} bytes) from {url}", flush=True)
    if prov:
        pf = QCEW_DIR / "qcew_extraction_provenance.csv"
        old = pd.read_csv(pf) if pf.exists() else pd.DataFrame()
        pd.concat([old, pd.DataFrame(prov)]).drop_duplicates("file", keep="last").to_csv(pf, index=False)


def _parse_date(text: str):
    import re
    t = re.sub(r"<[^>]+>", " ", text).replace("&nbsp;", " ")
    m = re.search(r"([A-Za-z]+)\.?\s+(\d{1,2}),\s*(\d{4})", t)
    if not m or m.group(1)[:3].lower() not in MONTHS:
        return None
    return pd.Timestamp(int(m.group(3)), MONTHS[m.group(1)[:3].lower()], int(m.group(2)))


def release_dates() -> pd.DataFrame:
    """One row per QCEW data quarter: the release date used, and its source.
    Data quarters before 2017Q4: County Employment and Wages news-release
    date, from the news-release archive (the date in the archived file name
    cewqtr_MMDDYYYY, listed under the data year's heading). From 2017Q4: the
    release calendar's Full Data Release Date (2017Q4-2024Q3, when it
    differed from the news-release date) or its single release date (2024Q4
    on, news release and full data published together)."""
    import re
    rows = []
    html = (QCEW_DIR / "bls_news_release_archive_cewqtr.htm").read_text(encoding="utf-8", errors="replace")
    parts = re.split(r'<h4 id="(\d{4})">', html)
    for year, body in zip(parts[1::2], parts[2::2]):
        body = body.split("</ul>")[0]
        for qword, mm, dd, yy in re.findall(
                r"<li>\s*(First|Second|Third|Fourth) Quarter\s*\(<a href=\"[^\"]*cewqtr_(\d{2})(\d{2})(\d{4})", body):
            rows.append({"data_year": int(year), "data_quarter": QUARTER_WORDS[qword],
                         "news_release_date": pd.Timestamp(int(yy), int(mm), int(dd)),
                         "archive_file": f"cewqtr_{mm}{dd}{yy}"})
    arch = pd.DataFrame(rows)
    cal_html = (QCEW_DIR / "bls_qcew_release_calendar.htm").read_text(encoding="utf-8", errors="replace")
    crow = []
    for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", cal_html, flags=re.S):
        cells = re.findall(r"<td[^>]*>(.*?)</td>", tr, flags=re.S)
        if not cells:
            continue
        m = re.search(r"(\d)(?:st|nd|rd|th) Quarter (\d{4})", re.sub(r"<[^>]+>", " ", cells[0]))
        if not m:
            continue
        dates = [d for d in (_parse_date(c) for c in cells[1:]) if d is not None]
        if not dates:
            continue
        crow.append({"data_year": int(m.group(2)), "data_quarter": int(m.group(1)),
                     "calendar_news_release_date": dates[0],
                     "calendar_full_data_date": dates[1] if len(dates) > 1 else dates[0]})
    cal = pd.DataFrame(crow).drop_duplicates()
    if cal.duplicated(["data_year", "data_quarter"]).any():
        raise RuntimeError("conflicting release-calendar rows")
    out = arch.merge(cal, on=["data_year", "data_quarter"], how="outer")
    use_cal = (out["data_year"] * 4 + out["data_quarter"]) >= CALENDAR_FIRST[0] * 4 + CALENDAR_FIRST[1]
    out["release_date_used"] = out["news_release_date"].where(~use_cal, out["calendar_full_data_date"])
    out["source_used"] = np.where(
        use_cal, "QCEW release calendar " + CALENDAR_URL + " (Full Data Release Date; one date from 2024Q4)",
        "news-release archive " + ARCHIVE_URL + " (release date in archived file name " + out["archive_file"].fillna("") + ")")
    both = out["news_release_date"].notna() & out["calendar_news_release_date"].notna()
    out["archive_vs_calendar_news_date_agree"] = np.where(
        both, (out["news_release_date"] == out["calendar_news_release_date"]).astype(str), "")
    out = out.sort_values(["data_year", "data_quarter"]).reset_index(drop=True)
    print(f"  QCEW release dates: {len(out)} data quarters {out['data_year'].min()}-{out['data_year'].max()}; "
          f"archive and calendar news-release dates both available for {int(both.sum())} quarters, "
          f"disagreements: {int((out.loc[both, 'news_release_date'] != out.loc[both, 'calendar_news_release_date']).sum())}")
    return out


def forecast_date(year: int, quarter: int) -> pd.Timestamp:
    m, d = FORECAST_DAY[quarter]
    return pd.Timestamp(year + (1 if quarter == 4 else 0), m, d)


def state_codes() -> pd.DataFrame:
    bed = pd.read_csv(PROCESSED_DIR / "bed_state_establishment_births_deaths.csv", dtype={"state_code": str})
    fc = pd.read_csv(PROCESSED_DIR / "forecast_dataset.csv", usecols=["geo", "state_name"]).drop_duplicates()
    sc = bed[["state_code", "state_name"]].drop_duplicates().merge(fc, on="state_name")
    if len(sc) != 51:
        raise RuntimeError("state code map")
    return sc


def _yoy(df: pd.DataFrame, col: str) -> np.ndarray:
    lv = df.set_index(["state_code", "qd"])[col]
    prev = lv.reindex(list(zip(df["state_code"], df["qd"] - 4))).to_numpy(float)
    return np.log(df[col].to_numpy(float)) - np.log(prev)


def build_indicators(rel: pd.DataFrame):
    import gzip
    sc = state_codes()
    # ---- CES: SMU{ss}000000500000001 (NSA, total private, all employees, thousands), months 1-2
    ces = pd.read_csv(CES_DIR / CES_URL.rsplit("/", 1)[1], sep="\t", dtype=str)
    ces.columns = [c.strip() for c in ces.columns]
    for c in ces.columns:
        ces[c] = ces[c].str.strip()
    want = {f"SMU{s}000000500000001": s for s in sc["state_code"]}
    ces = ces[ces["series_id"].isin(want) & ces["period"].str.match(r"^M(0[1-9]|1[0-2])$")].copy()
    ces["state_code"] = ces["series_id"].map(want)
    ces["year"] = ces["year"].astype(int)
    ces["month"] = ces["period"].str[1:].astype(int)
    ces["value"] = pd.to_numeric(ces["value"], errors="coerce")
    ces["source"] = "flat file"
    import json
    api = []
    for f in sorted(CES_DIR.glob(f"ces_api_v1_{CES_API_YEARS[0]}-{CES_API_YEARS[1]}_part*.json")):
        for s in json.loads(f.read_text(encoding="utf-8"))["Results"]["series"]:
            for d in s["data"]:
                if d["period"][0] == "M" and d["period"] != "M13":
                    api.append({"series_id": s["seriesID"], "year": int(d["year"]), "month": int(d["period"][1:]),
                                "value": float(d["value"])})
    api = pd.DataFrame(api)
    api["state_code"] = api["series_id"].map(want)
    ov = api.merge(ces, on=["series_id", "year", "month"], suffixes=("_api", "_flat"))
    max_ov = float((ov["value_api"] - ov["value_flat"]).abs().max())
    print(f"  CES API v1 vs flat file, overlapping months: {len(ov)}, max abs difference {max_ov:.3g} (thousands)")
    if len(ov) == 0 or max_ov > 0.05:
        raise RuntimeError("CES API and flat file disagree")
    first_flat = ces.groupby("series_id")["year"].min().max()
    early = api[api["year"] < first_flat].assign(source="API v1")
    ces = pd.concat([early, ces[["series_id", "year", "month", "value", "state_code", "source"]]], ignore_index=True)
    if ces.duplicated(["series_id", "year", "month"]).any():
        raise RuntimeError("duplicate CES months")
    ces_m = ces.copy()
    ces = ces[ces["month"] % 3 != 0]                       # months 1 and 2 of each quarter
    ces["quarter"] = (ces["month"] - 1) // 3 + 1
    c2 = ces.groupby(["state_code", "year", "quarter"])["value"].agg(["mean", "count"]).reset_index()
    c2["ces_m12_avg"] = c2["mean"].where(c2["count"] == 2)
    c2["qd"] = qdate(c2["year"], c2["quarter"])
    c2["ces_m12_yoy"] = _yoy(c2, "ces_m12_avg")
    c2 = c2.merge(sc, on="state_code")
    # ---- QCEW: private (own 5), all industries (10), state level (agglvl 51, size 0)
    frames = []
    for y in QCEW_YEARS:
        with gzip.open(QCEW_DIR / f"qcew_{y}_qtrly_by_industry_10_total_all_industries.csv.gz", "rt",
                       encoding="utf-8", errors="replace") as f:
            q = pd.read_csv(f, dtype=str)
        q.columns = [c.strip() for c in q.columns]
        q = q[(q["own_code"] == "5") & (q["industry_code"] == "10") & (q["agglvl_code"] == "51")
              & (q["size_code"] == "0") & q["area_fips"].str.match(r"^\d{2}000$")]
        frames.append(q[["area_fips", "year", "qtr", "disclosure_code", "qtrly_estabs_count"
                         if "qtrly_estabs_count" in q.columns else "qtrly_estabs"]]
                      .rename(columns={"qtrly_estabs_count": "estabs", "qtrly_estabs": "estabs"}))
    q = pd.concat(frames, ignore_index=True)
    q["state_code"] = q["area_fips"].str[:2]
    q = q[q["state_code"].isin(sc["state_code"])].copy()
    q["year"], q["quarter"] = q["year"].astype(int), q["qtr"].astype(int)
    q["estabs"] = pd.to_numeric(q["estabs"], errors="coerce")
    if q.duplicated(["state_code", "year", "quarter"]).any():
        raise RuntimeError("duplicate QCEW state-quarter rows")
    q["qd"] = qdate(q["year"], q["quarter"])
    q["qcew_estabs_yoy"] = _yoy(q, "estabs")
    q = q.merge(sc, on="state_code")
    # ---- availability: most recent QCEW quarter released on or before the forecast date
    rel = rel.dropna(subset=["release_date_used"]).copy()
    rel["dq"] = qdate(rel["data_year"], rel["data_quarter"])
    rows = []
    for y in range(2005, 2026):
        for qq in (1, 2, 3, 4):
            fd = forecast_date(y, qq)
            avail = rel[rel["release_date_used"] <= fd]
            ref = int(avail["dq"].max())
            nxt = rel[rel["dq"] == ref + 1]["release_date_used"]
            rows.append({"year": y, "quarter": qq, "qd": y * 4 + qq, "forecast_date": fd.date().isoformat(),
                         "qcew_ref_qd": ref, "qcew_lag": y * 4 + qq - ref,
                         "qcew_ref_release_date": avail.loc[avail["dq"] == ref, "release_date_used"].iloc[0].date(),
                         "next_quarter_release_date": nxt.iloc[0].date() if len(nxt) else None,
                         "days_next_release_after_forecast_date": (nxt.iloc[0] - fd).days if len(nxt) else None})
    av = pd.DataFrame(rows)
    av["qcew_ref_year"], av["qcew_ref_quarter"] = (av["qcew_ref_qd"] - 1) // 4, (av["qcew_ref_qd"] - 1) % 4 + 1
    grid = pd.MultiIndex.from_product([sorted(sc["geo"]), av["qd"]], names=["geo", "qd"]).to_frame(index=False)
    ind = grid.merge(av, on="qd").merge(c2[["geo", "qd", "ces_m12_avg", "ces_m12_yoy"]], on=["geo", "qd"], how="left")
    ind = ind.merge(q[["geo", "qd", "estabs", "qcew_estabs_yoy"]].rename(
        columns={"qd": "qcew_ref_qd", "estabs": "qcew_ref_estabs"}), on=["geo", "qcew_ref_qd"], how="left")
    cols = ["geo", "year", "quarter", "forecast_date", "ces_m12_avg", "ces_m12_yoy", "qcew_ref_year",
            "qcew_ref_quarter", "qcew_lag", "qcew_ref_release_date", "qcew_ref_estabs", "qcew_estabs_yoy"]
    ind = ind.sort_values(["year", "quarter", "geo"])[cols].reset_index(drop=True)
    return ind, av, c2, q, ces_m


def d2_data() -> None:
    print("\n[D2] timely-indicator data (no relationship with births is examined)", flush=True)
    download_all()
    rel = release_dates()
    rel.to_csv(TABLE_DIR / "a6_D2_qcew_release_dates.csv", index=False, date_format="%Y-%m-%d")
    ind, av, c2, q, ces_m = build_indicators(rel)
    ind.to_csv(TABLE_DIR / "a6_D2_indicators.csv", index=False)
    av.drop(columns=["qd", "qcew_ref_qd"]).to_csv(TABLE_DIR / "a6_D2_qcew_availability.csv", index=False)
    cov = []
    for name, df_, col in [("CES SMU..05..01 monthly level", ces_m, "value"),
                           ("CES months 1-2 average, YoY", c2, "ces_m12_yoy"),
                           ("QCEW private establishments, level", q, "estabs"),
                           ("QCEW private establishments, YoY", q, "qcew_estabs_yoy")]:
        d = df_.dropna(subset=[col])
        first, last = d.sort_values(["year"]).iloc[0], d.sort_values(["year"]).iloc[-1]
        lab = "month" if "month" in d.columns and "quarter" not in d.columns else "quarter"
        fy, ly = int(d["year"].min()), int(d["year"].max())
        fp = int(d.loc[d["year"] == fy, lab].min())
        lp = int(d.loc[d["year"] == ly, lab].max())
        cov.append({"indicator": name, "states": d["state_code"].nunique(),
                    "first": f"{fy}{'M' if lab == 'month' else 'Q'}{fp}", "last": f"{ly}{'M' if lab == 'month' else 'Q'}{lp}",
                    "n_obs": len(d), "n_missing_in_span": int(df_[col].isna().sum())})
    rows_needed = ind[qdate(ind["year"], ind["quarter"]) >= qdate(2006, 4)]
    for col in ["ces_m12_yoy", "qcew_estabs_yoy"]:
        cov.append({"indicator": f"{col} at target quarters 2006Q4-2025Q4 (model rows)",
                    "states": rows_needed.dropna(subset=[col])["geo"].nunique(),
                    "first": "2006Q4", "last": "2025Q4",
                    "n_obs": int(rows_needed[col].notna().sum()),
                    "n_missing_in_span": int(rows_needed[col].isna().sum())})
    cov = pd.DataFrame(cov)
    cov.to_csv(TABLE_DIR / "a6_D2_indicator_coverage.csv", index=False)
    print(cov.to_string(index=False))
    a = av[av["year"] >= 2006]
    print("  QCEW lag (target quarter minus QCEW reference quarter), targets 2006-2025:",
          a["qcew_lag"].value_counts().sort_index().to_dict())
    print("  targets using t-3:", ", ".join(f"{r.year}Q{r.quarter}" for r in a[a["qcew_lag"] != 2].itertuples()))
    close = a[a["days_next_release_after_forecast_date"].abs() <= 7]
    print("  next QCEW quarter released within 7 days of the forecast date:",
          ", ".join(f"{r.year}Q{r.quarter} ({r.days_next_release_after_forecast_date:+d} d)" for r in close.itertuples()))


def main() -> None:
    print("[D1] benchmark suite, target quarters 2010Q1-2025Q4", flush=True)
    preds = d1()
    selection(preds)
    if "--d1-only" not in sys.argv:
        d2_data()


if __name__ == "__main__":
    main()
