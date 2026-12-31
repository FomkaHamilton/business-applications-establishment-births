"""
Download helpers for pre-analysis plan Addendum 6, stream E (data vintages).
Used by run_addendum6_e.py; nothing here runs on import.

  E1  copies the BFS file retrieved on 2026-12-29 (after Census's annual
      update of 12 November 2026) into data/raw/bfs/2026-12-29/.
  E2  real-time state BFS vintages from ALFRED (St. Louis Fed, release 443),
      keyless CSV endpoint alfredgraph.csv. Quarterly series (vintages
      2018-02-14 to 2021-01-14) and monthly series (2021-02-10 onward).
      For every series ID the ALFRED "download data" page is saved (it lists
      the series' vintage dates), then the series is fetched at every listed
      vintage, at most VINTAGES_PER_REQUEST vintages per request (ALFRED
      silently truncates longer requests; checked 2026-12-31).
  E3  archived BED news releases (bls.gov/news.release/archives/cewbd_*.htm).

Every downloaded file is saved under data/raw/<source>/<retrieval date>/
and recorded in that folder's SHA256SUMS.txt. A file is re-used (not
downloaded again) if it exists and its SHA-256 matches SHA256SUMS.txt, so an
interrupted run resumes where it stopped. Downloads are untrusted data: they
are only parsed (CSV / HTML text), never executed.

Politeness: at most about one request per second (MIN_INTERVAL), retries
with exponential backoff, the project's User-Agent (src/acquisition).
"""

from __future__ import annotations

import hashlib
import re
import shutil
import sys
import time
from pathlib import Path

import requests

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
sys.path.insert(0, str(PROJECT_ROOT / "src" / "acquisition"))

MIN_INTERVAL = 1.1  # seconds between requests
MAX_TRIES = 6
VINTAGES_PER_REQUEST = 10

ALFRED_BASE = "https://alfred.stlouisfed.org"
# Fixed so that a run resumed on a later day re-uses the same cache.
ALFRED_RETRIEVAL_DATE = "2026-12-31"
BED_ARCHIVE_RETRIEVAL_DATE = "2026-12-31"
BFS_DEC_RETRIEVAL_DATE = "2026-12-29"
# Census overwrites bfs_monthly.csv at each release, so the 29 December 2026
# file cannot be downloaded again. It was retrieved from
# https://www.census.gov/econ/bfs/csv/bfs_monthly.csv on 2026-12-29 during the
# Phase 1 audit and must be placed at data/raw/bfs/2026-12-29/ (SHA-256 below,
# also in SHA256SUMS.txt there and in data/MANIFEST.md).
BFS_DEC_SHA256 = "094d1734d58e8fc67422b244271a0b8f4f8f80f087bb5516a8a60b3beb2f98e9"

# ALFRED series-ID prefixes (NSA), checked against the ALFRED pages for
# California on 2026-12-31: quarterly <prefix><ST> to January 2021, monthly
# <prefix><ST> from February 2021.
ALFRED_PREFIX = {
    "BA": {"quarterly": "BUSAPPNSA", "monthly": "BABATOTALNSA"},
    "HBA": {"quarterly": "HPBUSAPPNSA", "monthly": "BAHBATOTALNSA"},
    "WBA": {"quarterly": "PWBUSAPPNSA", "monthly": "BAWBATOTALNSA"},
    "CBA": {"quarterly": "CBUSAPPNSA", "monthly": "BACBATOTALNSA"},
}

_session: requests.Session | None = None
_last_request = 0.0


# ------------------------------------------------------------ checksums

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_sums(folder: Path) -> dict[str, str]:
    p = folder / "SHA256SUMS.txt"
    if not p.exists():
        return {}
    out = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, name = line.split(maxsplit=1)
            out[name.strip().lstrip("*")] = digest
    return out


def write_sums(folder: Path, sums: dict[str, str]) -> None:
    lines = [f"{d}  {n}" for n, d in sorted(sums.items())]
    (folder / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def cached_ok(folder: Path, rel: str, sums: dict[str, str]) -> bool:
    p = folder / rel
    return p.exists() and sums.get(rel) == sha256(p)


# ------------------------------------------------------------ HTTP

def _get(url: str) -> requests.Response:
    """Polite GET with retries. Raises PermissionError on 401/403 (an access
    block, which is reported and not worked around)."""
    global _session, _last_request
    if _session is None:
        from user_agent import user_agent
        _session = requests.Session()
        _session.headers["User-Agent"] = user_agent()
    for attempt in range(MAX_TRIES):
        wait = MIN_INTERVAL - (time.monotonic() - _last_request)
        if wait > 0:
            time.sleep(wait)
        _last_request = time.monotonic()
        try:
            r = _session.get(url, timeout=90)
        except requests.RequestException as e:
            err = repr(e)
        else:
            if r.status_code in (401, 403):
                raise PermissionError(f"HTTP {r.status_code} for {url}")
            if r.status_code == 200:
                return r
            if r.status_code == 404:
                r.raise_for_status()
            err = f"HTTP {r.status_code}"
        backoff = 2 ** (attempt + 1)
        print(f"    retry {attempt + 1}/{MAX_TRIES} after {err}; sleeping {backoff}s", flush=True)
        time.sleep(backoff)
    raise RuntimeError(f"giving up on {url}")


def _save(folder: Path, rel: str, content: bytes, sums: dict[str, str]) -> Path:
    p = folder / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".part")
    tmp.write_bytes(content)
    tmp.replace(p)
    sums[rel] = sha256(p)
    write_sums(folder, sums)
    return p


# ------------------------------------------------------------ E1

def copy_bfs_december() -> Path:
    folder = RAW_DIR / "bfs" / BFS_DEC_RETRIEVAL_DATE
    folder.mkdir(parents=True, exist_ok=True)
    rel = f"bfs_monthly_{BFS_DEC_RETRIEVAL_DATE}.csv"
    sums = read_sums(folder)
    path = folder / rel
    if not path.exists() or sha256(path) != BFS_DEC_SHA256:
        raise FileNotFoundError(
            f"{path} is missing or does not match SHA-256 {BFS_DEC_SHA256}; "
            "see the comment at BFS_DEC_SHA256 (the file cannot be re-downloaded)")
    if sums.get(rel) != BFS_DEC_SHA256:
        sums[rel] = BFS_DEC_SHA256
        write_sums(folder, sums)
    return path


# ------------------------------------------------------------ E2 (ALFRED)

def alfred_folder() -> Path:
    return RAW_DIR / "alfred" / ALFRED_RETRIEVAL_DATE


def alfred_vintage_dates(series_id: str) -> list[str]:
    """Vintage dates listed on the series' ALFRED download page (saved raw)."""
    folder = alfred_folder()
    sums = read_sums(folder)
    rel = f"vintage_pages/{series_id}.html"
    if not cached_ok(folder, rel, sums):
        r = _get(f"{ALFRED_BASE}/series/downloaddata?seid={series_id}")
        _save(folder, rel, r.content, sums)
    html = (folder / rel).read_text(encoding="utf-8", errors="replace")
    dates = sorted(set(re.findall(r'<option value="(\d{4}-\d{2}-\d{2})"', html)))
    if not dates:
        raise RuntimeError(f"no vintage dates found for {series_id}")
    return dates


def alfred_series_csvs(series_id: str, vintages: list[str]) -> list[Path]:
    """The series at each vintage, VINTAGES_PER_REQUEST vintages per request.
    Each response must return exactly the requested columns."""
    folder = alfred_folder()
    sums = read_sums(folder)
    out = []
    for i in range(0, len(vintages), VINTAGES_PER_REQUEST):
        chunk = vintages[i:i + VINTAGES_PER_REQUEST]
        rel = f"csv/{series_id}_{chunk[0]}_{chunk[-1]}.csv"
        if not cached_ok(folder, rel, sums):
            url = (f"{ALFRED_BASE}/graph/alfredgraph.csv?id={','.join([series_id] * len(chunk))}"
                   f"&vintage_date={','.join(chunk)}")
            r = _get(url)
            header = r.text.splitlines()[0].strip().split(",")
            expected = ["observation_date"] + [f"{series_id}_{v.replace('-', '')}" for v in chunk]
            if header != expected:
                raise RuntimeError(f"unexpected columns for {series_id} {chunk}: {header}")
            _save(folder, rel, r.content, sums)
        out.append(folder / rel)
    return out


# ------------------------------------------------------------ E3 (BLS archive)

def bed_archive_folder() -> Path:
    return RAW_DIR / "bed_archive" / BED_ARCHIVE_RETRIEVAL_DATE


def bls_page(url: str, rel: str) -> Path:
    folder = bed_archive_folder()
    sums = read_sums(folder)
    if not cached_ok(folder, rel, sums):
        r = _get(url)
        _save(folder, rel, r.content, sums)
    return folder / rel


def fetch_all_alfred(states: list[str]) -> dict[tuple[str, str, str], list[Path]]:
    """Every (series, frequency, state) at every listed vintage.
    Returns {(series, frequency, state): [csv paths]}."""
    out = {}
    n = 0
    for label, prefixes in ALFRED_PREFIX.items():
        for freq, prefix in prefixes.items():
            for st in states:
                sid = f"{prefix}{st}"
                out[(label, freq, st)] = alfred_series_csvs(sid, alfred_vintage_dates(sid))
                n += 1
                if n % 25 == 0:
                    print(f"    ALFRED: {n} series done", flush=True)
    return out
