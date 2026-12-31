# Data Manifest: Project 1

This manifest documents every acquisition (source, retrieval date, parameters and transformations) so that another researcher can rebuild the processed data from scratch. Raw files are not committed to git (see the root `.gitignore`); this manifest and the acquisition and cleaning scripts are the reproducibility record. The processed files described below are small, built from public and unrestricted sources, and are committed as listed exceptions in `.gitignore`.

## 1. Census Business Formation Statistics (BFS)

- **Source:** https://www.census.gov/econ/bfs/csv/bfs_monthly.csv
- **Methodology:** https://www.census.gov/econ/bfs/technicaldocumentation/methodology.html
- **Retrieved:** 2026-10-14, via `src/acquisition/fetch_bfs.py`
- **Raw file:** `data/raw/bfs/bfs_monthly_2026-10-14.csv` (2.8 MB, wide format; 36,884 lines: a header and 36,883 data rows)
- **Access:** no API key required. No robots.txt restriction on this path (checked 2026-10-14).
- **Coverage as retrieved:** monthly, 2004–2026 (through September 2026; October–December 2026 are present as blank future months). National, 4 Census regions, 50 states, DC and Puerto Rico. Industry (NAICS) detail is national only; state, region and territory rows exist only for `naics_sector == "TOTAL"`.
- **Series kept:** BA_BA (all business applications), BA_HBA (high-propensity applications), BA_WBA (applications with planned wages) and BA_CBA (corporate applications), the four candidate predictor series for RQ1 and RQ2. Also kept for context, but not used as predictors: BF_BF4Q, BF_BF8Q, BF_PBF4Q, BF_PBF8Q, BF_SBF4Q, BF_SBF8Q, BF_DUR4Q and BF_DUR8Q (Census's own business-formation series and projections).
- **Transformation:** `src/cleaning/clean_bfs.py` filters to `naics_sector == "TOTAL"`, reshapes from wide (one column per month) to long, adds a `geo_type` column (national, region, state or territory; DC is treated as a state), and writes `data/processed/bfs_state_applications.csv` (327,636 rows).
  - Flagged cells become missing: values are converted with `pd.to_numeric(..., errors="coerce")`, so the flag codes in the raw file are set to `NaN` without a warning. In the `TOTAL` rows kept, these are 4,816 cells flagged "D" (BF_BF8Q and BF_SBF8Q, 2,408 each, 18 states) and 3,432 cells flagged "NA" (all Puerto Rico, BF_* series only). The 48 cells flagged "S" are in national NAICS-sector rows, which are dropped. No cell of the four application series (BA_BA, BA_HBA, BA_WBA, BA_CBA) is flagged (checked 2026-12-31).
- **Known limitation:** this is the current (final) vintage, not a real-time vintage. BFS vintages do exist on ALFRED (Federal Reserve Bank of St. Louis, release IDs 443 and 468, confirmed in the Phase 1 literature review), but pulling them requires a free FRED/ALFRED API key (Addendum 6 later used ALFRED's keyless CSV endpoint instead; Section 7). The pre-analysis plan (§3) uses final-vintage data for both BFS and BED, for consistency, because BED has no vintage archive. A sensitivity check using real-time BFS vintages is noted there as a possible extension.

## 2. BLS Business Employment Dynamics (BED): state establishment births and deaths

- **Source:** https://download.bls.gov/pub/time.series/bd/ (bulk flat files)
- **Retrieved:** 2026-10-14, via `src/acquisition/fetch_bed.py`
- **Raw files:** `data/raw/bed/2026-10-14/` contains `bd.data.1.AllItems` (253.5 MB, 4,598,544 data rows, all published BED series), `bd.series` (5.6 MB, the series directory) and 12 small lookup and reference files (`bd.state`, `bd.dataclass`, `bd.seasonal`, `bd.ratelevel`, `bd.sizeclass`, `bd.ownership`, `bd.periodicity`, `bd.unitanalysis`, `bd.dataelement`, `bd.industry`, `bd.footnote`, `bd.contacts`).
- **Access:** no API key required for the bulk flat-file download (distinct from the registered, rate-limited BLS API). No robots.txt restriction found on download.bls.gov (checked 2026-10-14).
- **Selection criteria** (`src/cleaning/clean_bed.py`): geography = state level (`msa_code = 00000`, `county_code = 000`); industry = total private (`industry_code = 000000`); unit of analysis = establishment, not employment; data element = number of establishments (not employment associated with births or deaths); size class = all sizes combined (`00`); data class = Establishment Births (07) and Establishment Deaths (08); periodicity = quarterly. Both seasonal adjustments (SA and NSA) and both rate and level forms are kept; the choice between primary and robustness series is made in the analysis code, not here.
- **Result:** 432 target series IDs, written to `data/processed/bed_state_establishment_births_deaths.csv` (57,648 rows). The file covers the national total, all 50 states, DC, Puerto Rico and the Virgin Islands (54 geographies). The state-level analysis panel (50 states and DC) is a filtered subset of this file, not a separate file.
- **Coverage:** 1992Q3–2025Q4 for establishment births and 1992Q3–2025Q1 for establishment deaths. BLS publishes deaths with a lag of about 3 quarters relative to births, which this pull confirms: 2025Q2–Q4 deaths are null. All 1,284 null values are explained by (a) this death-reporting lag (648 nulls) and (b) the first few published quarters (1992Q3–1993Q1), in which some series and state combinations are not yet populated (636 nulls).
- **Known limitation:** the Phase 1 literature review found no real-time vintage archive for BED (not on ALFRED or elsewhere), so this file contains final-vintage data only. The pre-analysis plan (§3) resolved this by evaluating on final-vintage data and stating the limitation; no vintage history was hand-constructed from the BLS news-release archive (`bls.gov/news.release/archives/cewbd_*.htm`). Addendum 6 (item E3) later used that archive for a descriptive check of national revisions only (Section 7).
- **Separate measurement caveat (from the literature review):** BLS (BED/CES) and Census establishment universes have diverged structurally over time (Cao, Hyatt, Mukoyama & Sager, CES-WP-26-36 / FEDS 2026-40). BED and Census establishment counts should not be treated as interchangeable. The forecasting outcome in this project comes from the BLS (BED) universe; the Census BDS data (Section 3) are used only for the RQ4 new-firm share.

## 3. Census Business Dynamics Statistics (BDS): state × firm age

- **Source:** https://www2.census.gov/programs-surveys/bds/tables/time-series/2023/bds2023_st_fa.csv (linked from https://www.census.gov/data/datasets/time-series/econ/bds/bds-datasets.html)
- **Retrieved:** 2026-10-15, via `src/acquisition/fetch_bds.py`
- **Raw file:** `data/raw/bds/bds2023_st_fa_2026-10-15.csv` (3.8 MB)
- **Access:** no API key required for this bulk CSV. No robots.txt restriction found on www2.census.gov (checked 2026-10-14).
- **Coverage:** annual (BDS's March-to-March reference year), 1978–2023, 50 states and DC, 12 firm-age categories.
- **Purpose:** RQ4 only (the exploratory heterogeneity question); not part of the quarterly forecasting panel.
- **Transformation:** `src/cleaning/clean_bds.py` computes `new_firm_share = estabs_entry[firm age 0] / sum(estabs_entry, all firm ages)` for each state-year and writes `data/processed/bds_state_new_firm_share.csv` (2,346 rows). The mean is 66.8% across all state-years and 61.1% for 2010–2019.
  - The denominator includes "left-censored" firms: firms that already existed when the BDS series begins, so their exact age is unknown.
  - An earlier version excluded them, giving a 77.9% mean, which overstated the share. This was corrected on 2026-10-15, before the file was used in any analysis.
- **Status:** used in the RQ4 analysis ([Addendum 4](../pre_analysis_plan_addendum_4.md); `src/analysis/run_rq4.py`), which reads this file directly. It is not merged into the quarterly forecasting panel.

## 4. Integrated quarterly panel (derived, not a separate source)

- **Built by:** `src/cleaning/build_panel.py`, which aggregates BFS from monthly to quarterly (summing the 3 months; all 3 must be present, otherwise `NaN`) and merges with BED on state name, seasonal adjustment, year and quarter.
- **Output:** `data/processed/analysis_panel_quarterly.csv`, 9,116 rows (53 geographies × 2 seasonal adjustments × about 86 quarters).
- **`in_test_window` flag:** `True` for 2023Q1 onward. The file keeps the full history rather than deleting the test window. Development-window analyses filter on this flag: `src/analysis/exploratory_analysis.py` (Phase 3) drops test-window rows before running and prints a confirmation. The test window stayed locked until the pre-analysis plan was committed and was first used in the Phase 5 evaluation.

## 5. Forecast dataset (derived)

- **Built by:** `src/cleaning/build_forecast_dataset.py` from the integrated panel, implementing the pseudo-real-time information set and forecast horizons of the pre-analysis plan (§3 and §6). The conventions are documented in the script's header.
- **Output:** `data/processed/forecast_dataset.csv` (8,772 rows, NSA and SA series as separate rows): year-over-year log changes of establishment births and of the four BFS series, with the lags used by the forecasting models, winsorized versions for reference, and the `in_test_window` flag.

## 6. Later BED release (28 October 2026)

- **Retrieved:** 2026-11-04, via `src/acquisition/fetch_bed.py`, into `data/raw/bed/2026-11-04/` (same files as Section 2). This release added 2026Q1 and revised 2025.
- **Uses:**
  - scoring the pre-registered live forecasts (Addendum 3), which reads the raw folder directly;
  - the BED revision check of Addendum 5 (item G3), which re-scores the test-window forecasts against this release.
- **Extract:** `src/cleaning/extract_bed_vintage.py` writes `data/processed/bed_state_births_nsa_2026-11-04.csv`, 7,260 rows: establishment births, levels, not seasonally adjusted, for the same 54 geographies as Section 2, 1992Q3–2026Q1. The extract is committed so that the revision check can be reproduced without the 255 MB raw file.
- **Not used** to rebuild the panel or the forecast dataset: the analysis vintage remains the 2026-10-14 pull.

## 7. Addendum 6 downloads (retrieved 2026-12-29 and 2026-12-31)

Raw data for the analyses of [Addendum 6](../pre_analysis_plan_addendum_6.md). Each folder has a `SHA256SUMS.txt`, written by the download code. The scripts re-use a file when it exists and matches that list, and download only missing files, so a run with these folders in place makes no network requests. None of these files is used to rebuild the panel or the forecast dataset.

- **BFS, later vintage (item E1):** `data/raw/bfs/2026-12-29/bfs_monthly_2026-12-29.csv` (2.9 MB), the same Census file as Section 1, retrieved on 2026-12-29 during the Phase 1 audit, after Census's annual update of 12 November 2026. Census overwrites this file at each release, so it cannot be downloaded again; `src/analysis/a6_e_fetch.py` checks it against the SHA-256 below and stops if it is missing. Read by `src/analysis/run_addendum6_e.py`, which rebuilds the application predictors in memory.
- **CES (item D2):** `data/raw/ces/2026-12-31/`, via `src/analysis/run_addendum6_d_select.py` (state series) and `run_addendum6_d.py` (national series).
  - `sm.data.56.TotalPrivate.Current` (28.2 MB): the BLS flat file of state and metro-area CES total-private series, https://download.bls.gov/pub/time.series/sm/sm.data.56.TotalPrivate.Current (starts January 2007).
  - `ces_api_v1_2005-2008_part1.json` to `part3.json`: state total-private employment, not seasonally adjusted (series `SMU<state>000000500000001`), 2005–2008, from the keyless BLS Public Data API v1 (https://api.bls.gov/publicAPI/v1/timeseries/data/), 25 series per request. The 2007–2008 overlap with the flat file serves as a consistency check.
  - `ces_api_v1_CEU0500000001_<years>.json` (2005–2014, 2015–2024, 2025–2026): national total-private employment, not seasonally adjusted, from the same API.
- **QCEW (item D2):** `data/raw/qcew/2026-12-31/`, via `src/analysis/run_addendum6_d_select.py`.
  - `qcew_<year>_qtrly_by_industry_10_total_all_industries.csv.gz`, 2004–2025 (22 files, about 5 MB each): the "10 Total, all industries" member of BLS's annual archive `https://data.bls.gov/cew/data/files/<year>/csv/<year>_qtrly_by_industry.zip`, read with HTTP range requests (the archives, 460–520 MB each, are not downloaded whole) and re-compressed with gzip (timestamp 0). `qcew_extraction_provenance.csv` records each member's name, size and CRC-32 and the archive's size; the script writes it, but it is not listed in the folder's `SHA256SUMS.txt`.
  - `bls_news_release_archive_cewqtr.htm` (https://www.bls.gov/bls/news-release/cewqtr.htm) and `bls_qcew_release_calendar.htm` (https://www.bls.gov/cew/release-calendar.htm): the pages from which the QCEW release dates are taken.
- **ALFRED real-time BFS vintages (item E2):** `data/raw/alfred/2026-12-31/`, via `src/analysis/a6_e_fetch.py`, from ALFRED's keyless CSV endpoint `https://alfred.stlouisfed.org/graph/alfredgraph.csv` (release 443). 2,244 files (34.6 MB): 408 vintage-list pages (`vintage_pages/<series ID>.html`: 4 application series × 2 frequencies × 50 states and DC) and 1,836 CSV files (`csv/<series ID>_<first vintage>_<last vintage>.csv`, at most 10 vintages each). The quarterly series (`BUSAPPNSA`, `HPBUSAPPNSA`, `PWBUSAPPNSA`, `CBUSAPPNSA` + state) cover vintages to January 2021, the monthly series (`BABATOTALNSA`, `BAHBATOTALNSA`, `BAWBATOTALNSA`, `BACBATOTALNSA` + state) vintages from February 2021; vintage dates in the files run from 2018-02-14 to 2026-12-11. The SHA-256 of every file is in the folder's `SHA256SUMS.txt` (2,244 lines; its own SHA-256 is below).
- **BED news-release archive (item E3):** `data/raw/bed_archive/2026-12-31/`, via `src/analysis/a6_e_fetch.py`. 72 files (9.8 MB): the archive index `index_cewbd.htm` (https://www.bls.gov/bls/news-release/cewbd.htm) and 71 archived BED news releases, `releases/cewbd_<MMDDYYYY>.htm` (https://www.bls.gov/news.release/archives/), released 2009-05-19 to 2026-10-28. The SHA-256 of every file is in the folder's `SHA256SUMS.txt` (72 lines; its own SHA-256 is below).

## Reproducing from scratch

Use the one-command pipeline, [../replication/run_all.py](../replication/run_all.py):

- **Default mode** starts from the committed processed files and reproduces the committed numbers.
- **`--full`** re-downloads the raw data first. The download scripts send a contact address to Census and BLS, read from the `RESEARCH_CONTACT_EMAIL` environment variable (or a git-ignored `.env` file at the repository root).

Re-downloading creates new dated raw files rather than overwriting earlier pulls. Both source agencies revise their data, so a later download can differ from the vintage used here.

### Raw-file checksums (SHA-256) for the vintage used in the analysis

| File | Retrieved | SHA-256 |
|---|---|---|
| `raw/bfs/bfs_monthly_2026-10-14.csv` | 2026-10-14 | `8b759b60dc7518ae6ae3d1cf1e80fc3f0ed5295ab4eb6a263bfb26ae742c06c4` |
| `raw/bed/2026-10-14/bd.data.1.AllItems` | 2026-10-14 | `88ff1e867c714f85d68d565f14b1a98e616e6eb91d894544743d58623bcd4055` |
| `raw/bed/2026-10-14/bd.series` | 2026-10-14 | `ea09556dc0e36a37b3946c56913a2007125e1f61e70938482b64f8768da7a8ed` |
| `raw/bds/bds2023_st_fa_2026-10-15.csv` | 2026-10-15 | `adb23fccea76d1cbcc27291b43054f366151f146174979c11b9eeadedd9c679b` |
| `raw/bed/2026-11-04/bd.data.1.AllItems` (later release, Section 6) | 2026-11-04 | `8fd11308f099f6a1b8b89661b3696e895ad464fb1f452098ea8960a865ed159e` |
| `raw/bed/2026-11-04/bd.series` (later release, Section 6) | 2026-11-04 | `5a7f48dd14eecfe53bdf0772a6b33260cd9f3bf90778f599d5a9b5577f0087c2` |

The 12 BED lookup and reference files are identical in the two BED folders (`raw/bed/2026-10-14/`, retrieved 2026-10-14, and `raw/bed/2026-11-04/`, retrieved 2026-11-04); each SHA-256 below holds for both copies (recomputed from the files on 2026-12-31; they match the Phase 1 audit's list).

| File (in both BED folders) | SHA-256 |
|---|---|
| `bd.contacts` | `2f8854add0c693e3a97e9929009790b1db59a97147922bd9782ef1dbf5d62f1c` |
| `bd.dataclass` | `1a912fc027b2679e4dd5da5ebdfc37657ce0aa1b6c12fbf42191d7c3692cd7ba` |
| `bd.dataelement` | `438cbe097ee57146acce647246630cec7de708f3baac3984a191d5555faed089` |
| `bd.footnote` | `a1cb15857931e89ce0e0e6a8f202d3070a3474dbe39f79ea869e0b5cc1db83a7` |
| `bd.industry` | `6dec181f5061346f6e45b95912e99953e3b78c33709d2768fede2362e7d7c144` |
| `bd.ownership` | `019754faeb0675d78afbf2af62b08923e1fb32a6ffff56dfb3587b2853b5b226` |
| `bd.periodicity` | `be7f0c34d8f8f8b4d2e00b6755cfea054230e1f80512912e8a73a3a7e2ef9dca` |
| `bd.ratelevel` | `27373d532ac5c5b292d7d26b3d79db42f36a189d9ea8a4e89d7f31e57f83e156` |
| `bd.seasonal` | `9593252368e2787a16be26d8883593e91d3104f8213326274f5fce90a0f86788` |
| `bd.sizeclass` | `43fc953375071a7d1d4235bb576b1c5eb5868182139ae98deeb5a37b3919f20f` |
| `bd.state` | `c9ac6e75f4767c84ae18c19faaf7f172c9008a0bc689d7863783563af76a2c83` |
| `bd.unitanalysis` | `b7abecb7a52e68ea65308ace9701c9adb5bacdeef090e31826806b19db57a78a` |

### Raw-file checksums (SHA-256) for the Addendum 6 downloads (Section 7)

| File | Retrieved | SHA-256 |
|---|---|---|
| `raw/bfs/2026-12-29/bfs_monthly_2026-12-29.csv` | 2026-12-29 | `094d1734d58e8fc67422b244271a0b8f4f8f80f087bb5516a8a60b3beb2f98e9` |
| `raw/ces/2026-12-31/ces_api_v1_2005-2008_part1.json` | 2026-12-31 | `3263b74424211ddcef5f27e43047fccfc3b5e8af0ac7f5dd090f40f813132d7c` |
| `raw/ces/2026-12-31/ces_api_v1_2005-2008_part2.json` | 2026-12-31 | `d53ec57555155e485ffe80a2a4ca5e66d455ee049afda3e90e57c2a151ec8885` |
| `raw/ces/2026-12-31/ces_api_v1_2005-2008_part3.json` | 2026-12-31 | `f9b6904c4d00cfe864794374cf06a0e6373fafa3bc48dd97f98894effcad4119` |
| `raw/ces/2026-12-31/ces_api_v1_CEU0500000001_2005-2014.json` | 2026-12-31 | `1be60d4a6b77539adc3c903ada48e70b7318a5fb57ac476686baf02e71112640` |
| `raw/ces/2026-12-31/ces_api_v1_CEU0500000001_2015-2024.json` | 2026-12-31 | `6a90f06e80914f666c031ccdf140f310f508f19540ba86f271af58ba79404d88` |
| `raw/ces/2026-12-31/ces_api_v1_CEU0500000001_2025-2026.json` | 2026-12-31 | `cb85656e142f41768d51631052a55c35952cf2b684ddc125b2d0ef6dd261e0c7` |
| `raw/ces/2026-12-31/sm.data.56.TotalPrivate.Current` | 2026-12-31 | `b7a2fef157d74034571c78cac3eb372b8dee509f2b1d256b5cd0b1f7d7300b46` |
| `raw/qcew/2026-12-31/bls_news_release_archive_cewqtr.htm` | 2026-12-31 | `18223223fcb7d30bcaaae9af534d0a70b2b40a1a17850d3f5b573fb7bac4463e` |
| `raw/qcew/2026-12-31/bls_qcew_release_calendar.htm` | 2026-12-31 | `aaa9d9651e50bda175cf606bac6b8f601ff3811daa6e02abb31522f1a2544274` |
| `raw/qcew/2026-12-31/qcew_2004_qtrly_by_industry_10_total_all_industries.csv.gz` | 2026-12-31 | `63052745580fb08104ef41bd475d73b23d141195784ed43941a6efb794afa41d` |
| `raw/qcew/2026-12-31/qcew_2005_qtrly_by_industry_10_total_all_industries.csv.gz` | 2026-12-31 | `71acae46f10185cd7a6b650d07532397d231e03ee62113422ea42985b0490712` |
| `raw/qcew/2026-12-31/qcew_2006_qtrly_by_industry_10_total_all_industries.csv.gz` | 2026-12-31 | `703b4d889ade0aa8390d276e2d1162b132612f91fbd67f7a99bcbb53cb7a759e` |
| `raw/qcew/2026-12-31/qcew_2007_qtrly_by_industry_10_total_all_industries.csv.gz` | 2026-12-31 | `348355daff2e710c1da3ef06e9471574677f53d5f5881d33c1b42e812714639c` |
| `raw/qcew/2026-12-31/qcew_2008_qtrly_by_industry_10_total_all_industries.csv.gz` | 2026-12-31 | `2dbf5b50bccdc48425a51eeaf2a639ce333dc09fc7722144897f5e1ea19aa0ca` |
| `raw/qcew/2026-12-31/qcew_2009_qtrly_by_industry_10_total_all_industries.csv.gz` | 2026-12-31 | `4a4cb6ca5b218c3dbbe941a485ea9e3fefe8e6f72723a28ae0ce56d53aeea9ce` |
| `raw/qcew/2026-12-31/qcew_2010_qtrly_by_industry_10_total_all_industries.csv.gz` | 2026-12-31 | `8051f87bae659ba43472a57bcde7ef86f496cef2bcc54d408fb3ab47af8c2e6c` |
| `raw/qcew/2026-12-31/qcew_2011_qtrly_by_industry_10_total_all_industries.csv.gz` | 2026-12-31 | `12c2a68a67b7bf2413cd68982f7b528fbb03c28f811841c9e8fb9e1dd83cbb31` |
| `raw/qcew/2026-12-31/qcew_2012_qtrly_by_industry_10_total_all_industries.csv.gz` | 2026-12-31 | `0ca3435f033811a71e63927b93ea94ce7b5a556f6efbe10bb77831d4d0284ed4` |
| `raw/qcew/2026-12-31/qcew_2013_qtrly_by_industry_10_total_all_industries.csv.gz` | 2026-12-31 | `130502ca8ffa084be845ff6e9c5b4de927fe43f63e52b4cce6d66b3f33f98b8d` |
| `raw/qcew/2026-12-31/qcew_2014_qtrly_by_industry_10_total_all_industries.csv.gz` | 2026-12-31 | `0fd3c1ad6017ac7d71053b8452844de4adce1747956149bf197b9ba7e4333f90` |
| `raw/qcew/2026-12-31/qcew_2015_qtrly_by_industry_10_total_all_industries.csv.gz` | 2026-12-31 | `228349c21fdb4d8ddf4cb5635bbbc4b61453fabd14b783cc77a3b443553149e2` |
| `raw/qcew/2026-12-31/qcew_2016_qtrly_by_industry_10_total_all_industries.csv.gz` | 2026-12-31 | `fafa129a22b18399cbc1456ea6f323880b0d13d7167f8ecfa0a487520ba83f0e` |
| `raw/qcew/2026-12-31/qcew_2017_qtrly_by_industry_10_total_all_industries.csv.gz` | 2026-12-31 | `bc184a103969697f2a23f4c4c9a23446504ab9de8ed26a9386aa54ac2230dc51` |
| `raw/qcew/2026-12-31/qcew_2018_qtrly_by_industry_10_total_all_industries.csv.gz` | 2026-12-31 | `a1ec699fa06cd4e0aeb7b60b0c52bbe0be068991f3f2796a1cdfc62d072f14d3` |
| `raw/qcew/2026-12-31/qcew_2019_qtrly_by_industry_10_total_all_industries.csv.gz` | 2026-12-31 | `3db422fe044b9b2e76b959a19a030936919f5c080c7e66ac354f88c40eaac7a8` |
| `raw/qcew/2026-12-31/qcew_2020_qtrly_by_industry_10_total_all_industries.csv.gz` | 2026-12-31 | `ba81d89019f1ba297ec5c14bf715d351c01fb5cc03fc5ff7ee3297430ae6a392` |
| `raw/qcew/2026-12-31/qcew_2021_qtrly_by_industry_10_total_all_industries.csv.gz` | 2026-12-31 | `1c0e6fd657236ff3f75538adc4c0ae050188dba8910e24e57f8198c12b4b541b` |
| `raw/qcew/2026-12-31/qcew_2022_qtrly_by_industry_10_total_all_industries.csv.gz` | 2026-12-31 | `ed1658b45b46d15a5e4d9335f5a920e8db4952010c2e2a153bc89dbf3764d9f9` |
| `raw/qcew/2026-12-31/qcew_2023_qtrly_by_industry_10_total_all_industries.csv.gz` | 2026-12-31 | `355797cb2bb13bda4fd6cd4844a468ec39ede80ba10191dc0c4f34872735d0ae` |
| `raw/qcew/2026-12-31/qcew_2024_qtrly_by_industry_10_total_all_industries.csv.gz` | 2026-12-31 | `2f0a7021e6106e33c019433355f1645d954f3a41801ff18239c1caf639bcb9ef` |
| `raw/qcew/2026-12-31/qcew_2025_qtrly_by_industry_10_total_all_industries.csv.gz` | 2026-12-31 | `82e54b966308a33388a40c4ead5b734951048a6e5fdcf85fcfabc6084e8573b1` |
| `raw/qcew/2026-12-31/qcew_extraction_provenance.csv` | 2026-12-31 | `8c794b8e7da76c0d3bddc8325eec1a96748d3347c27c9e482780665f6d50910c` |
| `raw/alfred/2026-12-31/SHA256SUMS.txt` (lists all 2,244 files) | 2026-12-31 | `780ce2d0567874a190f8dbe89c7ef3319df7774931a1916604466954fe58a6c4` |
| `raw/bed_archive/2026-12-31/SHA256SUMS.txt` (lists all 72 files) | 2026-12-31 | `98a2bcb9a33deab66ee38885b8b467cf348d38ed9851ed7935f596ebf68fcd61` |

The raw files are not committed: BED alone is 253 MB, and the agencies host the files publicly. A freshly downloaded file that matches these checksums is the same vintage.
