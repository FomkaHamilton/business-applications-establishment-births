# Pre-Analysis Plan: Addendum 6, Analyses Responding to the Pre-Submission Audit

**Approved by the author on 2026-12-31 and committed and pushed the same day, before any analysis below was run, except those listed under "Already seen".** Drafted 2026-12-29. The original plan and Addenda 1–5 are unchanged.

## Why this addendum exists, and its status

A five-part audit of draft v2 (2026-12-29; research log) found the data, code and reported numbers sound, but a referee-style review raised design and inference concerns:

1. the over-time ("episodic") pattern rests largely on one quarter (2021Q2) and may be a base effect of year-over-year targets;
2. the benchmark is weak (no better than a no-change forecast), omits timely indicators a forecaster would have, and the leads h = 0–4 are lags of the predictor at a common forecast origin, not forecast horizons;
3. the headline p-values use the more liberal of the methods reported; the pooled panel test the plan named (§6, Qu, Timmermann and Zhu 2024) and the Model Confidence Set (§6) were not run;
4. the paper overstates how much of the later analysis was specified before it was run;
5. the narrower application series and Census's projections may embed later information (retroactive definitions; revisions);
6. the state-versus-national result is the most robust finding but was tested only in a simple form.

The author decided on 2026-12-29 to address all of these before submission.

**Status of these analyses.** Items B1 and B2 complete inference the plan pre-specified (§6) but did not carry out; they are reported as completions of the pre-specified design, like Addendum 5 item A. Everything else is **not pre-specified**: it was chosen after the main, over-time, Addendum 5 and audit results were known. The pre-registered results of the plan and Addenda 1–4 remain the paper's primary results and are not changed. **To limit the freedom this creates, the readings in "Decision rules" below are fixed now, before any of the new analyses is run, and the paper's conclusions follow them whatever the results show.**

### Already seen

Computed during the 2026-12-29 audit (recorded in the research log), and therefore not blind:

- **Independent rebuild:** the headline results; the h = 3 test-window gain with Tennessee dropped (−0.16%), and its range when any one state (−0.16% to +2.33%) or any one quarter (−0.30% to +3.62%) is left out; the share of benchmark squared error from the top 5% of observations (50%); a three-quarter-ahead design at a single predictor (2010–19 +0.09%, 2023–25 +5.11%); sensitivity of the benchmark and of the h = 3 gain to the autoregressive order (1–4); Newey–West tests on quarterly means.
- **Referee review:** quarterly contributions to the cumulative gain (2021Q2 ≈ 82% of the 2010–25 net h = 3 gain; 2022's loss concentrated in 2022Q2); the benchmark's squared bias (≈ 19% of its MSE in 2023–25, ≈ 10% in 2010–19); the share of benchmark MSE from the cross-state mean error (≈ 20% in 2010–19, 23% in 2023–25, 60% in 2020–21); a relative-error comparison of state and national applications (2010–19, h = 0: −1.0% and +0.4%).
- **Code review:** machine-learning models re-tuned with labels through 2022Q2 (elastic net gain +1.45%, bootstrap p = 0.057).
- **Data check:** revisions between the 14 October and 11 December 2026 BFS files; the Oregon and Washington application surge (ranks 1–2 of 51 in 2024Q4–2025Q2).

## Common definitions (apply unless an item says otherwise)

- **Data:** the committed processed files (BFS retrieved 14 October 2026; BED retrieved 14 October 2026), as in the paper.
- **Procedure:** pooled OLS, expanding window, refit each quarter; a model for target quarter t is trained on rows whose target quarter is t − 3 or earlier; state and quarter-of-year indicators; benchmark own lags 3–5 of the year-over-year (YoY) log change of NSA births. Applications enter as the YoY log change of NSA quarterly sums (all three months required).
- **Evaluation periods:** 2010–19 (40 quarters), 2020–21 (8), 2022 (4, descriptive only), 2023–25 (12), and the plan's own post-pandemic grouping 2022–25 (16; Addendum 1).
- **Loss:** squared error (primary) and absolute error (secondary). Gains are % of the comparison model's MSE or MAE.
- **Standard inference set** for any comparison of two forecasts:
  - (i) as in the paper: Clark–West (nested) or Diebold–Mariano-type (non-nested) tests with two-way clustering by state and quarter, and the wild cluster bootstrap by quarter (Webb weights, null imposed, 9,999 draws);
  - (ii) the **pooled panel test** of Qu, Timmermann and Zhu (2024, Section 2.1): the same loss differential (squared-error, or the Clark–West adjusted differential for nested comparisons) averaged across the 51 states in each quarter, giving one value per quarter, R_t, and a t-statistic for its mean. QTZ use a Newey–West variance and normal critical values, which are unreliable with 12–40 quarters, so the long-run variance and critical values follow the small-sample recommendations for Diebold–Mariano tests:
    - **primary:** Bartlett-kernel (Newey–West) variance with bandwidth M = ⌊T^(1/2)⌋ and fixed-b critical values from the Kiefer–Vogelsang (2005) polynomial q(b) = α0 + α1·b + α2·b² + α3·b³, b = M/T, with α = (1.6449, 2.1859, 0.3142, −0.3427) for one-sided 5% tests and (1.9600, 2.9694, 0.4160, −0.5324) for two-sided 5% tests (Coroneo and Iacone 2020, pp. 395–397). these polynomials give the 5% decisions; p-values are obtained by simulating the fixed-b limiting distribution of the Bartlett-kernel t-statistic (Kiefer and Vogelsang 2005) at the same b, with 100,000 draws of a discretized Brownian motion (2,000 steps) and a fixed seed, and the simulated 5% critical values are checked against the polynomial;
    - **alongside:** equal-weighted cosine (EWC) variance with ν = ⌊0.4·T^(2/3)⌋ cosine terms and a t_ν reference (Lazarus, Lewis, Stock and Watson 2018, eqs. 4 and 10), and the QTZ original (Newey–West, maximum lag ⌊T^(1/3)⌋, normal reference).
    - For T = 12 this gives M = 3 (two-sided 5% critical value ≈ 2.72) and ν = 2; for T = 40, M = 6 and ν = 4.
  - Periods with fewer than 8 quarters get no p-values.
- **Conservative reading:** a comparison is described in the paper as statistically significant only if p < 0.05 under both (i)'s wild bootstrap and (ii)'s primary (fixed-b) test. Otherwise both p-values are reported and the result is described as not significant.

## B. Completing the pre-specified inference

1. **Pooled panel tests (plan §6).** Inference set (ii) for every comparison in Table 1 and Appendix Table A1 (benchmark against applications at leads 0–4, the machine-learning models and the combination; and against the no-change forecast), in the test window; and for the regression models of the over-time run in each period with at least 8 quarters. Holm adjustment across the four primary comparisons, as in the plan.
2. **Model Confidence Set (plan §6).** Hansen, Lunde and Nason (2011), using the implementation in the Python `arch` package (`arch.bootstrap.MCS`, method "R"; the package version is pinned in requirements-lock.txt when installed), at the 90% level, on the quarterly cross-state average squared-error loss. Model set: the no-change forecast, the benchmark, applications at leads 0–4, elastic net, random forest, gradient boosting, the combination. Test window, and separately 2010–19. Stationary bootstrap, mean block length 3, 10,000 draws, fixed seed. With 12 quarters the test-window set is expected to be wide; it is reported as is.
3. **Small periods.** For 2020–21, report only the t(G − 1) and pooled-test p-values (already computed for Addendum 5 item D where available).

## C. Is the over-time pattern robust?

1. **Quarter-level decomposition.** For all applications and the three narrower series at leads 0 and 3, and Census's projections at lead 0: each quarter's cross-state mean loss differential, its share of the period's net gain, and leave-one-quarter-out and leave-one-state-out ranges of every period gain. Descriptive.
2. **Fluctuation test** (Giacomini and Rossi 2010, Proposition 1) on the quarterly cross-state mean squared-error differential, 2010Q1–2025Q4 (P = 64 quarters), for all applications at leads 0 and 3, high-propensity applications at leads 0 and 3, and Census's projections at lead 0. Centred rolling window of m = 20 quarters (μ = m/P ≈ 0.31); the standardizing variance is a Newey–West estimate over the full 64 quarters with 3 lags (the overlap of year-over-year targets). Two-sided test at 5%, critical value 3.012 (their Table 1, μ = 0.3; slightly conservative for μ = 0.31). Values from the final working-paper version (August 2008), to be checked against the published table if it becomes accessible. Each test is reported at 5%. For multiplicity across the five tests, the test is also run against a Bonferroni critical value (two-sided level 0.01), obtained by simulating the limiting process in their eq. (3) (100,000 draws, fixed seed); the simulation must reproduce the tabulated 5% value at μ = 0.3 to within 0.02, as a check.
3. **Targets without the 2020 base effect.** The over-time run (benchmark; all applications and high-propensity applications at leads 0 and 3) repeated with:
   - (a) the quarter-on-quarter log change of seasonally adjusted births, with predictors the quarter-on-quarter log change of seasonally adjusted applications; own lags 3–6; state indicators, no quarter indicators. Carries the plan's caveat (§4) that seasonal adjustment uses later data;
   - (b) the eight-quarter (two-year) log change of NSA births and applications, own lags 3–5 of the eight-quarter change, with state and quarter indicators.
4. **Data-quality exclusions** (evaluation sample only; models unchanged): (a) drop Tennessee; (b) drop Oregon and Washington; (c) drop the target quarters 2025Q1 and 2025Q4, whose application data Census flags for IRS outages. Test window and each period, all applications at leads 0–4.
5. **A second episode: 2008–2009.** The over-time run extended back to target quarters 2008Q3–2009Q4. The first complete training row is 2006Q4, so 2008Q3 is the earliest target with five quarters (255 state-quarters) of training data. Benchmark and all four application series at leads 0 and 3. Reported as its own period; with six quarters it is descriptive only (no p-values), and its training samples are small, which the paper states.

## D. Benchmarks, information set and horizons

1. **Benchmark suite.** Each fitted with the common procedure unless noted:
   - (a) no-change (zero YoY change);
   - (b) the benchmark without state indicators;
   - (c) the benchmark on a rolling 20-quarter window;
   - (d) the benchmark trained excluding target quarters 2020–2022 (as in Addendum 3);
   - (e) the benchmark with autoregressive order chosen by BIC at each origin among 1–4 (own lags starting at 3);
   - (f) a two-step benchmark: an autoregression for the national births YoY (national BED total, own lags 3–5, quarter indicators) plus the benchmark estimated on state deviations from national births growth.

   All applications at leads 0 and 3, and national applications at leads 0 and 3, are added to each. **The strongest simple benchmark** is the one among (a)–(f) with the lowest MSE over 2010–19; it is fixed before the 2023–25 results of this item are examined, and the paper's test-window statement about applications is made against it as well as against the original benchmark.
2. **Timely indicators** (feasibility established 2026-12-29 from BLS release calendars; no relationship with births was examined). Two state-level predictors a forecaster has at the forecast date (about two weeks after quarter t ends):
   - **CES payroll employment:** total private, NSA (BLS series SMU{ss}000000500000001), the average of months 1 and 2 of quarter t (month 3 is published 15–28 days after month end, so it is not available), as the YoY log change of that two-month average;
   - **QCEW establishments:** private-sector establishment count (ownership code 5), for the most recent quarter whose QCEW release date is on or before the forecast date (quarter t − 2 in almost all quarters; t − 3 where the BLS release calendar shows a later release, e.g. the 2010Q3 forecast), as the YoY log change. Release dates from the BLS QCEW release calendar (news-release dates before 2017Q4).

   Both are used at their current (final) values, like BFS and BED; CES benchmark revisions and QCEW revisions are stated as a limitation (state CES vintages exist only from 2014 and QCEW vintages only for all ownerships from 2017, so no real-time version is attempted). The **rich benchmark** is the strongest simple benchmark (D1) plus both indicators; all applications and high-propensity applications at leads 0 and 3 are added to it. Every model containing these indicators is estimated over 2010–2025 with the common procedure; the indicators enter at the same training lag as the other regressors.
3. **True horizons.** Forecasts made at the end of quarter t for targets t + k, k = 1, 2, 3, using only information available then (BED through t − 3; BFS through t): own lags k + 3 to k + 5 of the target, applications for quarter t (the latest), training labels with target quarter t − 3 or earlier. Benchmark and all applications, and high-propensity applications; by period.
4. **Joint lags.** All applications at leads 0–4 entered jointly (one model) against the benchmark.

## E. Data vintages

1. **Current BFS vintage.** The headline results (Table 1's applications rows; Table 2 for all applications and high-propensity applications at leads 0 and 3) re-run on the BFS file retrieved on 29 December 2026, after Census's annual update of 12 November 2026. BED unchanged.
2. **Real-time BFS vintages.** State-level BFS vintages are on ALFRED (St. Louis Fed, release 443): quarterly series from the first BFS release (February 2018) to January 2021, monthly series from February 2021. Vintage dates before 2019Q2 are unreliable and early releases came months after quarter end, so real-time forecasts are possible from target quarter 2019Q2.
   - **Rule:** for each target quarter t from 2019Q2 to 2025Q4, the BFS data used (for training and for the forecast) are those in the **first ALFRED vintage that contains all three months of quarter t**, NSA. This is what Census first published for that quarter. For 2025Q3 this is the 12 December 2025 vintage (September 2025 data were delayed by the federal funding lapse). BED stays at final values (no state-level BED vintages exist).
   - **Series:** all applications (primary) and applications with planned wages, at leads 0 and 3. High-propensity and corporate applications are reported as a separate tier, because their definitions changed twice within the vintages (November 2021; February 2026) and the vintages before 2026-02-11 still include internet-sales applications.
   - **Comparison:** each real-time model against the benchmark, and against the same model on final-vintage BFS over the same target quarters, for 2023–25 (with inference) and 2019Q2–2022Q4 (descriptive). The difference between real-time and final-vintage gains measures the effect of BFS revisions.
3. **National BED revisions (descriptive).** First-published national seasonally adjusted establishment births, from the archived BED news releases (from May 2009, when births were first tabulated), compared with current values: mean and maximum absolute revision of the YoY change, by year. No forecasts; it gauges how large BED revisions are.

## F. State versus national information

1. **Nested test.** The benchmark plus national application growth, compared with the same model plus the state's deviation from national application growth (state YoY minus national YoY, where national is the YoY change of the U.S. total). Clark–West, inference set; leads 0 and 3; by period.
2. **Relative errors.** Forecasts and actual values each demeaned by their cross-state mean in each quarter; MSE of these relative errors for the benchmark, the state-applications model, the national-applications model and the model in F1. Tests whether applications help rank states.
3. **Two-step forecast.** Benchmark D1(f) plus national applications in its national equation, compared with the pooled state-applications model and with D1(f).
4. **Heterogeneous slopes.** The state-applications model with state-specific slopes on applications, estimated as a linear mixed model (random slope by state; other terms as in the common procedure) at each origin. Leads 0 and 3; by period.
5. **Error decomposition.** The share of the benchmark's MSE due to the cross-state mean error, by period. Descriptive.

## G. Implementation fixes (not analyses)

From the code review; none changes a reported number (to be confirmed by a full re-run):

- the two-way variance falls back to the larger one-way variance when it is not positive; confidence intervals and detectable effects are set to missing for flagged rows;
- Holm adjustment drops missing p-values instead of counting them;
- the frozen-file guards compare the full file;
- the 2022–25 versus 2010–19 regression uses a gap-aware Newey–West variance (reported alongside the original).

The machine-learning tuning sensitivity (labels through 2022Q2) is reported as a sensitivity row in Appendix Table A1.

## Decision rules (fixed before any analysis above is run)

- **R1. Test-window result.** The paper states that applications did not improve test-window forecasts if, for all applications at leads 0 and 3, the conservative reading finds no significant gain against both the original benchmark and the strongest simple benchmark (D1). It states the minimum detectable gain alongside, and says explicitly whether that exceeds the pre-2020 gains.
- **R2. "Episodic".** The paper uses the word "episodic", or says gains occur when business formation swings sharply, only if:
  - (a) the Fluctuation test (C2) rejects constant relative performance for all applications at lead 0 or 3, and
  - (b) under at least one of the alternative targets (C3), the 2020–21 gain of all applications at lead 0 or 3 is positive and larger than its 2010–19 gain, and
  - (c) the 2008–09 period (C5) shows a positive gain at lead 0 or 3.

  If (a) and (b) hold but (c) does not, the paper describes a single episode (the 2020–21 recovery). If (a) or (b) fails, it says the over-time variation is concentrated in a few quarters and is consistent with a base effect of year-over-year targets.
- **R3. Real horizons.** If applications show a significant gain (conservative reading) at a true horizon (D3) in 2010–19 or 2023–25, the paper reports it in the main text, whatever the lead-based results show.
- **R4. "The information is national".** Retained if, in F1, the state deviation is not significant (conservative reading) given national growth, in both 2010–19 and 2023–25, and the state-applications model does not beat the national model on relative errors (F2). Otherwise the paper says what the state component adds.
- **R5. Data-quality and vintage checks** (C4, E1, E2): if any of them changes the sign of a gain the paper reports in its abstract, the abstract reports the change.

## Reporting commitments

- Every result from items B–F is reported in the paper or its online appendix, whatever it shows.
- B1–B2 are labeled completions of pre-specified inference; all other items are labeled not pre-specified.
- The paper lists, in its deviations section, everything under "Already seen" in Addenda 5 and 6.
- The paper states that BFS was first released in February 2018 (as an experimental product; standard since December 2021), so forecasts for 2010–2017 use application data that were published later, and that the BFS file used (14 October 2026) already excludes internet-sales applications from HBA and CBA back to 2004 (applied 11 February 2026).
- If any item cannot be implemented as written, the deviation is recorded in a dated note at the end of this file and in the paper.

## Deviations and implementation notes (dated)

**2026-12-31** (recorded as the items were run; none was chosen by looking at a result it affects):

1. **Fixed-b critical values (Common definitions).** At the bandwidths used, the simulated 5% critical values of the fixed-b limit lie 0.01–0.04 below the Kiefer–Vogelsang polynomial (checked with five seeds and an independent Brownian-bridge computation; the gap is the polynomial's fitting error). As written, the polynomial gives the 5% decision and the simulation the p-value; where they could disagree, a result is called significant only if both reject (`outputs/tables/a6_B_fixedb_check.csv`).
2. **B1, Holm family.** The plan's primary comparisons (benchmark against all applications at h = 0 and h = 3, and against the best machine-learning model "at h = 0 and h = 3") contain three distinct forecasts, not four: the machine-learning models use leads 0–4 jointly, so their h = 0 and h = 3 versions are the same forecast. Holm is applied over these three, as in the paper.
3. **B2, Model Confidence Set for 2010–19.** The machine-learning models and the combination cannot be included: they exist only for the test window, and their tuning used labels through 2022, so forecasts for 2010–19 would need a new tuning design that neither the plan nor this addendum specifies. The 2010–19 set contains the no-change forecast, the benchmark and applications at leads 0–4.
4. **C2, Bonferroni critical value.** The required check failed: simulating the limiting process at μ = 0.3 gives 3.09 (12,800 steps, 100,000 draws), not the tabulated 3.012 (tolerance 0.02). An independent check shows the simulated value rises with the grid's fineness and matches 3.012 at about 200–250 steps, so the table appears to reflect a coarse discretization. As specified, the simulated Bonferroni value is not used. No test is affected: the largest statistic among the five tests is 2.35, below every candidate critical value.
5. **Clark–West only for nested comparisons.** Following the common definitions, random forest, gradient boosting and the combination (not nested in the benchmark) are compared on squared and absolute error only.
6. **Reading of "significant".** For two-sided tests the conservative reading can flag a significant loss; the tables carry `significant_gain` and `significant_loss` separately, and "significant gain" in the paper means a positive gain that passes the conservative reading.
7. **D1 and F3, where applications enter the two-step benchmark (f).** The addendum does not say. Fixed in writing before any model with applications was run: national applications enter the national equation; state applications enter as national applications in the national equation plus the state deviation (state minus national) in the deviation equation; the same split is used for the D2 indicators. Because application data start in 2004, the national equation with applications trains on rows from 2005–06, while (f) trains from 1995Q3. The comparison of (f) with (f) plus applications therefore also compares training samples, and the Clark–West test is then an encompassing test rather than a clean nested test; the paper reports alongside it the comparison with (f) re-estimated on the same national rows.
8. **R3 uses the Clark–West test** for these nested comparisons, as the common definitions prescribe; squared- and absolute-error results are reported alongside.
9. **The rich benchmark (D2)** is not an input to decision rule R1, which names the original benchmark and the strongest simple benchmark only; its results are reported as context.
10. **E2, vintage for applications with planned wages in 2025Q3.** The rule (first vintage containing quarter t for every state) gives 12 December 2025 for all applications, high-propensity and corporate applications, as the addendum says, but 14 January 2026 for applications with planned wages: ALFRED has no 12 December 2025 vintage of Alaska's series. The rule is applied as written. The quarterly ALFRED series used for target quarters 2019Q2–2020Q4 are not exact sums of the monthly series that replaced them (state-quarter YoY values differ by 0.019 on average), so the real-time versus final comparison for 2019Q2–2020Q4 partly reflects that change of series; it is descriptive only.
