<!--
DRAFT v2, 2026-11-09. Revision of draft v1 after the pre-submission audit
(research_log.md, 2026-11-04) and the analyses of pre-analysis plan
Addendum 5: reframed around applications as an episodic indicator; adds the
no-change comparison and mean absolute error, the 2022 split, tests of
change, inference checks, Census's projected business formations, and the
state-versus-national comparison; RQ4 moved to Appendix B; machine learning
moved to the robustness section; Section 8 shortened.
Not yet reviewed by the author.
Free Format applies at first submission (any consistent reference style; APA at
acceptance). Every number below comes from a committed output table or figure;
sources are listed in the "Source" notes under each table and figure. Text in
square brackets needs the author's input or confirmation before submission.
Word version: python manuscript/build_docx.py (requirements-manuscript.txt).
-->

# When Do Business Applications Help Forecast New Establishments? Evidence from U.S. States, 2010–2025

**Running title:** Applications and Establishment Births

**Thomas Hamilton**, Independent Researcher, Phoenix, Arizona, USA\
Correspondence: hamiltontja@gmail.com; ORCID: https://orcid.org/0009-0003-4603-3481

**Acknowledgments.** The author used Claude (Anthropic; models Claude Opus 5.5, Claude Sonnet 5 and Claude Fable 5.1, accessed through the Claude Code tool in October and November 2026) to draft and edit the manuscript text. [Confirm after your rewrite and adjust the description, for example: "to produce first drafts of the manuscript, which the author rewrote."] The author reviewed and revised all text and takes full responsibility for the content. The use of the same tool in the research itself is described in Section 4.

**Data availability statement.** The code, processed data and outputs that support the findings of this study are openly available in Zenodo at https://doi.org/[DOI to be added] and on GitHub at https://github.com/FomkaHamilton/business-applications-establishment-births. The raw data are publicly available from the U.S. Census Bureau (Business Formation Statistics; Business Dynamics Statistics) and the U.S. Bureau of Labor Statistics (Business Employment Dynamics); retrieval dates and checksums are listed in the repository's data manifest.

**Funding statement.** The author received no funding for this research.

**Conflict of interest disclosure.** The author declares no conflicts of interest.

**Ethics approval statement.** Not applicable: the study uses publicly available, aggregate government statistics and involves no human participants.

**Permission to reproduce material from other sources.** Not applicable.

<!-- pagebreak -->

## Abstract

New business applications are published within weeks of being filed, whereas counts of new establishments arrive about seven months after each quarter ends. I test whether state-level applications from the Census Bureau's Business Formation Statistics improve pseudo-real-time, out-of-sample forecasts of establishment births in the BLS Business Employment Dynamics for the 50 states and the District of Columbia. In a held-out 2023–2025 window they do not. No application series or lead detectably improves on an autoregressive benchmark, machine-learning models do no better, and naive pooled tests that treat 612 state-quarters as independent overstate the evidence. Over 2010–2025 the gains are episodic. Before 2020, applications carried statistically detectable information but improved accuracy only slightly; the narrower series that flag likely employers did better, as did Census's own projections of business formation, whose history may embed later information. In 2020–21 the gains were large. In 2022, when year-over-year changes were measured against the 2021 surge, applications made forecasts markedly worse, and since 2023 they have added nothing. Tests of change find a lasting deterioration relative to 2010–2019 only for corporate applications. In analyses added in revision, the information proves to be national: state application growth measured relative to the cross-state average adds nothing, and national application growth forecasts state births about as well as each state's own applications. The benchmark is itself a low bar, no more accurate than a no-change forecast. Pre-registered forecasts for 2026 test whether the pattern persists; in the first quarter published, applications again did not help.

**Keywords:** business formation; leading indicators; nowcasting; forecast evaluation; cross-sectional dependence; regional forecasting

**JEL codes:** C53, E32, L26, M13, R11

## 1. Introduction

The Bureau of Labor Statistics' Business Employment Dynamics (BED) data are the main source of state-level counts of new private establishments in the United States. They arrive slowly: a quarter's establishment births are published roughly seven months after the quarter ends. The Census Bureau's Business Formation Statistics (BFS) track applications for an Employer Identification Number, the paperwork new businesses file with the IRS, and are published monthly, about two weeks after each month ends. An application is an early, observable step toward a new business. If applications reliably precede establishment births, they offer a timely read on business formation months before the official count.

The evidence at the national level is encouraging. Asturias, Dinlersoz, Haltiwanger and Hutchinson (2023) document that growth in applications likely to become employers leads national employment growth. Asturias et al. (2024) show that adding these applications to a dynamic factor model improves twelve-month forecasts of nonfarm employment growth, especially in the years following the turning points of the Great Recession and the COVID-19 pandemic. At the state level, Bayard et al. (2018) show that projections built from application characteristics track the number of new employer businesses out of sample, and Decker and Haltiwanger (2023) estimate the elasticity of state establishment births with respect to likely-employer applications in state-by-quarter regressions.

No study I am aware of, however, systematically tests whether applications improve pseudo-real-time, out-of-sample forecasts of establishment births at the state level. That is where the timing gap matters most: BFS publishes state data monthly, while state BED counts arrive with the same seven-month delay as the national ones.

This paper provides that test. I build a quarterly panel of the 50 states and the District of Columbia from 2004 to 2025 and forecast year-over-year growth in establishment births with and without business applications. The design is pseudo-real-time: every forecast respects the publication lags of the data, although the values used are final-vintage, revised data. The 2023–2025 window was held out until the full evaluation design had been committed and played no role in specifying the models. Three implementation errors were corrected after the first test-window results had been seen, as listed at the end of the paper.

The results are less favorable to applications than the national evidence might suggest, and they clarify when applications help.

**No gain in the held-out window.** In the locked test window, applications do not detectably improve forecasts. The best specification, with applications leading births by three quarters, reduces mean squared error by 1.6% (95% CI −6.5% to +9.7%). Machine-learning models, tuned only on the pre-test period, do no better.

**Naive tests overstate significance.** A standard nested-model test that treats each state-quarter as independent gives p = 0.0003 for the three-quarter lead. Allowing for correlated errors across states within a quarter and within states over time raises it to 0.076 (0.067 by wild cluster bootstrap).

**The gains are episodic** (Section 6.3).

- **Before 2020,** applications carried statistically detectable information but improved accuracy only slightly.
- **In 2020–21,** when applications and establishment births both surged, the gains were large.
- **In 2022,** when year-over-year changes were measured against the 2021 surge, adding applications made forecasts substantially worse.
- **From 2023,** the gains are gone.

Tests of change, which compare each later period with 2010–2019, find a statistically significant lasting deterioration only for corporate applications. For the other series, the post-2022 performance is worse in point estimate but not distinguishable from the pre-2020 performance after adjustment for multiple testing.

**The narrower series help only before 2020** (Section 6.4). Two kinds of series predicted better than total applications before 2020: the narrower application series that Census constructs to flag likely employers, and Census's own projections of employer business formation, which are built from application characteristics. Since 2023, none of them helps.

**The information is national** (Section 6.5; added in revision). State application growth measured relative to the cross-state average carries no information about state births in any period. National application growth, identical for every state, forecasts state births about as well as each state's own applications. For forecasting state establishment births with these models, the state detail in the application data adds nothing detectable.

**The benchmark is a low bar.** The autoregressive model is no more accurate than a forecast of no change in squared error, and less accurate in absolute error (Section 6.1). Gains measured against it are therefore modest achievements.

Several features of the design limit the scope for specification search:

- **The plan was committed in advance.** The forecasting design, test window and primary comparisons were committed to the project repository, in dated version-control commits, before evaluation.
- **Each follow-up was specified before it was run.** Each follow-up analysis, including those added in revision, was listed in a dated addendum before it was run. The paper identifies the analyses that were chosen after earlier results had been seen.
- **Live forecasts provide a blind test.** Forecasts for 2026Q1–Q3 were committed before BLS published any 2026 establishment-birth data, so they test whether the pattern persists. In the first quarter published, applications again did not improve forecasts. A second set, from Census's projections, was registered for 2026Q2–Q3 (Section 8).
- **Everything is reproducible.** All code, processed data and outputs are available, and a fresh clone of the repository reproduces every table and figure with one command.

## 2. Related literature

**Business applications and business formation.** Bayard et al. (2018) construct the BFS from IRS Form SS-4 filings. They show that applications, especially those with characteristics associated with hiring, predict which applicants become employer businesses. Their model of each application's probability of becoming an employer underlies the projections of business formation that Census publishes for each state.

- **The 2020 surge:** Dinlersoz, Dunne, Haltiwanger and Penciakova (2021) compare business formation in the Great Recession and the COVID-19 recession. They document a 2020 surge in applications concentrated among those more likely to remain nonemployers.
- **Applications and official entry:** Decker and Haltiwanger (2022, 2023) relate the application surge to official establishment entry. Decker and Haltiwanger (2023) find that the industries and locations with the largest increases in applications also saw large increases in employer business entry. Decker and Haltiwanger (2022) report, from the Census Business Dynamics Statistics, that existing firms rather than new ones accounted for about 36% of annual establishment births in 2015–2019.
- **Local startup rates:** Dinlersoz et al. (2026) decompose local startup rates into the rate of applications and the rate at which applications become employers. That decomposition helps explain why the information in applications may differ across places.

**Leading indicators of business dynamics.** Asturias et al. (2023, 2024) provide the closest forecasting antecedent. Their setting is national and monthly, with nonfarm payroll employment as the outcome: the 2023 paper documents lead-lag correlations, and the 2024 paper adds forecasts from a dynamic factor model. Other related work:

- **Establishment births, in sample:** Haltiwanger (2022) is closer in outcome but estimated within sample. In national quarterly vector autoregressions over 2004–2019, increases in high-propensity applications are followed by significant increases in establishment births over the following four years.
- **The birth-death adjustment:** Grieves, Mance and Witt (2023) nowcast the birth-death adjustment in the BLS Current Employment Statistics survey without using applications. Decker (2026) notes that, in preliminary exploratory analysis, adding business applications slightly improves forecasts of that adjustment's actual values, although the applications enter with a negative coefficient.
- **The United Kingdom:** Galanakis and Savagar (2026) find that real-time company incorporations lead official business-demography statistics.
- **State-level forecasting:** Borup and Schütte (2022) show that internet search data improve out-of-sample forecasts of employment growth nationally and, using state-specific search data, in individual states. Their state-by-state evaluation offers a template for forecast comparisons across states.

**Econometric versus machine-learning forecasts.** Goulet Coulombe, Leroux, Stevanovic and Surprenant (2022) find that the gains from machine learning in macroeconomic forecasting come mainly from nonlinearity in uncertain periods, and Medeiros, Vasconcelos, Veiga and Zilberman (2021) find large gains from random forests in forecasting inflation. Here the panel is short and noisy, so flexible methods have little data to learn from.

**Forecast evaluation with panels.** Three tests frame the comparisons here:

- **Clark and West (2007):** comparing nested forecasting models calls for an adjustment. Under the null, the larger model estimates parameters whose true values are zero, which adds noise to its forecasts and biases a plain comparison of mean squared errors against it.
- **Diebold and Mariano (1995):** their test compares the accuracy of two forecasts taken as given, without reference to the models that produced them. Harvey, Leybourne and Newbold (1997) correct it for small samples.
- **Giacomini and White (2006):** they recast the comparison as one between forecasting methods, estimation included.

Recent work develops tests of equal predictive accuracy pooled across panel units under cross-sectional dependence (Akgun, Pirotte, Urga & Yang 2024; Qu, Timmermann & Zhu 2024). The evidence in this paper shows why that matters in practice: in a state panel, ignoring dependence across states turns a marginal result into an apparently overwhelming one.

## 3. Data

**Business applications.** I use monthly state-level BFS data from July 2004 to September 2026, not seasonally adjusted and aggregated to quarters. The primary series is all business applications (BA). Census defines three narrower series nested within it:

- **High-propensity applications (HBA)** have a high propensity of becoming employer businesses. They are identified from characteristics such as corporate form, planned wages, intent to hire and selected industries.
- **Applications with planned wages (WBA)** are high-propensity applications that report a first date for paying wages.
- **Corporate applications (CBA)** are high-propensity applications from corporations.

Two documented revisions matter here. In November 2021, Census redefined HBA for data from 2012 onward and rescaled earlier years. In February 2026, it removed internet-sales applications from HBA and CBA after a spike in such filings, citing their low rates of transition to employer businesses. The vintage used here incorporates both revisions.

**Projected business formations.** Census also publishes, for each state and month, the number of applications projected to become employer businesses within four quarters (PBF4Q), from a model of each application's probability of becoming an employer, estimated on application characteristics (Bayard et al. 2018). I use it, aggregated to quarters in the same way, as an alternative predictor in Section 6.4.

Census describes the projections as covering the months for which actual formations are not yet available. The file also contains projections for every earlier month back to 2004, including those for which actual formations have been published (through 2022). In those months the projections differ from the actual counts (at the median they are 14% lower), so they are model projections rather than actual values. Census's documentation does not say when the model behind them was estimated or whether past projections are revised, so the historical projections may use parameters estimated on later data. Their performance before 2020 may therefore overstate what they could have delivered in real time.

**Establishment births.** The outcome comes from the BLS Business Employment Dynamics: quarterly state-level counts of private-sector establishment births from 1992Q3 to 2025Q4, not seasonally adjusted. The target is the year-over-year log change. BED has no archive of historical vintages, so the analysis uses the vintage retrieved on 14 October 2026 throughout; Section 9 discusses the implications.

Figure 1 shows both series at the national level. Applications surged in 2020 and peaked in 2020Q3; establishment births peaked three quarters later, in 2021Q2.

![Figure 1](figures/fig1_national_applications_births.png)

**Figure 1.** National year-over-year change in business applications (a) and establishment births (b), 2005Q3–2025Q4, in log points (100 × the log change from the same quarter a year earlier), not seasonally adjusted. Shaded: the pandemic (2020–21) and the test window (2023–25). *Sources: Census Bureau, Business Formation Statistics; BLS, Business Employment Dynamics.*

**Seasonality.** Establishment births and applications, both not seasonally adjusted, show irregular spikes in the first quarter of the year:

- in the development window (2004–2022), 21% of state first-quarter observations of applications rise by more than 40% from the previous quarter, compared with 3% or less in other quarters;
- of the 38 state-quarters in which both series rise by more than 30% at once, 33 are first quarters.

Year-over-year differencing removes a stable seasonal pattern but not one whose size varies from year to year, so every model includes a quarter-of-year indicator. Section 6.6 shows that the results are unchanged when the official seasonally adjusted series are used instead.

*Sources: data/MANIFEST.md (retrieval dates, URLs, SHA-256 checksums); literature/phase3_findings.md; literature/rq2_findings.md §6.*

## 4. Forecasting design

**Target and benchmark.** The target is the year-over-year log change in state establishment births. The benchmark is a pooled panel regression of the target on its own lags at 3, 4 and 5 quarters, with state and quarter-of-year indicators. I also report a seasonal naive forecast, which predicts that each quarter's births equal those of the same quarter a year earlier; with a year-over-year target, it forecasts no change.

**Adding applications.** For lead h = 0, …, 4, the augmented model adds the year-over-year log change in applications h quarters before the target quarter, so the benchmark is nested in each augmented model. The primary leads, fixed in advance, are h = 0 (same quarter) and h = 3. The choice of h = 3 was motivated by exploratory correlations in the development period.

**Alternative predictors** (not pre-specified). In Sections 6.4 and 6.5, three alternatives replace state applications in exactly the same specification:

- Census's projected business formations for the state;
- national application growth, the U.S. total, the same for every state in a quarter;
- state application growth minus its average across the 51 states in the same quarter.

**Machine learning.** An elastic net, a random forest and gradient boosting receive the benchmark's own lags, all five application lags, and state and quarter indicators. Tuning parameters are chosen once, by forward-chaining cross-validation over whole quarters within the 2004–2022 development window, and then held fixed. The elastic net, the best of the three by validation error, is the primary machine-learning comparison. An equal-weight combination of the h = 3 regression and the elastic net is also evaluated. These models are reported as a robustness check (Section 6.6).

**Pseudo-real time.** BED births are published about seven months after the quarter ends, whereas applications appear within weeks. So when the forecast for quarter t is made, shortly after that quarter ends, the latest published quarter of births is t − 3. A forecast for quarter t is therefore estimated only on rows whose own target quarter is at least three quarters earlier (t − 3 or before), and it uses only lags of births at least three quarters old. Each model is re-estimated for every forecast quarter on an expanding window.

**Windows.** The development window runs to 2022Q4. The test window, 2023Q1–2025Q4, comprises 12 quarters × 51 states = 612 forecasts and was not used until the evaluation design had been committed. Section 6.3 extends the same procedure back to 2010. Those years are pseudo-out-of-sample, because they informed exploratory choices.

**Use of AI tools in the research.** The research was carried out with an AI assistant, Claude (Anthropic; models Claude Opus 5.5, Claude Sonnet 5 and Claude Fable 5.1, accessed through the Claude Code tool in October and November 2026).

- **What the assistant did:** it searched and screened the literature, wrote and ran the data-acquisition and analysis code, proposed follow-up analyses, and checked outputs against the committed results.
- **What the author did:** set the research question, approved the design and each follow-up analysis before it was run, and [reviewed the code and results; confirm after your review].
- **Verification:** every citation was checked against a publisher, registry or agency page, and a dated record of the assistant's contributions is kept in the project's research log.

## 5. Evaluation and inference

**Accuracy.** Accuracy is compared through the difference in squared forecast errors between the benchmark and a model, expressed as a percentage of the benchmark's mean squared error (MSE); positive values mean the model is more accurate. Mean absolute error (MAE), the other loss in the planned estimand, is reported alongside.

**Two questions.** I keep two related questions separate:

- **Does adding applications carry predictive information?** For nested comparisons, this is assessed with the Clark–West (2007) adjusted statistic, tested one-sided.
- **Did adding applications actually make forecasts more accurate in this sample?** This is assessed with the unadjusted difference, tested two-sided, which treats the forecasts as given in the manner of Diebold and Mariano (1995).

The answer to the first can be yes while the answer to the second is no, because estimating additional parameters adds noise.

**Dependence.** The 612 state-quarters are not independent. A national shock moves forecast errors in all states in the same quarter, and each state's errors are correlated over time. I therefore report:

- standard errors that assume independence;
- standard errors clustered by state, and by quarter;
- standard errors two-way clustered by state and quarter (Cameron, Gelbach & Miller 2011).

With only 12 quarters, conventional clustered standard errors can be too small (Cameron, Gelbach & Miller 2008). I therefore also report a wild cluster bootstrap by quarter, with Webb (2023) six-point weights and 9,999 draws. As specified in advance, where the bootstrap interval is materially wider than the two-way clustered one, the bootstrap interval is reported. In some comparisons with the no-change forecast, the two-way clustered variance is smaller than either one-way clustered variance, because the loss differential is negatively correlated within states. The two-way estimate is then unreliable, and the bootstrap is reported instead; no comparison with the benchmark is affected.

**Multiple testing.** The three primary comparisons (applications at h = 0 and h = 3, and the best machine-learning model) are adjusted for multiple testing with Holm's (1979) procedure.

**Analyses added in revision.** These were listed in a dated addendum before they were run (Addendum 5) and are labeled "not pre-specified" where they appear.

- **Tests of change.** To test whether performance changed over time, I average the loss differential across states in each quarter and express it as a percentage of the benchmark's 2010–2019 MSE. I then regress the 64 quarterly values for 2010–2025 on indicators for 2020–21, 2022 and 2023–25.
  - **Standard errors:** Newey and West (1987), with three lags, because year-over-year targets overlap for up to three quarters.
  - **Multiple testing:** each contrast is Holm-adjusted across the 20 combinations of application series and lead.
  - **The criterion:** a lasting change is claimed only where the 2023–25 contrast is significant at the 5% level after adjustment.
- **Two small-sample checks:**
  - clustered tests with a t distribution with G − 1 degrees of freedom, where G is the number of quarters;
  - Diebold–Mariano and Clark–West tests on the cross-state average loss differential, one observation per quarter, with Newey–West standard errors and the small-sample correction of Harvey, Leybourne and Newbold (1997).

**Replaced methods.** Two inference methods named in the pre-analysis plan were replaced by standard alternatives, because no reference implementation was available to build on safely:

- Holm adjustment replaces the model confidence set of Hansen, Lunde and Nason (2011);
- the clustered and bootstrap tests above replace the panel tests of Qu, Timmermann and Zhu (2024) and Akgun et al. (2024).

All departures from the plan are listed at the end of the paper.

## 6. Results

### 6.1 The locked test window, 2023–2025

**Table 1. Accuracy in the 2023–2025 test window (612 state-quarters)**

| Model | RMSE | MAE | Accuracy vs. benchmark (% of MSE) | 95% CI | Two-way p |
|---|---|---|---|---|---|
| Benchmark (own lags only) | 0.1798 | 0.1252 | — | — | — |
| No change (seasonal naive) | 0.1812 | 0.1170 | −1.6 | −17.4 to +14.2† | 0.92† |
| + applications, h = 0 | 0.1824 | 0.1274 | −3.0 | −8.1 to +2.2 | 0.26 |
| + applications, h = 1 | 0.1806 | 0.1265 | −0.9 | −8.4 to +6.5 | 0.81 |
| + applications, h = 2 | 0.1800 | 0.1250 | −0.2 | −8.2 to +7.8 | 0.96 |
| + applications, h = 3 | 0.1784 | 0.1262 | +1.6 | −6.5 to +9.7 | 0.70 |
| + applications, h = 4 | 0.1791 | 0.1259 | +0.8 | −6.1 to +7.6 | 0.82 |

*Notes: Accuracy is the reduction in mean squared error relative to the benchmark; positive values favor the model. MAE: mean absolute error. †Wild cluster bootstrap interval and p-value, reported where the bootstrap interval is materially wider than the two-way clustered interval, as specified in advance in Addendum 1 of the pre-analysis plan. Machine-learning models: Appendix Table A3. Sources: outputs/tables/phase5_model_performance.csv, phase5_comparisons.csv, phase5x_detectable_effects.csv, seasonal_naive_performance.csv, seasonal_naive_comparison.csv, a5_A_accuracy.csv.*

**No application model detectably improves on the benchmark** (Table 1; Figure 2b). The confidence intervals show what can be ruled out:

- same-quarter applications cannot have improved accuracy by more than about 2%;
- applications lagged three quarters cannot have improved it by more than about 10%;
- modest gains of a few percent cannot be excluded.

At 80% power, the minimum detectable improvement is 7–12%.

**The benchmark itself sets a low bar.**

- **Squared error:** the benchmark is not detectably more accurate than the forecast of no change (1.6% lower MSE; wild bootstrap p = 0.92).
- **Absolute error:** it is 7.0% less accurate (two-way p = 0.007; bootstrap p = 0.037). The same holds over 2010–2019, when its MSE was 0.5% higher than the no-change forecast's and its MAE 9.5% higher (p = 0.005).
- **The applications models:** each is 7–9% less accurate than the no-change forecast in absolute error in the test window. Adding applications does not change the absolute-error comparison with the benchmark (all differences within ±1.8%, p ≥ 0.51).

The benchmark was also more biased than the no-change forecast. It under-predicted births growth on average in 2010–2019 (mean error, actual minus forecast, +0.048, against +0.029) and over-predicted it in 2023–2025 (−0.078, against −0.048).

### 6.2 Naive versus dependence-robust inference

Figure 2 shows each point estimate with two intervals: one that treats the 612 state-quarters as independent, and one that allows for correlation across states within a quarter and within states over time. The p-values under every method are reported in Appendix Table A1.

![Figure 2](figures/fig2_test_window_intervals.png)

**Figure 2.** Test-window comparisons with the benchmark, 2023Q1–2025Q4 (612 state-quarters). Gray intervals treat every state-quarter as independent; black intervals are two-way clustered by state and quarter.

- **Panel (a):** Clark–West adjusted loss difference with 90% intervals, so that a black interval lying wholly above zero corresponds to rejection at the 5% level in the one-sided information test. The tree-based models (for which the adjustment is not meaningful; Section 6.6) and the combination are omitted, as in Appendix Table A1.
- **Panel (b):** reduction in mean squared error with 95% intervals; positive values favor the model.

†Robust interval from the wild cluster bootstrap by quarter, because it is materially wider than the two-way clustered interval for this model. *Source: outputs/tables/phase5_comparisons.csv.*

Taken at face value, the naive intervals indicate that applications carry significant information at every lead except the same quarter (Figure 2a). Most of that evidence comes from treating 51 states in the same quarter as independent.

- **Clustering by state alone** barely changes the picture.
- **Clustering by quarter, or in both dimensions,** does: the three-quarter-lead result becomes marginal (p = 0.076 two-way; p = 0.067 by wild bootstrap), and the others are not significant.
- **After Holm adjustment** across the three primary comparisons, the smallest p-value is 0.15 (0.14 by wild bootstrap).
- **Two further small-sample checks** (not pre-specified) point the same way. With a t(11) reference distribution, the two-way p-value for the three-quarter lead rises to 0.089. A test on the 12 quarterly cross-state averages, with Newey–West standard errors and the Harvey–Leybourne–Newbold correction, gives 0.19.

The same problem appears in the accuracy comparison, in the opposite direction. The naive interval for same-quarter applications lies wholly below zero (naive p = 0.03), which would suggest that applications made forecasts significantly worse; the robust interval does not (two-way p = 0.26; Figure 2b). The wild bootstrap and two-way clustered results agree closely, so the conclusion does not depend on the choice between them. With twelve quarters, the test window cannot distinguish a small gain from none.

### 6.3 Performance over time: an episodic pattern

To see whether the test-window result reflects a lasting property or a particular period, I extend the same procedure to forecast every quarter from 2010Q1. The 2023–2025 forecasts from this extended run are identical to those in Section 6.1.

Table 2 splits 2010–2025 into four periods. Addendum 1 of the plan grouped 2022 with 2023–2025. 2022 is shown separately here (not pre-specified) because its year-over-year changes are measured against the 2021 surge, so it is affected by the pandemic in a way that 2023–2025 is not.

**Table 2. Accuracy and information by period, all applications**

| Period | Lead | Accuracy vs. benchmark (%) | Two-way p (accuracy) | Information test, two-way p | States where model more accurate |
|---|---|---|---|---|---|
| 2010–2019 (40 quarters) | h = 0 | +2.6 | 0.19 | 0.0001 | 67% |
| | h = 1 | +3.8 | 0.15 | 0.0001 | 76% |
| | h = 3 | +0.8 | 0.23 | 0.004 | 65% |
| 2020–2021 (8 quarters) | h = 0 | +11.3 | 0.31 | 0.064 | 80% |
| | h = 1 | +20.1 | 0.22 | 0.046 | 90% |
| | h = 3 | +11.9 | 0.16 | 0.070 | 92% |
| 2022 (4 quarters) | h = 0 | −16.0 | — | — | 22% |
| | h = 1 | −12.8 | — | — | 43% |
| | h = 3 | −15.0 | — | — | 33% |
| 2023–2025 (12 quarters) | h = 0 | −3.0 | 0.26 | 0.48 | 41% |
| | h = 1 | −0.9 | 0.81 | 0.20 | 49% |
| | h = 3 | +1.6 | 0.70 | 0.076 | 57% |

*Notes: 2010–2022 is pseudo-out-of-sample. Inference within 2020–21 rests on 8 quarters; 2022 (4 quarters) is descriptive only. Sources: outputs/tables/a5_B_by_period.csv; the pre-specified grouping (2022–2025) is in phase5x_by_period.csv.*

The pattern is episodic (Table 2; Figure 3):

- **2010–2019:** applications carried statistically detectable information at leads of zero to three quarters under dependence-robust inference (at the four-quarter lead, p = 0.06). But the accuracy gains were small, about 1–4%, and positive in about two-thirds of states.
- **2020–2021:** the gains at those leads were large, 11–20%, and positive in 80–92% of states.
- **2022:** when both series' year-over-year changes were measured against the 2021 surge, adding applications made forecasts 13–16% less accurate at leads of zero to three quarters.
- **2023–2025:** the differences from the benchmark are small and statistically indistinguishable from zero in either direction.

At the three-quarter lead (Figure 3), four quarters, 2021Q2 to 2022Q1, contribute more than the entire net gain over the sixteen years.

![Figure 3](figures/fig3_cumulative_gain_ba_h3.png)

**Figure 3.** Cumulative accuracy gain from adding applications at a three-quarter lead, 2010Q1–2025Q4. Each quarter adds the reduction in squared error relative to the benchmark, averaged across states. The running total is expressed as a percentage of the benchmark's total squared error over the whole period, so the final value (3.0%) is the accuracy gain over 2010–2025 as a whole. A rising line means the model with applications beat the benchmark that quarter. Shaded: the pandemic (2020–21) and the test window (2023–25); the unshaded year between them is 2022. 2010–2022 is pseudo-out-of-sample. *Source: outputs/tables/rq2_predictions.csv.*

Is 2023–2025 different from 2010–2019, or simply a return to small gains? Table 3 reports tests of change (not pre-specified).

- **All applications:** on a common scale, the 2023–2025 performance is close to its 2010–2019 performance (+1.4 points at the three-quarter lead and −6.8 points at the same-quarter lead; Holm-adjusted p = 1.00 for both).
- **The narrower series:** at leads of zero and three quarters, the point estimates fall by 6–19 points.
- **After adjustment for the 20 tests,** only corporate applications show a statistically significant lasting deterioration. It appears at leads of zero and one quarter (−18.9 and −17.0 points; Holm-adjusted p < 0.001 and 0.011), and the Clark–West statistic gives the same result.
- **The 2020–21 and 2022 contrasts:** none is significant after adjustment, which mainly reflects how few quarters those periods contain.

**Table 3. Tests of change relative to 2010–2019 (not pre-specified)**

| Series | Lead | 2010–2019 gain | Change in 2020–21 | Change in 2022 | Change in 2023–25 |
|---|---|---|---|---|---|
| All applications | h = 0 | +2.6 | +37.2 (1.00) | −34.1 (0.42) | −6.8 (1.00) |
| | h = 3 | +0.8 | +40.9 (1.00) | −30.4 (1.00) | +1.4 (1.00) |
| High-propensity | h = 0 | +7.3 | +61.0 (1.00) | −47.6 (0.17) | −14.6 (0.61) |
| | h = 3 | +3.9 | +75.5 (1.00) | −51.0 (0.45) | −8.4 (1.00) |
| Planned wages | h = 0 | +5.3 | +63.9 (0.81) | −33.6 (0.52) | −11.5 (1.00) |
| | h = 3 | +4.5 | +56.2 (1.00) | −21.1 (1.00) | −9.0 (1.00) |
| Corporate | h = 0 | +4.6 | +52.0 (0.37) | −19.2 (0.17) | −18.9 (< 0.001) |
| | h = 3 | +1.8 | +20.5 (1.00) | −4.5 (1.00) | −6.1 (1.00) |
| Census projections | h = 0 | +5.9 | +70.1 (0.20) | −26.3 (0.24) | −13.1 (0.057) |
| | h = 3 | +2.5 | +39.5 (0.71) | −9.6 (0.58) | −5.4 (0.57) |

*Notes: Squared-error loss differential (benchmark minus model). The quarterly cross-state mean of the differential, 2010Q1–2025Q4 (64 quarters), is regressed on indicators for 2020–21, 2022 and 2023–25, all in percent of the 2010–2019 benchmark MSE. The first column is the constant, the 2010–2019 gain; the others are the coefficients on the indicators. Holm-adjusted p-values (Newey–West standard errors, 3 lags) in parentheses: adjusted across the 20 combinations of series and lead (leads 0–4) for the application series, and across the 5 leads for Census's projections. Because forecast errors were larger in 2020–2022, changes in these units are larger than the within-period percentages of Table 2. Source: outputs/tables/a5_C_change_tests.csv.*

### 6.4 Which series carries the signal?

Figure 4 repeats the cumulative comparison for each of the four application series and for Census's projected business formations, which enter in the same way (not pre-specified). Period averages are reported in Appendix Table A2.

![Figure 4](figures/fig4_cumulative_gain_by_series.png)

**Figure 4.** Cumulative accuracy gain by application series, and for Census's projected business formations (dashed; not pre-specified), constructed as in Figure 3, at the same-quarter (a) and three-quarter (b) leads. Shaded: the pandemic (2020–21) and the test window (2023–25). *Sources: outputs/tables/rq2_predictions.csv, a5_E_pbf_predictions.csv.*

**Before 2020, the narrower series were the better predictors.** In direct comparisons with the all-applications model, Holm-adjusted across 24 comparisons:

- high-propensity applications were 4.8% more accurate at the same-quarter lead (p < 0.001; more accurate in 96% of states);
- applications with planned wages were 3.7% more accurate at the three-quarter lead (p = 0.011).

The same-quarter advantage holds when the comparison is restricted to 2013–2019, after the 2012 break created by Census's November 2021 redefinition of the high-propensity series (+4.7% for both HBA and WBA, unadjusted p < 0.001).

**Census's projections did as well as the best of the narrower series.** Over 2010–2019:

- they improved accuracy by 5.9% at the same-quarter lead and 2.5% at the three-quarter lead;
- they carried information at every lead (Clark–West, Holm-adjusted p < 0.01 across ten tests);
- they beat the all-applications model by 3.3% at the same-quarter lead (p < 0.001).

Because the historical projections may use parameters estimated on later data (Section 3), this pre-2020 performance may overstate what they could have delivered in real time. The live test in Section 8 uses only projections made before the outcomes were known.

**From 2023, none of these series helps.** In 2023–2025, every narrower series and Census's projections were less accurate than the benchmark at both leads (by 2.0–10.2%), with no detectable information (smallest Clark–West p, 0.28). Corporate applications at the same-quarter lead made forecasts significantly worse (−10.2%, two-way p < 0.001; worse in 84% of states).

**The weights changed too.** Once the pandemic entered the estimation sample, the estimated weight on all applications at the three-quarter lead roughly doubled (Appendix Figure A1): it averaged 0.18 over 2010–2019 and peaked at 0.41 in 2022. Indexed to each series' own 2010–2019 average, the weight on all applications averaged 193 over 2022–2025, against 132 for applications with planned wages, 112 for high-propensity applications and 111 for corporate applications.

These results bear on the most natural explanation for the change. Dinlersoz et al. (2021) document that the 2020 surge was concentrated among applications more likely to remain nonemployers. If that compositional shift were the cause, filtering for employer intent should have preserved the signal. The point estimates say it did not, although the deterioration is statistically significant after adjustment only for corporate applications. Moreover, the weight on high-propensity applications barely changed while their forecasts deteriorated, so a pandemic-inflated weight cannot be the whole explanation either.

*Sources: outputs/tables/rq2_vs_BA_direct.csv, rq2_hba_definition_check.csv, rq2_coefficient_paths_h3.csv, a5_B_by_period.csv, a5_E_pbf_by_period.csv, a5_E_pbf_vs_ba.csv.*

### 6.5 State or national information? (not pre-specified)

If applications predict establishment births because they track business formation in each state, a state's own applications should carry information beyond the national total. I test this directly by replacing state application growth with two alternatives that enter in the same way (Table 4; Figure 5):

- **national application growth,** the U.S. total, identical for every state in a quarter;
- **state application growth minus its cross-state average** in the same quarter, which removes the common national component.

**Table 4. State versus national application growth: accuracy vs. benchmark (% of MSE)**

| Predictor | Lead | 2010–2019 | 2020–2021 | 2022 | 2023–2025 |
|---|---|---|---|---|---|
| State applications | h = 0 | +2.6 | +11.3 | −16.0 | −3.0 |
| | h = 3 | +0.8 | +11.9 | −15.0 | +1.6 |
| National applications | h = 0 | +4.0 | +6.0 | −24.4 | −1.3 |
| | h = 3 | +1.6 | +33.8 | −51.3 | +4.6 |
| State minus cross-state average | h = 0 | 0.0 | −0.1 | −0.2 | 0.0 |
| | h = 3 | −0.3 | −0.1 | −0.1 | 0.0 |

*Notes: Each model adds one predictor to the benchmark. 2022 is descriptive only. Sources: outputs/tables/a5_G1_state_vs_national.csv, a5_G1_predictions.csv.*

![Figure 5](figures/fig5_state_vs_national.png)

**Figure 5.** Cumulative accuracy gain, constructed as in Figure 3, from adding state application growth (solid black), national application growth (dashed), or state application growth minus its cross-state average in the same quarter (gray), at the same-quarter (a) and three-quarter (b) leads. Not pre-specified. Shaded: the pandemic (2020–21) and the test window (2023–25). *Source: outputs/tables/a5_G1_predictions.csv.*

**The state-specific component carries no information.** With applications measured relative to the cross-state average, forecasts are within 0.3% of the benchmark's in every period, at both leads. The information test is never significant (smallest Clark–West p: 0.26 two-way clustered, 0.10 by wild bootstrap).

**National application growth, by contrast, reproduces what state applications achieve.**

- **2010–2019:** it carried detectable information at both leads (Clark–West p < 0.001 at the same-quarter lead, 0.004 at the three-quarter lead). It improved accuracy at least as much as state applications: by 4.0% and 1.6%, against 2.6% and 0.8%.
- **Against state applications directly:** used in their place, it is never significantly less accurate. In 2023–2025 it is more accurate at the three-quarter lead, by 3.1% (p = 0.042; bootstrap p = 0.012).
- **Larger swings:** at the three-quarter lead it gained more than state applications in 2020–21 (33.8% against 11.9%) and lost more in 2022 (51.3% against 15.0%).

This matches a contrast reported by Decker and Haltiwanger (2023, appendix Table F4). In state-by-quarter regressions with state effects, the elasticity of establishment births with respect to high-propensity applications rises from 0.32 to 0.57 when 2020–2022 are added to the sample. With year-by-quarter time effects, which absorb national movements, it falls from 0.31 to 0.19. Their contrast and the results here both indicate that the comovement of applications and establishment births across states runs mainly through common national movements, especially around the pandemic.

For forecasting state establishment births with these models, the state detail in the application data adds nothing detectable to the national series.

### 6.6 Robustness and machine learning

**Table 5. Robustness, test window, applications lagged three quarters (h = 3)**

| Variant | Accuracy vs. benchmark (%) | Information test, p |
|---|---|---|
| Primary | +1.6 | 0.076 |
| Official seasonally adjusted series, no quarter indicator | +1.7 | 0.065 |
| Winsorized, scored against winsorized actuals | +0.0 | 0.117 |
| Winsorized, scored against raw actuals | +0.9 | 0.092 |
| Squared errors weighted by states' shares of births* | +1.9 | — |
| Scored against the BLS release of 28 October 2026* | +1.3 | — |
| t(11) reference distribution* | +1.6 | 0.089 |
| Quarterly averages, Newey–West with the HLN correction* | +1.6 | 0.19 |

*Notes: Information-test p-values are two-way clustered unless stated. Winsorizing clips at fixed 1st and 99th percentiles from the development window. The seasonally adjusted variant is not a valid real-time exercise, because seasonal factors are estimated with later data; it is reported only as a check. Weights are each state's average share of establishment births over 2004–2022. The October 2026 release revised 2025 births by 0.008 log points on average. \*Not pre-specified (Addendum 5). Sources: outputs/tables/phase5x_robustness_comparisons.csv, a5_D_inference_robustness.csv, a5_G2_weighted_loss.csv, a5_G3_bed_revision_check.csv.*

The results do not depend on any of the following (Table 5):

- the treatment of seasonality;
- a few extreme quarters;
- weighting states equally;
- the revision of 2025 births in the BLS release of 28 October 2026.

**Machine learning.** None of the three machine-learning models is detectably more accurate than the benchmark (Appendix Table A3; Figure 2).

- **The elastic net,** chosen in advance as the best by validation error, improves accuracy by 2.3% (95% CI −8.7% to +13.4%).
- **The random forest and gradient boosting** are less accurate on average. Both appear significant under the Clark–West statistic (two-way p = 0.014 and 0.001), but that adjustment credits the larger model for the dispersion between its forecasts and the benchmark's. That is appropriate for linear nested models and misleading for flexible nonlinear ones. Their accuracy comparisons show no gain, and even their Clark–West evidence weakens when tested on quarterly averages (p = 0.056 and 0.047).
- **The combination** of the three-quarter-lead regression and the elastic net improves accuracy by 3.0% (95% CI −6.2% to +12.1%).

## 7. Discussion

Four conclusions follow.

**First, business applications are an episodic indicator of state establishment births.**

- in normal years they add a little information, more for the series that screen for likely employers;
- during the 2020–21 surge they added a great deal;
- in 2022, when year-over-year comparisons ran against that surge, they misled;
- since 2023 they have not helped.

Applications are most useful when business formation moves sharply, and year-over-year comparisons against an unusual base period call for caution.

**Second, the information is national.** Applications help forecast state births through the common national movement that state applications share, not through differences across states. This qualifies the appeal of state-level application data for regional forecasting: at least with the pooled models used here, the national series serves about as well.

**Third, whether the relationship changed lastingly after 2020 cannot be settled with the data available.** The point estimates for 2023–2025 are below those for 2010–2019 for every narrower series and for Census's projections, but only corporate applications show a statistically significant deterioration after adjustment. If the deterioration is real, its cause is open. A shift in the composition of applications toward nonemployers is hard to reconcile with the narrower series faring no better. Two other broad explanations remain, and this paper tests neither:

- **A change in the application series themselves.** Applications may relate differently to eventual employer formation, for example because more applicants form businesses that open establishments with a longer or less predictable delay.
- **A change in the outcome.** Cao, Hyatt, Mukoyama and Sager (2026) document a growing divergence between BLS and Census counts of establishments. If the BLS establishment universe has changed in ways that do not track new-business formation, any indicator of business formation would lose predictive power for it.

**Fourth, forecast evaluation with state panels offers two practical lessons.**

- **The dependence structure is not a technicality.** A naive pooled test turned a marginal result into an apparently decisive one, and the effective sample size is closer to the number of quarters than to the number of state-quarters.
- **The benchmark matters.** An autoregressive benchmark constrained by a three-quarter publication lag is no more accurate than a forecast of no change, so a gain relative to it is a modest achievement.

## 8. Pre-registered tests with new data

The interpretation above was formed after the 2023–2025 results had been seen, and the test window is short. A clean test requires data that did not exist when the interpretation was formed, so I registered two sets of forecasts before their outcome data were published. Like all forecasts in this paper, they are made as if shortly after each target quarter ends, so they use births lagged at least three quarters even where later quarters had already been published.

**The first set (Addendum 3)** covers 2026Q1–Q3 for all 51 states: the benchmark and the applications models, each estimated on all data and excluding 2020–2022 (Figure 6).

- **How it was registered:** the forecasts were committed with the code that scores them (commit 7a36fe1, tag `prereg-live-forecasts-2026`; SHA-256 of the forecast file `8e0751c9…841fc`). They were pushed to GitHub at 14:28 UTC on 15 October 2026, thirteen days before BLS released the 2026Q1 establishment-birth data.
- **The evidence for their timing:** the repository was private at the time, so the evidence is GitHub's server-side push record (a copy is in the replication package), not an independent registry. A public record of the hashes was posted on [date] ([link]), after the 2026Q1 release but before the 2026Q2 release.
- **Two readings were registered:** H1, the paper's claim that applications still do not improve forecasts; and H2, the alternative that excluding the pandemic years from estimation improves the applications model.

**The second set (Addendum 5)** covers 2026Q2–Q3 and adds Census's projected business formations at leads of zero and three quarters. It tests H3: the projections do not improve on the benchmark.

- **How it was registered:** it was committed on 9 November 2026 (commit fca1d5a, tag `prereg-live-forecasts-pbf-2026q2q3`; SHA-256 `2fe32076…692a3f`) and pushed to GitHub at 04:12 UTC on 10 November 2026.
- **Information set:** it uses only data retrieved on 14 October 2026, and it reproduces the first set's benchmark forecasts.

![Figure 6](figures/fig6_live_forecasts_2026.png)

**Figure 6.** Pre-registered forecasts for 2026Q1–Q3 (first set), committed before BLS published any 2026 establishment-birth data. Each point is the average forecast across the 51 states, with equal weights as in the evaluation. Filled points: models estimated on all data. Hollow points: models estimated excluding 2020–2022. The dashed line marks the actual average change in 2026Q1, from the BLS release of 28 October 2026; 2026Q2 and 2026Q3 had not yet been published. The pre-registered test compares state-level squared errors, not these averages. *Sources: outputs/live_forecasts/live_forecasts_2026Q1-Q3.csv, actuals_2026-11-04.csv.*

**Results for 2026Q1.** Establishment births were essentially flat: across the 51 states, the average change from 2025Q1 was 0.8 log points, measured against BLS's revised 2025 figures as the pre-registered design specifies.

- **H1:** the quarter is consistent with the paper's claim. Adding applications made forecasts less accurate than the benchmark, by 6.7% of mean squared error at the three-quarter lead and 7.6% in the same quarter, and the applications model was more accurate in only 41% of states at either lead.
- **H2:** the quarter also supports the alternative reading as registered. Estimating without 2020–2022 made the applications models more accurate, by 7.3% and 6.9%, in 61% and 65% of states.
- **H2's gain was largely generic.** The benchmark estimated without 2020–2022 also improved, by 3.4%. Measured against it (a comparison that was not pre-registered), the applications models estimated without 2020–2022 were still less accurate, by 3.7% in the same quarter and 2.4% at the three-quarter lead.

One quarter is little evidence, and the 51 states share the same national conditions in any quarter, so these readings are descriptive rather than statistical tests. Before the release, I recorded that total applications had risen sharply through 2025 while high-propensity applications had barely risen (research log, 15 October 2026). The high 2026 forecasts of the models estimated on all data partly reflect that shift.

**Still to come.** BLS's 2026Q2 release is scheduled for 27 January 2027. Every further quarter will be reported for both sets, whatever it shows.

## 9. Limitations

Several limitations qualify these results.

- **Post hoc analyses.** The episodic interpretation, the 2022 split, the tests of change, the national-versus-state comparison and the analysis of Census's projections were all chosen after the main results had been seen. They were listed before they were run (Addendum 5), but they are not blind tests; only the live forecasts in Section 8 are.
- **Pseudo-out-of-sample years.** The 2010–2022 results are pseudo-out-of-sample, because those years informed exploratory choices.
- **Final-vintage data.** BED offers no archive of historical vintages, so the analysis uses final-vintage data. Real-time revisions could change the picture, especially around 2020–21, although re-scoring the test window against the October 2026 release, which revised 2025, changes little (Table 5).
- **Census's projections.** The historical projections are model values for months whose actual formations Census later observed, and the documentation does not say when the model behind them was estimated. Their pre-2020 performance may therefore overstate their real-time value; only the live test in Section 8 is free of this concern.
- **Short periods.** The test window and the pandemic period contain only 12 and 8 quarters, and 2022 only 4. Conclusions about those periods rest as much on point estimates and their consistency across states as on p-values.
- **The state-versus-national result is model-specific.** It concerns pooled linear models with a common weight on applications. Models with state-specific weights, which this short panel can estimate only imprecisely, were not tried.
- **Replaced methods.** Several planned methods were replaced by standard alternatives (Section 5 and the list of departures at the end of the paper).
- **Prediction only.** Nothing here identifies what caused the relationship to vary over time.

## 10. Conclusion

Business applications looked like a natural early indicator of state establishment births.

- **Before 2020** they were a modest one, and the narrower series that flag likely employers, together with Census's own projections, were better.
- **In 2020–21** they were a strong one.
- **In 2022** they misled.
- **Since 2023** they have not helped.

Throughout, the information they carry about state births is national rather than state-specific. Users of applications as a state-level signal should treat them as an episodic, national indicator: informative when business formation swings sharply, and of little value otherwise. The pre-registered forecasts for 2026 (Section 8) will show whether that description continues to hold.

---

## Pre-registration and deviations

The pre-analysis plan and its five addenda are in the repository. Each was committed before the analyses it governs; Addendum 3 was committed together with the forecasts it registers. Addendum 5 lists the analyses added in revision. Except for the comparison with the no-change forecast and the reporting of mean absolute error, which complete the pre-specified estimand, they are not pre-specified, and the paper labels them so.

The plan states that any departure from it will be disclosed in the paper. The departures are as follows.

1. **The seasonal naive benchmark** listed in the plan was omitted from the first implementation. It was added before submission, with its definition committed to the repository before it was evaluated, and is reported in Table 1. Because it has no parameters, adding it involved no specification choices.
2. **The plan distinguished an autoregressive distributed-lag model from a bridge equation** for monthly applications. Under the real-time convention used here, in which a quarter's applications are available shortly after it ends, the two specifications coincide.
3. **The model confidence set and the panel tests** of Qu, Timmermann and Zhu (2024) and Akgun et al. (2024) were replaced as described in Section 5.
4. **The Giacomini and White (2006) test,** named as a fallback where nesting is in doubt, was not implemented. Its asymptotic theory requires a finite, rolling estimation window, whereas the forecasts here use expanding windows. For the tree-based models only the unadjusted accuracy comparison is relied on (Section 6.6).
5. **The seasonality diagnostic** that motivated the quarter-of-year indicator was computed, before the plan was committed, on the full 2004–2025 sample, including the test window. It concerned the timing of quarter-to-quarter spikes rather than forecast accuracy. Restricted to the development window it gives the same result, and Section 3 reports the development-window figures.
6. **The plan described the leads h = 0–4 as forecast horizons** ("quarters ahead"). As implemented, every forecast is made at the same point, shortly after the target quarter ends, and h is the lag of the applications data relative to the target quarter; no multi-step-ahead forecasts were evaluated.
7. **The plan listed the best machine-learning model at h = 0 and at h = 3** as primary comparisons. As implemented, a single machine-learning comparison uses all five lags of applications, so the Holm family has three tests rather than four.
8. **Addendum 1 grouped 2022 with 2023–2025** in the analysis over time. The main text reports 2022 separately (Addendum 5), and the results for the pre-specified grouping are in the replication package.

Three errors in an earlier run of the main evaluation were found and corrected before the first draft:

- the machine-learning tuning folds were not time-ordered;
- the best machine-learning model had been fixed in advance rather than selected;
- the dependence-robust tests had been applied to a different statistic from the naive test they were compared with.

None involved test data leaking into training. The corrections are documented in `literature/phase5_findings.md`.

## Reproducibility

All code, processed data, outputs, and the pre-analysis plan with its five addenda are in the replication package (see the data availability statement). A single command (`replication/run_all.py`) regenerates every table and figure from the committed data. Retrieval dates and SHA-256 checksums of the raw data are listed in `data/MANIFEST.md`.

Three fresh-clone audits have been run:

- **15 October 2026:** a fresh clone with a new, pinned environment reproduced every table and figure committed at that point, with a largest numeric difference of 1.1e-14.
- **4 November 2026:** a second fresh clone (commit 0115b2f) reproduced all 36 tables and all 21 figure files, the figures byte for byte. It also confirmed that the pre-registered forecast file is regenerated exactly.
- **9 November 2026:** a third fresh clone (commit ea77cd2) reproduced all 52 tables and all 23 figure files, the figures byte for byte, with a largest numeric difference of 9.8e-15. It regenerated both pre-registered forecast files exactly.

<!-- pagebreak -->

## References

*Bibliographic details, including author names, pages and DOIs, were verified against publisher, registry (Crossref, DataCite) or agency pages on 15 October and 9 November 2026.*

Akgun, O., Pirotte, A., Urga, G., & Yang, Z. (2024). Equal predictive ability tests based on panel data with applications to OECD and IMF forecasts. *International Journal of Forecasting*, 40(1), 202–228. https://doi.org/10.1016/j.ijforecast.2023.02.001

Asturias, J., Dinlersoz, E., Haltiwanger, J., & Hutchinson, R. (2023). Are business applications early economic indicators? *AEA Papers and Proceedings*, 113, 151–155. https://doi.org/10.1257/pandp.20231053

Asturias, J., Dinlersoz, E., Haltiwanger, J., Hutchinson, R., & Plumb, A. (2024). *Business applications as a leading economic indicator?* NBER Working Paper 33224. https://doi.org/10.3386/w33224

Bayard, K., Dinlersoz, E., Dunne, T., Haltiwanger, J., Miranda, J., & Stevens, J. (2018). *Early-stage business formation: An analysis of applications for employer identification numbers.* NBER Working Paper 24364. https://doi.org/10.3386/w24364

Borup, D., & Schütte, E. C. M. (2022). In search of a job: Forecasting employment growth using Google Trends. *Journal of Business & Economic Statistics*, 40(1), 186–200. https://doi.org/10.1080/07350015.2020.1791133

Cameron, A. C., Gelbach, J. B., & Miller, D. L. (2008). Bootstrap-based improvements for inference with clustered errors. *Review of Economics and Statistics*, 90(3), 414–427. https://doi.org/10.1162/rest.90.3.414

Cameron, A. C., Gelbach, J. B., & Miller, D. L. (2011). Robust inference with multiway clustering. *Journal of Business & Economic Statistics*, 29(2), 238–249. https://doi.org/10.1198/jbes.2010.07136

Cao, D., Hyatt, H., Mukoyama, T., & Sager, E. (2026). *New U.S. business establishments: Surging or stalling?* Center for Economic Studies Working Paper 26-36, U.S. Census Bureau; also Finance and Economics Discussion Series 2026-040, Board of Governors of the Federal Reserve System. https://doi.org/10.17016/FEDS.2026.040

Clark, T. E., & West, K. D. (2007). Approximately normal tests for equal predictive accuracy in nested models. *Journal of Econometrics*, 138(1), 291–311. https://doi.org/10.1016/j.jeconom.2006.05.023

Decker, R. A. (2026). *Measuring payroll employment: A note on the Current Employment Statistics.* NBER Working Paper 34924. https://doi.org/10.3386/w34924

Decker, R. A., & Haltiwanger, J. (2022). Business entry and exit in the COVID-19 pandemic: A preliminary look at official data. *FEDS Notes*, Board of Governors of the Federal Reserve System, May 6, 2022. https://doi.org/10.17016/2380-7172.3129

Decker, R. A., & Haltiwanger, J. (2023). Surging business formation in the pandemic: Causes and consequences? *Brookings Papers on Economic Activity*, Fall 2023, 249–302. https://doi.org/10.1353/eca.2023.a935424

Diebold, F. X., & Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics*, 13(3), 253–263. https://doi.org/10.1080/07350015.1995.10524599

Dinlersoz, E., Dunne, T., Haltiwanger, J., & Penciakova, V. (2021). Business formation: A tale of two recessions. *AEA Papers and Proceedings*, 111, 253–257. https://doi.org/10.1257/pandp.20211055. Also Center for Economic Studies Working Paper 21-01.

Dinlersoz, E., Dunne, T., Haltiwanger, J., & Penciakova, V. (2026). *The local origins of business formation: Entry as a two-stage process.* NBER Working Paper 34881. https://doi.org/10.3386/w34881

Galanakis, Y., & Savagar, A. (2026). *Tracking the economy through firm creation: Evidence from real-time administrative data.* arXiv:2606.01307. https://doi.org/10.48550/arXiv.2606.01307

Giacomini, R., & White, H. (2006). Tests of conditional predictive ability. *Econometrica*, 74(6), 1545–1578. https://doi.org/10.1111/j.1468-0262.2006.00718.x

Goulet Coulombe, P., Leroux, M., Stevanovic, D., & Surprenant, S. (2022). How is machine learning useful for macroeconomic forecasting? *Journal of Applied Econometrics*, 37(5), 920–964. https://doi.org/10.1002/jae.2910

Grieves, C., Mance, S., & Witt, C. (2023). *Predicting the effect of business births and deaths on the Current Employment Statistics survey: Using sample information to minimize coverage error.* Statistical Survey Paper, Office of Survey Methods Research, U.S. Bureau of Labor Statistics. https://www.bls.gov/osmr/research-papers/2023/st230010.htm

Haltiwanger, J. C. (2022). Entrepreneurship during the COVID-19 pandemic: Evidence from the Business Formation Statistics. *Entrepreneurship and Innovation Policy and the Economy*, 1, 9–42. https://doi.org/10.1086/719249

Hansen, P. R., Lunde, A., & Nason, J. M. (2011). The model confidence set. *Econometrica*, 79(2), 453–497. https://doi.org/10.3982/ECTA5771

Harvey, D., Leybourne, S., & Newbold, P. (1997). Testing the equality of prediction mean squared errors. *International Journal of Forecasting*, 13(2), 281–291. https://doi.org/10.1016/S0169-2070(96)00719-4

Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, 6(2), 65–70. https://www.jstor.org/stable/4615733

Medeiros, M. C., Vasconcelos, G. F. R., Veiga, Á., & Zilberman, E. (2021). Forecasting inflation in a data-rich environment: The benefits of machine learning methods. *Journal of Business & Economic Statistics*, 39(1), 98–119. https://doi.org/10.1080/07350015.2019.1637745

Newey, W. K., & West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. *Econometrica*, 55(3), 703–708. https://doi.org/10.2307/1913610

Qu, R., Timmermann, A., & Zhu, Y. (2024). Comparing forecasting performance with panel data. *International Journal of Forecasting*, 40(3), 918–941. https://doi.org/10.1016/j.ijforecast.2023.08.001

Webb, M. D. (2023). Reworking wild bootstrap-based inference for clustered errors. *Canadian Journal of Economics*, 56(3), 839–858. https://doi.org/10.1111/caje.12661

U.S. Bureau of Labor Statistics. Business Employment Dynamics. https://www.bls.gov/bdm/ (data retrieved 14 October 2026).

U.S. Census Bureau. Business Formation Statistics. https://www.census.gov/econ/bfs/ (data retrieved 14 October 2026). Methodology: https://www.census.gov/econ/bfs/technicaldocumentation/methodology.html. Definitions: https://www.census.gov/econ/bfs/definitions.html.

U.S. Census Bureau. Business Dynamics Statistics. https://www.census.gov/programs-surveys/bds.html (data retrieved 15 October 2026).

<!-- pagebreak -->

## Appendix A: Additional tables and figures

**Table A1. Information tests (Clark–West, one-sided p-values), test window**

| Comparison | Naive | By state | By quarter | Two-way | Two-way, t(11)* | Wild bootstrap (quarter) | Quarterly averages, NW–HLN* |
|---|---|---|---|---|---|---|---|
| Applications, h = 0 | 0.47 | 0.47 | 0.48 | 0.48 | 0.49 | 0.49 | 0.49 |
| Applications, h = 1 | 0.012 | 0.040 | 0.19 | 0.20 | 0.21 | 0.19 | 0.31 |
| Applications, h = 2 | 0.005 | 0.018 | 0.15 | 0.16 | 0.17 | 0.16 | 0.28 |
| Applications, h = 3 | 0.0003 | 0.008 | 0.057 | 0.076 | 0.089 | 0.067 | 0.19 |
| Applications, h = 4 | 0.008 | 0.030 | 0.13 | 0.15 | 0.16 | 0.15 | 0.26 |
| Elastic net | 0.0001 | 0.003 | 0.037 | 0.052 | 0.066 | 0.048 | 0.14 |

*Notes: NW–HLN: Clark–West test on the 12 quarterly cross-state averages, with Newey–West standard errors (3 lags) and the Harvey–Leybourne–Newbold correction, t(11) reference. \*Not pre-specified (Addendum 5). Sources: outputs/tables/phase5_comparisons.csv, a5_D_inference_robustness.csv.*

**Table A2. Accuracy vs. benchmark by application series and period (% of benchmark MSE)**

| Period | Lead | All (BA) | High-propensity (HBA) | Planned wages (WBA) | Corporate (CBA) | Census projections (PBF4Q)* |
|---|---|---|---|---|---|---|
| 2010–2019 | h = 0 | +2.6 | +7.3 | +5.3 | +4.6 | +5.9 |
| | h = 3 | +0.8 | +3.9 | +4.5 | +1.8 | +2.5 |
| 2020–2021 | h = 0 | +11.3 | +19.4 | +19.7 | +16.1 | +21.6 |
| | h = 3 | +11.9 | +22.6 | +17.2 | +6.3 | +11.9 |
| 2022 | h = 0 | −16.0 | −20.5 | −14.4 | −7.5 | −10.4 |
| | h = 3 | −15.0 | −24.0 | −8.5 | −1.4 | −3.6 |
| 2023–2025 | h = 0 | −3.0 | −5.2 | −4.3 | −10.2 | −5.1 |
| | h = 3 | +1.6 | −3.3 | −3.3 | −3.1 | −2.0 |

*Notes: \*Not pre-specified (Addendum 5); the four-period split is also not pre-specified (Section 6.3). Sources: outputs/tables/a5_B_by_period.csv, a5_E_pbf_by_period.csv.*

**Table A3. Machine-learning models, test window (612 state-quarters)**

| Model | RMSE | MAE | Accuracy vs. benchmark (% of MSE) | 95% CI | Two-way p |
|---|---|---|---|---|---|
| Elastic net (best by validation error) | 0.1777 | 0.1249 | +2.3 | −8.7 to +13.4 | 0.68 |
| Random forest | 0.1806 | 0.1245 | −0.8 | −13.3 to +11.6 | 0.89 |
| Gradient boosting | 0.1824 | 0.1247 | −2.9 | −13.8 to +8.0† | 0.64† |
| Combination (h = 3 regression + elastic net) | 0.1771 | 0.1246 | +3.0 | −6.2 to +12.1 | 0.53 |

*Notes: †Wild cluster bootstrap interval and p-value, as in Table 1. Sources: outputs/tables/phase5_model_performance.csv, phase5_comparisons.csv, a5_A_accuracy.csv.*

![Figure A1](figures/figA1_weight_paths_indexed.png)

**Figure A1.** Estimated weight on applications at a three-quarter lead, from each expanding-window re-estimation, by series. Each series is indexed to its own 2010–2019 average (= 100). Estimates are dated by forecast quarter; each uses data through three quarters earlier. The 2010 estimates rest on short samples. *Source: outputs/tables/rq2_coefficient_paths_h3.csv.*

## Appendix B: New-firm share and the forecasting gain (exploratory)

If applications predict births because they track new firms, gains should be larger where new firms account for more new establishments.

**Measuring the new-firm share.** From the Census Business Dynamics Statistics (annual state-by-firm-age tables, through 2023), I compute the share of new establishments that belong to firms in their first year. Over 2010–2019 the state average is 61% (range 54%–69%). That implies that about 39% of new establishments belong to existing firms, close to the 36% that Decker and Haltiwanger (2022) report from national Business Dynamics Statistics data for 2015–2019.

**Results.** Across states, the 2010–2019 same-quarter gain from applications is positively rank-correlated with the state's new-firm share (Spearman ρ = 0.37, Holm-adjusted p = 0.014; Figure A2). The three-quarter-lead correlation is weak (ρ = 0.11, Holm-adjusted p = 0.44), and over 2022–2025 there is no relationship.

**Caveats.** This analysis is exploratory and cross-sectional, and the new-firm share comes from a different statistical system than the outcome. Given Section 6.5, the correlation more likely reflects how strongly each state's establishment births move with the national application cycle than how informative each state's own applications are.

![Figure A2](figures/figA2_gain_vs_new_firm_share.png)

**Figure A2.** State accuracy gain from applications over 2010–2019, against the share of new establishments belonging to new firms (Business Dynamics Statistics, 2010–2019 average). One point per state (51). Holm adjustment is across the two leads. *Sources: outputs/tables/rq4_state_data.csv, rq4_correlations.csv.*
