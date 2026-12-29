# Business Applications and State Establishment Births

Replication materials, pre-registration records and manuscript for the paper *When Do Business Applications Help Forecast New Establishments? Evidence from U.S. States, 2010–2025* (draft v2; target journal: *Journal of Forecasting*). The author is Thomas Hamilton, an independent researcher.

The research uses an AI assistant extensively; [AI_USE.md](AI_USE.md) describes how, and the research-integrity rules the work follows.

**Question.** Do state-level business applications from the Census Bureau's Business Formation Statistics (BFS) improve out-of-sample forecasts of state establishment births in the BLS Business Employment Dynamics (BED), and do machine-learning methods add value over econometric benchmarks? The question is predictive only; the project makes no causal claims.

- **Main finding:** no detectable forecasting gain in the locked 2023–2025 test window. Over 2010–2025 the gains are episodic: small but real before 2020, large in 2020–21, negative in 2022 and absent in 2023–25. The information is national rather than state-specific. See the [project README](projects/p1-bfs-establishment-births/README.md) for a fuller summary.
- **Paper:** [manuscript/draft_v2.md](projects/p1-bfs-establishment-births/manuscript/draft_v2.md). Status: draft v2 under a pre-submission audit (December 2026).
- **Pre-registered live forecasts:** forecasts for 2026Q1–Q3 were pre-registered (tag `prereg-live-forecasts-2026`) and are scored as BLS publishes each quarter; 2026Q1 was scored on 2026-11-04. Forecasts for 2026Q2–Q3 from Census's projected business formations were pre-registered on 2026-11-09 (tag `prereg-live-forecasts-pbf-2026q2q3`). BLS publishes 2026Q2 on 27 January 2027.

**History of this repository.** It began on 2026-10-14 as `DataScienceAndEconResearch`, a two-project research program, and was renamed on 2026-12-29 when it was dedicated to this paper. A second project (household income volatility and material hardship, Census SIPP) will have its own repository. The full commit history is kept unchanged, because the pre-registration records cite commit IDs; the old URL redirects here. The project's files stay under `projects/p1-bfs-establishment-births/` so that every path cited in the pre-analysis plan, its addenda and the research logs remains valid.

## Planning documents

- [research_log.md](research_log.md): program-level decision log and AI-use record (October 2026). The project keeps its own, more detailed log: [projects/p1-bfs-establishment-births/research_log.md](projects/p1-bfs-establishment-births/research_log.md).
- [roadmap/01_research_roadmap.md](roadmap/01_research_roadmap.md): the question-selection roadmap (8 candidate questions, ranked, with recommendations), which records how this question was chosen.
- [roadmap/02_project1_research_plan.md](roadmap/02_project1_research_plan.md): the original research plan for Project 1, now superseded by the project's [research_question.md](projects/p1-bfs-establishment-births/research_question.md) and pre-analysis plan.
- [roadmap/sources_verified_2026-10-14.md](roadmap/sources_verified_2026-10-14.md): verification log for the datasets, literature and journal facts used in the roadmap, with source URLs.

## Repository structure

The project lives under `projects/p1-bfs-establishment-births/` and follows this layout, so another researcher can clone the repository and reproduce the results.

```text
projects/<project-slug>/
    README.md
    research_question.md
    pre_analysis_plan.md        (plus any numbered addenda)
    literature/
    data/raw/  data/processed/  data/MANIFEST.md
    src/acquisition/  src/cleaning/  src/analysis/  src/visualization/
    notebooks/
    outputs/tables/  outputs/figures/
    manuscript/
    references/references.bib
    replication/
    research_log.md
```

Raw data files are not committed (see `.gitignore`). Small processed files built from public, unrestricted sources are committed as listed exceptions. The project's `data/MANIFEST.md` records source URLs, retrieval dates, parameters and checksums, so the acquisition can be reproduced without redistributing the raw files.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate                     # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt            # pinned direct dependencies (requirements-lock.txt pins everything)
pip install -r requirements-notebooks.txt  # optional: adds Jupyter for exploratory notebooks
pip install -r requirements-manuscript.txt # optional: builds Word versions of manuscripts
```

The project has a one-command reproduction script; see its [README](projects/p1-bfs-establishment-births/README.md#reproduce).

## License and citation

The code in this repository is released under the [MIT License](LICENSE). The manuscripts, figures and written documentation are copyright (c) 2026 Thomas Hamilton, all rights reserved, so that journal publication options remain open. The processed data are derived from public U.S. government statistics (Census Bureau and Bureau of Labor Statistics). To cite the replication materials, use [CITATION.cff](CITATION.cff); GitHub's "Cite this repository" button reads it.

## AI assistance disclosure

This research uses AI tools (Anthropic's Claude, via Claude Code) for literature discovery, code generation, analysis and drafting. The author makes the main research decisions and is responsible for the work. See [AI_USE.md](AI_USE.md) for details. The AI-use record is kept in `research_log.md`, both at the repository root and in the project; entries note when work has not yet been reviewed by the author. Disclosure in the manuscript follows the target journal's policy.
