# GridLens India

**Exploratory Analysis of Electricity Demand, Generation, Renewable Energy, and Power-Sector Emissions in India**
*Understanding India's electricity system through data.*

A reproducible data pipeline, a documented exploratory analysis and a nine-page interactive analytics dashboard (Streamlit + Plotly) built from the supplied Ember, daily-demand, weather and CEA files.
Everything shown in the dashboard and the report is computed from the data; nothing is hard-coded, and the raw files are never modified.

| Deliverable | Where |
|---|---|
| Dashboard | `streamlit run app.py` |
| Data audit (generated) | [reports/data_audit.md](reports/data_audit.md), machine-readable files in `data/metadata/` |
| Project report | [reports/project_report.md](reports/project_report.md) (24 figures in `reports/figures/`) |
| Executed EDA notebook | [notebooks/exploratory_analysis.ipynb](notebooks/exploratory_analysis.ipynb) |
| Tests | `tests/` (pytest) |

## 1. Installation

Python 3.11+ (developed and tested on 3.13). From the project folder:

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows;  macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## 2. Data placement

Raw files stay exactly as supplied under `datasets/` (this folder plays the role of `data/raw/`; nothing writes to it):

```
datasets/
  Ember/                 india_monthly_full_release_long_format.csv, india_yearly_full_release_long_format.csv
  Electricity_Demand/    corrected_daily_energy_met_MU.csv, corrected_peak_met_MW.csv, peak_unmet_MW.csv,
                         daily_energy_met_MU.csv, peak_met_MW.csv   (uncorrected originals, used only to document corrections)
                         <State>.csv x 36 (daily weather), weighted_daily_mean_utci_india.csv
  CEA/                   dgr2-2026-10-26.xls, dgr3-2026-10-26.xls, dgr17-2026-10-26.xls
```

Files are located by name and checked by content (columns, units, dates). Paths are defined in `src/config.py`.

## 3. Preprocessing (build the analytical tables)

```bash
python -m src.pipeline                 # full run, about 1.5 minutes: audit, clean, integrate, analyse, 24 figures
python -m src.pipeline --skip-figures  # about 40 seconds
python -m src.build_report             # regenerate reports/project_report.md from the computed findings
```

The pipeline (1) hashes every raw file, (2) cleans and validates each source, (3) builds the analytical tables in `data/processed/` (Parquet), (4) writes the audit, data dictionary,
cleaning log, join statistics and flag logs to `data/metadata/` and `reports/data_audit.md`, (5) computes `data/processed/findings.json` and (6) draws the static figures.
The dashboard reads only the processed files, so run the pipeline once before the first launch (a built copy is included if you received the processed folder).

## 4. Run the website

```bash
streamlit run app.py
```

Then open http://localhost:8501. Navigation is in the left sidebar; each page has a filter bar (period, geography, options) whose values persist across pages, and a **Reset** button.

## 5. Tests

```bash
python -m pytest -q
```

`tests/test_pipeline.py` - date parsing, duplicate detection, state mapping, unit conversion (MU/GWh, kelvin), join-key uniqueness, sum/sum shares, MW-vs-MU handling, monthly aggregation,
missing values, filtering, empty datasets, integrity of the built tables, raw-file checksums.
`tests/test_app.py` - every page runs headlessly (Streamlit AppTest), including empty selections, filter persistence across pages and reset.
Tests that need the built tables are skipped until `python -m src.pipeline` has run.

## 6. Project structure

```
app.py                      entry point: hidden router + custom sidebar shell
pages/                      1_Overview ... 9_Data_Quality (one script per page)
src/
  config.py utils.py        paths, thresholds, colour system; state mapping, unit helpers, validation
  load_data.py              read-only loaders (CSV, XLS) and raw-file checksums
  audit_data.py             Phase 1: audit report, source inventory, data dictionary
  clean_data.py             Phase 2: cleaning, duplicate resolution, flags (never deletes extremes)
  integrate_data.py         validated joins with uniqueness checks and match statistics
  feature_engineering.py    shares (sum/sum), capacity factor, load factor, monthly aggregation, detrending
  analysis.py               statistics, trends, robustness, live "Key observations", findings.json
  eda_figures.py            static EDA figures;  build_report.py writes the report
  page_data.py charts.py ui.py store.py   dashboard helpers (filtering, Plotly builders, shell, cached loaders)
  pipeline.py               orchestrates everything
data/processed/             analytical tables (Parquet) + findings.json
data/metadata/              audit facts, data dictionary, cleaning/join/flag logs, state mapping, checksums
reports/                    data_audit.md, project_report.md, figures/
notebooks/                  exploratory_analysis.ipynb (executed)
tests/                      pytest suite
.streamlit/config.toml      theme (navy sidebar, light content), fonts, chart colours
```

## 7. Data handling rules (short version)

* Raw data is read-only (SHA-256 recorded). Original labels are preserved next to normalised ones.
* Missing is never zero. Negative energy/unmet values are masked with the original kept and a flag; spikes and extremes are **flagged, never deleted**.
* MU (= GWh, energy) and MW (power) are never added; daily peak MW is never summed; monthly peak = maximum/mean; monthly energy only from months with >= 90% of days.
* The demand file's all-India peak `Total` is **not** a coincident peak: it equals (or exceeds) the sum of the state/entity peaks, so it is reported and labelled as a non-coincident national total that overstates true simultaneous demand.
* Shares and carbon intensity are recomputed as sum/sum for every selection. Ember `India Total` and the all-zero `Others` placeholder are excluded from state sums.
* Incompatible sources stay separate: CEA files are one-day snapshots, Ember and the daily demand files are not merged (only labelled comparisons), weather is joined to demand by (date, state).
* Findings are descriptive; no causal claims. See the Data Quality and Methodology page for limitations.

## 8. Known limitations

The date windows differ by source (Ember to Nov 2025, demand and weather to Apr 2024); demand-metric definitions are inferred from names, units and magnitudes; no population or geometry data were supplied
(so no per-capita values or map); weather is one aggregate value per state; and the CEA reports are single-day snapshots. The full list is in `reports/data_audit.md`.
