# GridLens India: presentation notes

Facts below come from the project's own outputs (`data/processed/findings.json`, `data/metadata/`, `reports/data_audit.md`). Fill in the items marked **[team to confirm]** before presenting.

## 1. How we got the data

| Dataset | Files | Source | Period and size | Why we used it |
|---|---|---|---|---|
| Ember (monthly and yearly) | `india_monthly_full_release_long_format.csv`, `india_yearly_full_release_long_format.csv` | Ember's public India electricity data (ember-energy.org). Downloaded as CSV. **[team to confirm URL and download date]** | 2019-01 to 2025-11 (monthly, 238,200 rows); 2019 to 2024 (yearly, 17,214 rows) | Only source with generation, capacity and emissions on one grid of state x fuel x month |
| Daily demand | `corrected_daily_energy_met_MU.csv`, `corrected_peak_met_MW.csv`, `peak_unmet_MW.csv` (plus two uncorrected originals) | Research dataset supplied with the brief. The files do not name their origin. **[team to confirm source with teacher]** | 2013-01-01 to 2024-04-28 (3,955 rows) | Only source for what consumers actually received, peak power, and shortfall |
| State weather | 36 state files, plus `weighted_daily_mean_utci_india.csv` | Same supplied set. Column names follow ERA5 (Copernicus reanalysis). | 1979 to 2024 daily; we use 2013 onward | To test how demand moves with temperature |
| CEA daily reports | `dgr2`, `dgr3`, `dgr17` (`.xls`) | Central Electricity Authority, National Power Portal (npp.gov.in). Footers show retrieval on 28 Oct 2026. | One reporting day: 26 Oct 2026 | Official, recent snapshot to cross-check capacity |

Points to say:
- All of this is **secondary data** (collected by others). It is not self-collected.
- The data is **static**. It is not real-time.
- We did not run a formal comparison of sources. The brief named Open-Meteo as a weather fallback. We did not need it, because weather was supplied.
- Considered but not used: Grid-India daily reports (another demand source), MNRE (renewable capacity), Census and GDP (for per-capita figures), household surveys.

## 2. Data preparation (what we fixed)

Pipeline steps: read raw (read-only, checksummed), audit, clean, flag, join (unique keys only, match rates logged), derive features, analyse, publish.

Problems found in the data:

| Problem | Count or detail | What we did |
|---|---|---|
| Repeated dates (demand) | 3,955 rows, 3,900 unique days; 43 exact copies, 12 conflicting | Dropped exact copies; kept the conflicting row whose Total matched its parts; logged both |
| Missing days | 236 calendar days absent, including an 82-day gap in early 2013 | Left as gaps, not zeros |
| Typos | 362 cells differ between original and "corrected" files (e.g. Gujarat 111,412 MW, really about 11,437) | Used corrected files; flagged every changed cell |
| Impossible negatives | 100 shortfall values, 3 energy values | Masked as missing; original kept beside it |
| Spikes | 33 energy, 44 peak, 713 shortfall flagged | Flagged, never deleted |
| Empty columns | Andaman and Nicobar, Lakshadweep | Dropped and recorded |
| Geography breaks | Telangana empty before June 2014; Ladakh from July 2021; two UTs merged | One canonical state table; breaks documented |
| National peak | The file's `Total` equals the sum of state peaks on only 78% of days | Labelled as a non-coincident sum; never summed over days |
| Ember placeholders | `India Total` and an all-zero `Others` row | Excluded from state sums to avoid double counting |
| CEA inconsistency | DGR-3 gives 311,715 MW; DGR-2 and DGR-17 give 313,364 MW | Used DGR-3 only for its outage split |

Rules we followed:
- Raw data is read-only (SHA-256 recorded for all 47 files).
- Missing is never zero.
- Extremes are flagged, not deleted.
- MW (power) and MU or GWh (energy) are never added together.
- Ratios are sum divided by sum, never an average of percentages.
- Carbon intensity is recomputed from totals. It matches Ember's value to 0.0054 g/kWh.

## 3. Analysis (EDA techniques and results)

Techniques and where each is used:

- **Descriptive statistics, distributions:** histograms and box plots (Demand page).
- **Trend:** log-linear regression with month-of-year effects and Newey-West (HAC) standard errors (statsmodels). Generation grows **5.8% a year** (95% CI 4.8 to 6.9). Without 2020: **5.3%**. Demand grows **4.7% a year**.
- **Robustness:** Theil-Sen robust slope (SciPy), drop-2020 variant, Pearson alongside Spearman.
- **Seasonality:** seasonal index. Generation peaks in August (index 1.07) and is lowest in November (0.90). Renewable share is highest in August (28.9%) and lowest in January (16.7%).
- **Anomaly detection:** robust z-score using median and MAD. Only April 2020 (the COVID lockdown) is flagged, at z = -6.6.
- **Spike screen:** deviation from a centred 31-day rolling median, scaled robustly.
- **Like-for-like comparison:** Jan to Nov 2025 against Jan to Nov 2024 (2025 has only 11 months). Generation +0.8%.
- **Correlation:** Spearman as the main measure, Pearson as a check.
- **Detrending:** each day divided by its centred 365-day mean. This matters: temperature and demand correlate at 0.24 on raw data but 0.46 after detrending (median across states). In winter the relationship is about zero. Lags of 0 to 3 days give similar results.
- **Hypothesis test:** Mann-Whitney U. Weekend energy is 2.0% lower than weekdays (p about 8e-78).
- **Derived metrics:** capacity factor, load factor, shortfall %, renewable share.
- **Cross-source checks:** national energy met divided by generation = 0.936 (range 0.921 to 0.949), correlation 0.998. CEA and Ember coal capacity ratio 1.025 (dates 11 months apart).

Key findings:
- Generation rose 30.9% from 2019 to 2024.
- Renewable share (including hydro) went from 20.8% to 21.5%. Solar capacity rose 4.7 times. Hydro's share fell.
- Jan to Nov 2025 renewable share: 25.7%, against 21.6% a year earlier.
- Coal is 74% of 2024 generation and 97% of 2024 emissions.
- Carbon intensity is flat at about 621 gCO2/kWh. The trend is -1.3 per year, with a CI that includes zero.
- Reported shortfall fell from 4.3% (2013) to 0.17% (2023).

What we do not claim:
- No causation. Correlation is association only.
- No forecasts.
- No per-capita figures, because no population data was supplied.

## 4. Visualisation

Two layers:
- **Static figures** (matplotlib and seaborn): 24 PNGs in `reports/figures/`, used in the report and the notebook.
- **Interactive charts** (Plotly): about 63 chart calls across the 9 dashboard pages.

Chart choice by question:

| Question | Chart |
|---|---|
| Trend over time | Line, with a 12-month or 30-day rolling mean |
| How a total is made up | Stacked area (mix, capacity, emissions) |
| Ranking | Horizontal bars, sorted, with readable names |
| State by period | Heatmap |
| Relationship between two measures | Scatter (log-log where needed, with trend line) |
| Distribution and outliers | Box plot, histogram |
| Same chart for many states | Small multiples |
| Two units | Dual-axis line (energy in MU, peak in GW) |
| Data coverage | Timeline (Data Quality page) |

Design rules:
- Teal and dark green mean renewables. Amber means warnings and solar. Muted red means shortfall or negative change.
- Every fuel has one colour on every page.
- Every axis and tooltip shows units. Energy (MU) and power (MW) are never mixed on one axis.
- Gaps show as gaps. No pie charts, no 3-D.
- Charts have text alternatives (alt text), and labels have contrast of at least 4.5:1.

Dashboard pages: Overview, Generation Explorer, Renewable Energy, Demand and Peak Power, Emissions and Carbon Intensity, State Comparison, Capacity Analysis, Weather and Relationships, Data Quality and Methodology.

Quality checks on the dashboard:
- An automated test runs every page, including empty selections, filter persistence and reset.
- A design review by an AI-assisted critique found 39 issues on the Overview page. After fixes it reports 8, none of them real contrast failures.

## 5. Tools used

| Tool | Version | Used for |
|---|---|---|
| Python | 3.13 | Everything |
| pandas | 3.0.3 | Reading, cleaning, joins, aggregation |
| NumPy | 2.1.3 | Numeric work |
| SciPy | 1.17.1 | Theil-Sen, Spearman, Mann-Whitney |
| statsmodels | 0.15.0 | Regression with HAC standard errors |
| matplotlib | 3.10.8 | Static figures |
| seaborn | 0.13.2 | Static figures (heatmaps, box plots) |
| Plotly | 7.1.0 | Interactive charts |
| Streamlit | 1.66.1 | Multi-page dashboard |
| PyArrow | 26.0.0 | Parquet tables (fast, typed storage) |
| xlrd | 2.0.2 | Reading the CEA `.xls` reports |
| openpyxl | 3.1.5 | Reading the `.xlsx` files and writing the highlighted synthetic files |
| pytest | 8.4.1 | 54 automated tests |
| Jupyter and nbconvert | current | Executed EDA notebook (`notebooks/exploratory_analysis.ipynb`) |
| Claude Code (AI coding assistant) | current | Helped write and review the code and checks. All numbers come from the scripts. Confirm with your teacher what AI help is allowed. |

## 6. The messy-data exercise (synthetic copy)

- Location: `datasets/synthetic/` (see its `README.md`).
- Made by `src/make_synthetic.py` with a fixed seed.
- Covers the Ember monthly and yearly files, the three demand files, two weather files, and the UTCI file.
- Students get `csv/`. The teacher keeps `highlighted/` (changed cells yellow) and `answer_key/` (every change).
- It has 15 kinds of error, from blanks and typos to duplicates and date-format mix-ups. The answer key has 15,988 logged changes.
- Next step: run EDA on the synthetic copy, compare with the answer key, and show how the results change. We have not measured that yet.

## 7. Thirty-second version

> We used three official or open sources: Ember for generation, capacity and emissions; a supplied research dataset for daily demand and weather; and CEA reports for a recent capacity check. The raw data had repeated days, gaps, typos and impossible values. We audited it, flagged what we could not fix, and never deleted or filled values silently. Then we analysed trends, seasonality, anomalies and correlations, with robustness checks. The results are in a nine-page interactive dashboard. It is static data, not real-time, and it says so on every page.
