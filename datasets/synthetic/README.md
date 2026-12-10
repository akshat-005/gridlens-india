# Synthetic (messy) copy of the project datasets

Made for EDA practice. The real files one level up are unchanged. This folder holds copies with deliberate errors added, so you can practise finding and handling bad data and see how the results change.

Created by `src/make_synthetic.py` (fixed seed, so re-running gives the same files).

## Folders

| Folder | What it is | Who gets it |
|---|---|---|
| `csv/` | Same layout as the real files, with errors added. Open in Excel or pandas. | Students |
| `highlighted/` | The same data as `.xlsx`. Every changed cell is **yellow**. A `changes` sheet lists each change with its original value. | Teacher / you (answer key) |
| `answer_key/` | Every change: file, line, column, original value, new value, type, note. `changes_all.csv` covers all files; `summary.csv` counts each type per file. | Teacher / you (answer key) |

CSV cannot hold colours, which is why the highlights are in `highlighted/`.

Line numbers match the Excel row numbers (row 1 = header).

## Files covered

| Real file | Synthetic file |
|---|---|
| Ember monthly (long format) | `csv/Ember/india_monthly_full_release_long_format_synthetic.csv` |
| Ember yearly (long format) | `csv/Ember/india_yearly_full_release_long_format_synthetic.csv` |
| Daily energy met (corrected) | `csv/Electricity_Demand/corrected_daily_energy_met_MU_synthetic.csv` |
| Daily peak met (corrected) | `csv/Electricity_Demand/corrected_peak_met_MW_synthetic.csv` |
| Daily peak unmet | `csv/Electricity_Demand/peak_unmet_MW_synthetic.csv` |
| Weather, Delhi (`NCT_of_Delhi.csv`) | `csv/Electricity_Demand/NCT_of_Delhi_synthetic.csv` |
| Weather, Jammu & Kashmir | `csv/Electricity_Demand/Jammu_and_Kashmir_synthetic.csv` |
| National UTCI | `csv/Electricity_Demand/weighted_daily_mean_utci_india_synthetic.csv` |

Not covered:
- The other 34 state weather files. They are about 120 MB, so only two were made as a sample. Add more names to `FILES` in the script to make more.
- The CEA reports. They are `.xls` snapshots of one day, not a time series.

## Error types (the `change_type` column in the answer key)

| Type | What it looks like | Why it matters for EDA |
|---|---|---|
| `missing_value` | Blank cell | Counts and averages change; gaps must not become zero |
| `decimal_slip` | Value x10, x100 or x0.1 | Outliers and wrong totals |
| `negative_value` | Negative energy, power or temperature in Kelvin | Impossible values |
| `text_in_number` | `N/A`, `-`, `n.a.`, or `1,234.5` | Column is read as text and breaks numeric code |
| `spike` | Value x1.5 to x5 | Plausible-looking outliers |
| `unit_mix_K_vs_C` | Celsius value in a Kelvin column | Unit errors (about 27 instead of 300) |
| `total_not_sum` | `Total` no longer equals the sum of states | Consistency checks |
| `stuck_sensor` | Same value repeated for several days | Flat lines hide real movement |
| `swapped_value` | Two states' values swapped on one day | Wrong attribution to a state |
| `date_format` | `05/03/2019` instead of `2019-03-05`; two-digit years | Parsing, and day/month confusion |
| `label_variant` | `uttar pradesh`, `Uttar Pradesh `, `GWH` | Grouping and joins fail silently |
| `header_typo` | `Gujrat` instead of `Gujarat` | A column goes missing |
| `duplicate_row` | Exact copy of an earlier row (whole row yellow) | Double counting |
| `conflicting_duplicate` | Same date twice, with a different value | Which value is right? |
| `missing_rows` | Days or records removed (yellow date cell on the row below the gap) | Gaps, not zeros |

## How to use it

1. Give students the `csv/` files only. Ask them to run EDA and list every problem they find.
2. Compare their list with `answer_key/changes_all.csv`. Count how many they caught.
3. Show how one result changes, for example the national demand trend or the carbon intensity, before and after cleaning.
4. Use `highlighted/` to check any cell quickly.

## Things to know

- Some errors will stop the current pipeline, for example label typos in `Category` or `Unit`. This is intended: it shows which checks are missing. To run the pipeline on this data, point `src/config.py` at `datasets/synthetic/csv/` in a copy of the project. Do not do it in the real project.
- The highlighted files are large (about 20 MB in total, mostly the Ember monthly file).
- The real data in the parent folder was checked with SHA-256 after generation. It was not modified.
