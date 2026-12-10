import pandas as pd
import streamlit as st

from src import charts, store, ui
from src import config as C

ui.require_data()
facts = store.meta_json("audit_facts")
inv = store.meta_csv("source_inventory")
clog = store.meta_csv("cleaning_log")
joins = store.meta_csv("join_stats")
miss = store.meta_csv("missingness_summary")
units = store.meta_csv("units_definitions")
raw_inv = store.meta_csv("raw_file_inventory")
dd = store.meta_csv("data_dictionary")
smap = store.meta_csv("state_mapping")
conf = store.meta_csv("duplicate_conflicts_log")
corr = store.meta_csv("corrections_vs_original_log")

ui.page_header(
    "Data Quality and Methodology",
    "What data the dashboard uses, how complete it is, what was changed, what was deliberately left untouched and what the results cannot tell you.",
    [("Raw files", f"{len(raw_inv)} files, untouched (SHA-256 recorded)"), ("Audit generated", str(facts["generated_at"])[:16].replace("T", " ")),
     ("Full audit", "reports/data_audit.md")])

ui.kpi_cards([
    dict(label="Ember rows", value=f"{facts['ember']['monthly']['rows']:,}", unit="monthly", sub=f"{facts['ember']['yearly']['rows']:,} yearly; duplicate keys: {facts['ember']['monthly']['duplicate_keys'] + facts['ember']['yearly']['duplicate_keys']}"),
    dict(label="Demand days", value=f"{facts['demand']['energy_met_mu']['unique_dates']:,}", unit="unique",
         sub=f"{facts['demand']['energy_met_mu']['rows']:,} rows incl. {facts['demand']['energy_met_mu']['duplicate_dates']} repeated dates; {facts['demand']['energy_met_mu']['missing_calendar_days']} calendar days absent"),
    dict(label="Cells corrected upstream", value=f"{len(corr):,}", unit="cells", sub="Differences between corrected and original demand files (flagged)", tone="warn"),
    dict(label="Cross-source join coverage", value=f"{joins.loc[joins['join'].str.contains('weather'), 'match_rate_pct'].iloc[0]:.2f}", unit="%",
         sub="demand x weather (date, state) match rate", tone="grey"),
])

tabs = st.tabs(["Source inventory", "Cleaning and row counts", "Missingness", "Joins and cross-checks", "Units and definitions", "Transformations", "Limitations", "Data dictionary"])

with tabs[0]:
    inv2 = inv.copy()
    inv2["start"] = pd.to_datetime(inv2["date_min"].astype(str).str[:10].where(inv2["date_min"].astype(str).str.len() > 4, inv2["date_min"].astype(str) + "-01-01"))
    inv2["end"] = pd.to_datetime(inv2["date_max"].astype(str).str[:10].where(inv2["date_max"].astype(str).str.len() > 4, inv2["date_max"].astype(str) + "-12-31"))
    inv2.loc[inv2["end"] == inv2["start"], "end"] = inv2["end"] + pd.Timedelta(days=20)  # snapshots: make the single day visible
    inv2["start"] = inv2["start"].clip(lower=pd.Timestamp("2012-06-01"))  # weather files start in 1979; the dashboard uses 2013 onward
    ui.show(charts.timeline(inv2, "dataset", "start", "end", "role", "Date coverage by dataset (axis starts 2012; weather files go back to 1979; snapshot bars are one day)"), key="dq_timeline")
    st.dataframe(inv.drop(columns=["content"]).rename(columns={"date_min": "from", "date_max": "to"}), hide_index=True, width="stretch")
    st.markdown("**Geographic coverage**")
    cov = smap.copy()
    cov["demand data"] = cov["demand_labels"].fillna("").map(lambda s: "yes" if s else "no")
    cov.loc[cov["state"].isin(["Andaman and Nicobar", "Lakshadweep"]), "demand data"] = "column empty"
    cov["weather"] = cov["weather_files"].fillna("").map(lambda s: "yes" if s else "no")
    cov["Ember"] = "yes" + cov["state"].map(lambda s: " (from Jul 2021)" if s == "Ladakh" else "")
    st.dataframe(cov[["state", "type", "region", "Ember", "demand data", "weather", "demand_labels", "weather_files"]].rename(
        columns={"demand_labels": "demand column(s)", "weather_files": "weather file(s)"}), hide_index=True, width="stretch", height=300)
    st.markdown("**Sources and retrieval**")
    cea = facts["cea"]
    st.markdown(
        "- **Ember** - monthly and yearly India electricity data (long format), https://ember-energy.org . Files as supplied; no retrieval date is stored inside them.\n"
        "- **Daily demand and weather files** - supplied research dataset; the files do not state their origin. Weather variable names follow ERA5 conventions "
        "(Copernicus Climate Data Store, https://cds.climate.copernicus.eu ) but the source is not confirmed by the files.\n"
        f"- **CEA daily generation reports** (DGR 2, 3, 17) - Central Electricity Authority, https://cea.nic.in ; footers show the portal https://npp.gov.in. "
        f"Reporting date {cea['report_dates']['dgr2']}; retrieved {cea['retrieved_at']['dgr3']} (dgr3) and {cea['retrieved_at']['dgr17']} (dgr17).")
    ui.download("Download raw-file checksums (CSV)", raw_inv, "gridlens_raw_file_checksums.csv", "dl_inv")

with tabs[1]:
    st.markdown("**Row counts before and after each cleaning step**")
    c2 = clog.copy()
    st.dataframe(c2.rename(columns={"rows_before": "rows before", "rows_after": "rows after"}), hide_index=True, width="stretch", height=380,
                 column_config={"rows before": st.column_config.NumberColumn(format="%d"), "rows after": st.column_config.NumberColumn(format="%d")})
    a, b = st.columns(2)
    with a:
        dem = facts["demand"]
        dtab = pd.DataFrame({
            "metric": ["Energy met (MU)", "Peak power met (MW)", "Peak unmet (MW)"],
            "rows": [dem[k]["rows"] for k in C.DEMAND_FILES], "unique dates": [dem[k]["unique_dates"] for k in C.DEMAND_FILES],
            "duplicate dates": [dem[k]["duplicate_dates"] for k in C.DEMAND_FILES], "exact duplicates": [dem[k]["exact_duplicate_rows"] for k in C.DEMAND_FILES],
            "conflicting dups": [dem[k]["conflicting_duplicate_dates"] for k in C.DEMAND_FILES],
            "negative cells": [dem[k]["flags_negative"] for k in C.DEMAND_FILES], "spike flags": [dem[k]["flags_spike"] for k in C.DEMAND_FILES]})
        st.markdown("**Duplicates and flags (demand)**")
        st.dataframe(dtab, hide_index=True, width="stretch")
    with b:
        st.markdown("**Cells corrected in the 'corrected' files**")
        c = corr.groupby("metric").size().rename("cells corrected").reset_index()
        st.dataframe(c, hide_index=True, width="stretch")
        st.caption("Example: Gujarat peak met on 2013-04-09 is 111,412 MW in the original and 11,437.67 MW (interpolated) in the corrected file.")
    st.markdown("**Conflicting duplicate dates (values differ between repeats)** - which row was kept:")
    cf2 = conf.copy()
    cf2["date"] = pd.to_datetime(cf2["date"]).dt.strftime("%Y-%m-%d")
    st.dataframe(cf2.head(200), hide_index=True, width="stretch", height=260)
    ui.download("Download duplicate-conflict log (CSV)", conf, "gridlens_duplicate_conflicts.csv", "dl_conf")

with tabs[2]:
    a, b = st.columns([6, 6])
    m2 = miss.sort_values("missing_pct", ascending=True)
    m2["label"] = m2["dataset"].str.replace(" (cleaned, state/UT cells)", "", regex=False) + ": " + m2["field"]
    with a:
        ui.show(charts.rank_bar(m2, "label", "missing_pct", "Missing values by dataset and field", "% of cells missing", "%", top=24, color=C.WARNING, height=560, fmt=",.2f"), key="dq_miss")
    with b:
        daily = store.table("demand_daily")
        d = daily[(daily["entity_type"] == "state_ut") & ~daily["entity"].isin(["Andaman and Nicobar Islands", "Lakshadweep"])]
        pv = (d.assign(m=d["energy_met_mu_reported"].isna()).groupby(["entity", "year"])["m"].mean().unstack() * 100)
        ui.show(charts.heatmap(pv, "Demand: missing energy-met values by state and year", "% missing", "%", colorscale=C.SEQ_WARN, fmt=",.0f", zmin=0, zmax=100, height=560), key="dq_miss_heat")
    st.caption(f"Calendar days with no row at all ({facts['demand']['energy_met_mu']['missing_calendar_days']}) are not counted above; they are listed in the audit. Missing values are never converted to zero.")
    st.dataframe(miss, hide_index=True, width="stretch", column_config={"missing_pct": st.column_config.NumberColumn("missing %", format="%.2f")})

with tabs[3]:
    st.markdown("**Join statistics** (keys are checked for uniqueness before every join; no many-to-many joins)")
    st.dataframe(joins, hide_index=True, width="stretch", column_config={"match_rate_pct": st.column_config.NumberColumn("match %", format="%.2f")})
    st.markdown("**Cross-source check: India generation vs energy met** (1 MU = 1 GWh; the concepts differ, so only rough agreement is expected)")
    xn = store.table("xcheck_national_monthly")
    xa = xn[xn["month_adequate"]]
    a, b = st.columns([7, 5])
    with a:
        ui.show(charts.line_chart(xa, "period", {"Ember generation (GWh/day)": "gen_gwh_per_day", "Demand-file energy met (MU/day)": "energy_met_mu_per_day"},
                                  "India: generation vs energy met, monthly rate", "per day", "per day", colors={"Ember generation (GWh/day)": C.DEEP_BLUE,
                                                                                                                 "Demand-file energy met (MU/day)": C.DEMAND}, height=340, fmt=",.0f"), key="dq_x1")
    with b:
        r = xa["energy_met_to_generation"]
        st.metric("Mean energy met / generation", f"{r.mean():.3f}", help=f"{len(xa)} months with >=90% day coverage; range {r.min():.3f} - {r.max():.3f}")
        st.caption(f"Generation exceeds energy met by about {(1 / r.max() - 1) * 100:.0f}-{(1 / r.min() - 1) * 100:.0f}% in every month, consistent with auxiliary consumption, "
                   "losses and exports. The close month-to-month tracking supports both series; it does not turn one into the other.")
    ui.note("A state-level generation / energy-met table (data/processed/xcheck_state_monthly.parquet) is built for the report only: generation location differs from "
            "consumption location and imports/exports are not observed, so it is context, not a measure, and is not merged into any dashboard table.")

with tabs[4]:
    st.dataframe(units, hide_index=True, width="stretch")
    st.markdown(
        "- **MU vs MW**: MU (energy) and MW (power) are never added, subtracted or summed together. Daily peak MW is never summed over days; monthly values use the maximum or the mean of daily peaks.\n"
        "- **Renewable share** (sum of renewables / sum of generation x 100) uses Ember's definition (hydro included). **Wind + solar share** and **clean share** (renewables + nuclear) are separate metrics.\n"
        "- **Carbon intensity** (gCO2/kWh) = sum(emissions in kt) / sum(generation in GWh) x 1000, recomputed for each selection. Ember's own value is used only for a single state-month and agrees to < 0.01 g/kWh.\n"
        "- **Implied capacity factor** = generation (GWh) / (capacity MW x hours / 1000). Capacity is a monthly stock; fast-growing solar capacity biases the ratio low.\n"
        "- **Daily load factor** = energy (MU x 1000 MWh) / (peak MW x 24 h); values above 100% are impossible and are masked with a flag.\n"
        "- **Reported national peak** = the demand file's `Total`, which behaves as the **sum of state/entity peaks** (non-coincident): it overstates true simultaneous demand, and "
        "the national daily load factor built from it is biased low.\n"
        "- **Shortfall %** = unmet / (met + unmet) at peak. For All India both are the reported totals (sums of state peaks), so the ratio is consistent but not a simultaneous system measure.")

with tabs[5]:
    st.markdown(
        f"- **Raw data** under `datasets/` is read-only; every file's SHA-256 is recorded.\n"
        f"- **Dates** parsed with explicit formats; failures counted (0).\n"
        f"- **Duplicate dates** (demand): exact duplicates dropped; conflicting repeats resolved by the row whose Total best equals the sum of its components (ties: later row), every conflict logged.\n"
        f"- **Negative values** for energy and unmet are invalid by definition: `value` = NaN, `*_reported` keeps the original, a flag is set. Nothing is deleted.\n"
        f"- **Spikes** are flagged (not removed): |x - local {C.SPIKE_WINDOW_DAYS}-day median| > {C.SPIKE_ROBUST_Z:g} x robust scale; order-of-magnitude typos: ratio to local median >= {C.ORDER_OF_MAGNITUDE_RATIO:g} or <= 1/{C.ORDER_OF_MAGNITUDE_RATIO:g}.\n"
        f"- **Daily to monthly**: energy = mean daily MU over valid days, kept only if >= {int(C.MIN_MONTH_COVERAGE * 100)}% of days are present (monthly sums only for complete months); peak = maximum and mean of daily peaks.\n"
        f"- **Missing vs zero**: missing observations stay NaN everywhere; Ember zeros are real zeros.\n"
        f"- **Geography**: state names mapped through one canonical table (`data/metadata/state_mapping.csv`); `India Total` and the all-zero `Others` placeholder are excluded from state sums; AMNSIL and DVC are kept separate from states.\n"
        f"- **Weather**: restricted to 2013 onward, kelvin to degC, trailing all-NaN row dropped, implausible UTCI masked, negative radiation clipped to 0 (flagged); detrending = value / centred 365-day mean.\n"
        f"- **Comparisons**: for any period/comparison KPI a prior period is used only if it exists in the data: the same months a year earlier (< 12 months) or the preceding equal span (whole years); otherwise no comparison is shown.\n"
        f"- **Statistics**: Spearman as the primary correlation (robust to outliers); Pearson shown alongside. Trend slopes use OLS with month-of-year effects and HAC standard errors, with Theil-Sen and a drop-2020 variant as robustness checks.")

with tabs[6]:
    for s in facts["limitations"]:
        st.markdown(f"- {s}")

with tabs[7]:
    t = st.selectbox("Table", sorted(dd["table"].unique()), key=ui.wk("dq_table"))
    x = dd[dd["table"] == t].drop(columns="table")
    st.dataframe(x, hide_index=True, width="stretch", height=420)
    ui.download("Download full data dictionary (CSV)", dd, "gridlens_data_dictionary.csv", "dl_dd")
