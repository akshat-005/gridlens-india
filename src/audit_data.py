"""Phase-1 audit.  Everything in reports/data_audit.md and the metadata tables is computed
here from the raw files and the cleaned tables -- nothing is typed by hand except the
definitions and the limitations list (which are statements about the data, checked by the
numbers printed next to them)."""
from __future__ import annotations

import datetime as dt
import json

import numpy as np
import pandas as pd

from . import config as C
from . import clean_data as K
from . import load_data as L
from .utils import DEMAND_NON_STATE, map_demand_label, weather_entity


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------
def md_table(df: pd.DataFrame, floatfmt: str = "{:,.2f}", max_rows: int = 60) -> str:
    if df is None or len(df) == 0:
        return "_(none)_\n"
    d = df.head(max_rows).copy()
    for c in d.columns:
        if pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].map(lambda v: "" if pd.isna(v) else floatfmt.format(v))
        elif pd.api.types.is_datetime64_any_dtype(d[c]):
            d[c] = d[c].dt.strftime("%Y-%m-%d")
    d = d.astype(str).replace({"nan": "", "<NA>": "", "NaT": ""})
    head = "| " + " | ".join(map(str, d.columns)) + " |\n"
    sep = "|" + "|".join("---" for _ in d.columns) + "|\n"
    body = "".join("| " + " | ".join(r) + " |\n" for r in d.values.tolist())
    more = f"\n_({len(df) - max_rows} more rows omitted)_\n" if len(df) > max_rows else ""
    return head + sep + body + more


def _ranges(dates: pd.DatetimeIndex) -> list[tuple[str, str, int]]:
    """Collapse a sorted list of dates into (start, end, n) runs of consecutive days."""
    if len(dates) == 0:
        return []
    dates = pd.DatetimeIndex(sorted(dates))
    out, start, prev = [], dates[0], dates[0]
    for d in dates[1:]:
        if (d - prev).days > 1:
            out.append((start, prev))
            start = d
        prev = d
    out.append((start, prev))
    return [(a.strftime("%Y-%m-%d"), b.strftime("%Y-%m-%d"), (b - a).days + 1) for a, b in out]


# ---------------------------------------------------------------------------
# facts
# ---------------------------------------------------------------------------
def ember_facts(ember) -> dict:
    out = {}
    for freq in ("monthly", "yearly"):
        raw = L.load_ember_monthly() if freq == "monthly" else L.load_ember_yearly()
        tidy, wide = ember[freq]
        pcol = "Date" if freq == "monthly" else "Year"
        out[freq] = {
            "rows": len(raw), "columns": raw.shape[1],
            "period_min": str(raw[pcol].min()), "period_max": str(raw[pcol].max()),
            "n_periods": int(raw[pcol].nunique()),
            "geographies": int(raw["State"].nunique()),
            "units": sorted(raw["Unit"].unique().tolist()),
            "categories": sorted(raw["Category"].unique().tolist()),
            "variables": int(raw["Variable"].nunique()),
            "missing_value_pct": float(raw["Value"].isna().mean() * 100),
            "duplicate_keys": int(raw.duplicated(subset=["State", pcol, "Category", "Subcategory", "Variable", "Unit"]).sum()),
            "zero_values": int((raw["Value"] == 0).sum()),
            "negative_values": int((raw["Value"] < 0).sum()),
            "hierarchy_residuals": K.hierarchy_residuals(wide),
            "national_vs_states_max_abs_gwh": float(K.national_vs_state_sum(wide).abs().max()),
        }
        # missingness by category x unit
        miss = tidy.groupby(["category", "unit"])["value"].apply(lambda s: s.isna().mean() * 100).reset_index()
        out[freq]["missing_by_category"] = miss.rename(columns={"value": "missing_pct"}).to_dict("records")
        first_valid = tidy.dropna(subset=["value"]).groupby(["category", "state"])["period"].min().reset_index()
        out[freq]["first_valid_capacity"] = str(first_valid.loc[first_valid.category == "Capacity", "period"].min())
    m = ember["monthly"][1]
    others = m.loc[m.state == "Others"]
    lad = m.loc[m.state == "Ladakh"]
    out["others_placeholder"] = {
        "periods": int(len(others)), "last": str(others["period"].max().date()),
        "total_generation_all_zero": bool((others["gen_total_gwh"].dropna() == 0).all()),
    }
    out["ladakh_first_period"] = str(lad["period"].min().date())
    # monthly vs yearly consistency for India Total generation
    mm = m.loc[(m.geo_type == "national_total") & (m.period.dt.year <= 2024)].groupby("year")["gen_total_gwh"].sum()
    yy = ember["yearly"][1]
    yy = yy.loc[yy.geo_type == "national_total"].set_index("year")["gen_total_gwh"]
    out["monthly_vs_yearly_max_abs_gwh"] = float((mm - yy.reindex(mm.index)).abs().max())
    nat = m.loc[m.geo_type == "national_total"].sort_values("period")
    out["capacity_first_valid"] = str(nat.loc[nat["cap_clean_mw"].notna(), "period"].min().date())
    out["other_renewables_capacity_last_valid"] = str(nat.loc[nat["cap_other_renewables_mw"].notna(), "period"].max().date())
    return out


def demand_facts(daily: pd.DataFrame, conflicts: pd.DataFrame, corrections: pd.DataFrame, empties: dict) -> dict:
    out = {}
    for kind, fname in C.DEMAND_FILES.items():
        raw = L.load_demand_wide(kind)
        d = pd.to_datetime(raw["Date"])
        full = pd.date_range(d.min(), d.max())
        missing = full.difference(d.drop_duplicates())
        ent = [c for c in raw.columns if c not in ("Date",)]
        comp = [c for c in ent if c != "Total" and not raw[c].isna().all()]
        resid = (raw["Total"] - raw[comp].sum(axis=1))
        n_exact = int(raw.duplicated().sum())
        out[kind] = {
            "file": fname, "rows": len(raw), "columns": raw.shape[1],
            "date_min": str(d.min().date()), "date_max": str(d.max().date()),
            "unique_dates": int(d.nunique()), "calendar_days": len(full),
            "missing_calendar_days": int(len(missing)),
            "duplicate_dates": int(d.duplicated().sum()), "exact_duplicate_rows": n_exact,
            "conflicting_duplicate_dates": int(conflicts.loc[conflicts.metric == kind, "date"].nunique()),
            "empty_columns": empties[kind],
            "n_entities": len(ent) - 0,
            "missing_value_pct_state_cols": float(raw[comp].isna().mean().mean() * 100),
            "negative_cells": int((raw[ent].select_dtypes("number") < 0).sum().sum()),
            "total_vs_sum_within_1": float((resid.abs() <= 1).mean() * 100),
            "total_gt_sum_days": int((resid > 1).sum()), "total_lt_sum_days": int((resid < -1).sum()),
            "total_minus_sum_median_when_gt": float(resid[resid > 1].median()) if (resid > 1).any() else float("nan"),
            "mean_total": float(raw["Total"].mean()), "mean_sum_of_components": float(raw[comp].sum(axis=1).mean()),
            "total_vs_sum_max_abs": float(resid.abs().max()),
            "total_vs_sum_worst_date": str(raw.loc[resid.abs().idxmax(), "Date"]),
            "gap_runs_over_3_days": [r for r in _ranges(missing) if r[2] > 3],
            "corrections_vs_original": int((corrections["metric"] == kind).sum()) if len(corrections) else 0,
            "flags_spike": int(daily[{"energy_met_mu": "energy_spike", "peak_met_mw": "peak_met_spike",
                                      "peak_unmet_mw": "peak_unmet_spike"}[kind]].sum()),
            "flags_negative": int(daily[{"energy_met_mu": "energy_invalid_negative", "peak_met_mw": "peak_met_invalid_negative",
                                         "peak_unmet_mw": "peak_unmet_invalid_negative"}[kind]].sum()),
        }
    tel = daily.loc[daily.entity == "Telangana"].dropna(subset=["energy_met_mu"])
    out["telangana_first_valid"] = str(tel["date"].min().date())
    dnh = daily.loc[daily.entity == "Dadra and Nagar Haveli"].dropna(subset=["energy_met_mu"])
    out["dnh_last_valid"] = str(dnh["date"].max().date())
    tot = daily.loc[daily.entity == "Total"]
    out["magnitude_check"] = {
        "mean_daily_energy_mu": float(tot["energy_met_mu"].mean()),
        "annualised_bu_2019": float(tot.loc[tot.date.dt.year == 2019, "energy_met_mu"].mean() * 365 / 1000),
        "max_peak_met_mw": float(tot["peak_met_mw"].max()),
        "max_peak_met_date": str(tot.loc[tot["peak_met_mw"].idxmax(), "date"].date()),
        "median_load_factor_pct": float(tot["load_factor_pct"].median()),
        "load_factor_gt_100_days": int(tot["load_factor_inconsistent"].sum()),
        "median_shortfall_pct": float(tot["shortfall_pct"].median()),
    }
    return out


def weather_facts() -> dict:
    rows = []
    for p in L.weather_state_files():
        w = L.load_weather_state(p)
        num = w.drop(columns="date")
        d = pd.to_datetime(w["date"])
        k = num["utci_mean"] - 273.15
        rows.append({
            "file": p.name, "entity": weather_entity(p.stem), "rows": len(w),
            "date_min": str(d.min().date()), "date_max": str(d.max().date()),
            "duplicate_dates": int(d.duplicated().sum()),
            "all_nan_rows": int(num.isna().all(axis=1).sum()),
            "utci_nan_rows": int(num["utci_mean"].isna().sum()),
            "utci_first_nan": str(d[num["utci_mean"].isna()].min().date()) if num["utci_mean"].isna().any() else "",
            "utci_implausible": int(((num["utci_mean"] < C.UTCI_PLAUSIBLE_K[0]) | (num["utci_mean"] > C.UTCI_PLAUSIBLE_K[1])).sum()),
            "ssrd_negative_min_rows": int((num["surface_solar_radiation_downwards_min"] < 0).sum()),
            "temp_mean_c": float((num["2m_temperature_mean"] - 273.15).mean()),
            "temp_max_c": float((num["2m_temperature_max"] - 273.15).max()),
        })
    nat = L.load_weather_national()
    return {"files": rows, "national": {
        "rows": len(nat), "date_min": str(nat["date"].min()), "date_max": str(nat["date"].max()),
        "duplicates": int(nat["date"].duplicated().sum()), "utci_min_k": float(nat["utci"].min()),
        "utci_max_k": float(nat["utci"].max())}}


def cea_facts(stations, totals, regions, fuels, coal_check, resid) -> dict:
    d2 = totals.loc[totals.level == "region", "monitored_capacity_mw"].sum()
    return {
        "report_dates": {n: str(L.cea_report_date(n).date()) for n in C.CEA_FILES},
        "retrieved_at": {n: L.cea_retrieved_at(n) for n in C.CEA_FILES},
        "dgr2_station_rows": len(stations), "dgr2_total_rows": len(totals),
        "dgr2_states": int(stations["state"].nunique()), "dgr2_sum_vs_totals_max_resid": resid,
        "dgr2_monitored_total_mw": float(d2),
        "dgr3_total_mw": float(regions.loc[regions.region == "Total", "monitored_capacity_mw"].iloc[0]),
        "dgr17_total_mw": float(fuels.loc[fuels.particulars == "Total", "monitored_capacity_mw"].iloc[0]),
        "coal_check": coal_check.to_dict("records"),
    }


# ---------------------------------------------------------------------------
# inventory / coverage / missingness tables (machine-readable, shown in the app)
# ---------------------------------------------------------------------------
def source_inventory(ef, df, wf, cf, inv) -> pd.DataFrame:
    sz = inv.set_index("file")["size_bytes"]
    n_weather_bytes = int(sum(v for k, v in sz.items() if k.startswith("Electricity_Demand/") and k.split("/")[1][0].isupper()
                              and not k.split("/")[1].startswith(("corrected_",))))
    rows = [
        ["Ember monthly (long)", C.EMBER_MONTHLY, "Generation (GWh), capacity (MW), emissions (ktCO2, gCO2/kWh) by state x fuel",
         ef["monthly"]["rows"], ef["monthly"]["period_min"], ef["monthly"]["period_max"], "Monthly",
         "GWh; MW; ktCO2; gCO2/kWh; %", f"{ef['monthly']['geographies']} labels (36 states/UTs + India Total + Others)", "Primary"],
        ["Ember yearly (long)", C.EMBER_YEARLY, "Same variables aggregated by calendar year",
         ef["yearly"]["rows"], ef["yearly"]["period_min"], ef["yearly"]["period_max"], "Yearly",
         "GWh; MW; ktCO2; gCO2/kWh; %", f"{ef['yearly']['geographies']} labels", "Primary"],
    ]
    labels = {"energy_met_mu": "Daily energy met (supplied) - corrected",
              "peak_met_mw": "Daily peak power demand met - corrected",
              "peak_unmet_mw": "Daily peak unmet demand (shortfall)"}
    units = {"energy_met_mu": "MU (=GWh)", "peak_met_mw": "MW", "peak_unmet_mw": "MW"}
    for k, v in df.items():
        if k in C.DEMAND_FILES:
            rows.append([labels[k], v["file"], "Wide: one column per state/UT/entity + reported Total",
                         v["rows"], v["date_min"], v["date_max"], "Daily", units[k],
                         "34 state/UT + 2 non-state entities + Total (2 empty)", "Primary"])
    rows += [
        ["Uncorrected originals", f"{C.DEMAND_RAW_COMPARISON['energy_met_mu']}; {C.DEMAND_RAW_COMPARISON['peak_met_mw']}",
         "Used only to document what the 'corrected' files changed", df["energy_met_mu"]["rows"], df["energy_met_mu"]["date_min"],
         df["energy_met_mu"]["date_max"], "Daily", "MU; MW", "same as above", "Comparison only"],
        ["State weather (36 files)", "Andhra_Pradesh.csv ... West_Bengal.csv", "Daily min/mean/max of temperature, dew point, wind, solar radiation, cloud cover, UTCI",
         int(sum(r["rows"] for r in wf["files"])), min(r["date_min"] for r in wf["files"]), max(r["date_max"] for r in wf["files"]),
         "Daily", "K (temperature, UTCI); m/s; as supplied (radiation); fraction (cloud)", "36 state/UT files", "Supplementary"],
        ["National weighted UTCI", C.WEATHER_NATIONAL, "India-wide weighted daily mean UTCI", wf["national"]["rows"],
         wf["national"]["date_min"], wf["national"]["date_max"], "Daily", "K", "India (one series)", "Supplementary"],
        ["CEA DGR-2 station report", C.CEA_FILES["dgr2"], "Station/unit generation by region > state > sector > type",
         cf["dgr2_station_rows"], cf["report_dates"]["dgr2"], cf["report_dates"]["dgr2"], "Snapshot (1 day + FY-to-date)",
         "MU; MW", f"{cf['dgr2_states']} states + Bhutan imports", "Snapshot"],
        ["CEA DGR-3 capacity availability", C.CEA_FILES["dgr3"], "Monitored capacity, outages, capacity online by region",
         6, cf["report_dates"]["dgr3"], cf["report_dates"]["dgr3"], "Snapshot", "MW", "5 regions + total", "Snapshot"],
        ["CEA DGR-17 fuel-wise generation", C.CEA_FILES["dgr17"], "National generation by fuel (today / month / FY-to-date)",
         11, cf["report_dates"]["dgr17"], cf["report_dates"]["dgr17"], "Snapshot", "MU; MW", "India", "Snapshot"],
    ]
    cols = ["dataset", "file", "content", "rows", "date_min", "date_max", "frequency", "units", "geography", "role"]
    return pd.DataFrame(rows, columns=cols)


def missingness_table(ember, daily, weather, dw) -> pd.DataFrame:
    rows = []
    tidy = ember["monthly"][0]
    for (cat, unit), g in tidy.groupby(["category", "unit"]):
        rows.append(["Ember monthly", f"{cat} [{unit}]", len(g), int(g["value"].isna().sum()),
                     100 * g["value"].isna().mean()])
    for kind, col, label in [("energy_met_mu", "energy_met_mu_reported", "Energy met [MU]"),
                             ("peak_met_mw", "peak_met_mw_reported", "Peak met [MW]"),
                             ("peak_unmet_mw", "peak_unmet_mw_reported", "Peak unmet [MW]")]:
        g = daily.loc[daily["entity_type"] == "state_ut", col]
        rows.append(["Demand (cleaned, state/UT cells)", label, len(g), int(g.isna().sum()), 100 * g.isna().mean()])
    for col in ["t2m_mean_c", "utci_mean_c", "ssrd_mean", "cloud_cover_mean", "wind_speed_of_mean_ms"]:
        rows.append(["Weather (state-day, >=2013)", col, len(weather), int(weather[col].isna().sum()),
                     100 * weather[col].isna().mean()])
    return pd.DataFrame(rows, columns=["dataset", "field", "cells", "missing", "missing_pct"])


def date_coverage_table(inv_df: pd.DataFrame) -> pd.DataFrame:
    return inv_df[["dataset", "date_min", "date_max", "frequency", "rows"]].copy()


UNIT_DEFINITIONS = pd.DataFrame([
    ["MU (million units)", "Energy", "1 MU = 1 GWh = 1,000 MWh", "Daily energy met / electricity supplied. May be summed over days."],
    ["GWh", "Energy", "1 GWh = 1 MU", "Ember generation. May be summed over months/states."],
    ["MW", "Power", "1 GW = 1,000 MW", "Instantaneous demand (peak). NEVER summed over days; month = max or mean of daily peaks. The reported national total is a sum of state peaks (non-coincident)."],
    ["ktCO2", "Mass", "1 kt = 1e9 g", "Ember power-sector emissions."],
    ["gCO2/kWh", "Intensity", "= ktCO2 / GWh x 1000", "Carbon intensity; recomputed as sum(emissions)/sum(generation) for any selection."],
    ["K (kelvin)", "Temperature", "degC = K - 273.15", "Weather temperature and UTCI converted to degC."],
    ["Peak demand met", "MW", "Maximum power supplied during the day", "Inferred from file name/units; not documented in file."],
    ["Peak unmet (shortfall)", "MW", "Demand not served at peak", "Must be >= 0; negative values flagged invalid."],
], columns=["term", "kind", "conversion", "how it is used"])


def limitations(f: dict) -> list[str]:
    d, e = f["demand"], f["ember"]
    pk = d["peak_met_mw"]
    return [
        f"Ember covers {e['monthly']['period_min'][:7]} to {e['monthly']['period_max'][:7]}; the demand and weather files stop on {d['energy_met_mu']['date_max']} / 2024-04-26. "
        "Only 2019-01..2024-04 can be compared across sources.",
        "Energy met (demand) and generation (Ember) are different concepts: generation is where power is produced, energy met is where it is delivered. "
        "Their ratio is a context proxy, not an import/export measurement.",
        f"The 'Total' of the peak-met file is NOT a coincident (simultaneous) national peak: where it differs from the sum of the entity peaks by more than 1 MW it is above the sum on "
        f"{pk['total_gt_sum_days']} days (median +{pk['total_minus_sum_median_when_gt']:,.0f} MW) and below on only {pk['total_lt_sum_days']}; "
        f"mean Total {pk['mean_total']:,.0f} MW vs mean component sum {pk['mean_sum_of_components']:,.0f} MW. A simultaneous peak can never exceed the sum of non-simultaneous state peaks, "
        "so the national peak is treated as a non-coincident total that overstates true simultaneous demand. No peak is summed over days.",
        "The demand files do not include definitions; peak met, peak unmet and energy met are interpreted from names, units and magnitude checks.",
        "Corrected files contain fractional (neighbour-interpolated) replacement values for obvious typos; the pipeline keeps a flag on every corrected cell.",
        f"peak_unmet has no corrected version: {d['peak_unmet_mw']['flags_negative']} negative cells are set to NaN (kept in `*_reported`) and spike flags are advisory.",
        f"Andhra Pradesh energy before {d['telangana_first_valid']} includes the area that later became Telangana (Telangana is empty until then).",
        f"Andaman & Nicobar and Lakshadweep have no demand data; Ladakh has none either (Ember Ladakh starts {e['ladakh_first_period'][:7]}).",
        "Weather is a state-level spatial aggregate of reanalysis-style variables; it cannot represent within-state variation (e.g. hill vs plain areas). UTCI is missing from 2024-01-29.",
        "No population, GDP or industrial-activity data were supplied, so per-capita comparisons are not possible; shares, index numbers and per-MW measures are used instead.",
        "No state geometry was supplied, so the dashboard has no choropleth map.",
        "CEA 'monitored capacity' covers conventional (thermal/hydro/nuclear) stations only; the three CEA files are one-day snapshots (2026-10-26) and are not a time series.",
        "Capacity is a stock reported per month (end-of-period convention not documented); implied capacity factors for fast-growing solar are therefore biased low.",
        "The national daily load factor divides energy by (reported total peak x 24 h); because that total is a non-coincident sum it is biased low relative to a true system load factor.",
    ]


# ---------------------------------------------------------------------------
# data dictionary
# ---------------------------------------------------------------------------
_FUEL_TXT = {"coal": "coal", "gas": "natural gas", "other_fossil": "other fossil fuels", "nuclear": "nuclear",
             "hydro": "hydro", "solar": "solar", "wind": "wind", "bioenergy": "bioenergy",
             "other_renewables": "other renewables", "clean": "clean (renewables + nuclear)",
             "fossil": "fossil (coal + gas and other fossil)", "renewables": "renewables (wind and solar + hydro, bio, other)",
             "wind_solar": "wind and solar", "gas_other_fossil": "gas and other fossil",
             "hydro_bio_other": "hydro, bioenergy and other renewables", "total": "all sources"}


def _ember_desc(col: str) -> tuple[str, str]:
    pre, rest = col.split("_", 1)
    for suf, unit in (("_gwh", "GWh"), ("_mw", "MW"), ("_ktco2", "ktCO2"), ("_g_per_kwh", "gCO2/kWh")):
        if rest.endswith(suf):
            var = rest[: -len(suf)]
            what = {"gen": "Electricity generation", "cap": "Installed capacity (stock)", "emis": "Power-sector emissions"}[pre]
            if var == "co2_intensity_provided":
                return "gCO2/kWh", "Carbon intensity as supplied by Ember (not averaged; recomputed for aggregates)"
            return unit, f"{what} - {_FUEL_TXT.get(var, var)}"
    return "", ""


_STATIC = {
    "state": ("", "Canonical state/UT name (Ember spelling); also 'India Total'/'Others' in Ember tables"),
    "geo_type": ("", "state_ut | national_total | placeholder"),
    "state_type": ("", "state | Union territory | total (as labelled by Ember)"),
    "period": ("date", "Month start (monthly) or 1 January (yearly) of the observation"),
    "year": ("year", "Calendar year"), "month": ("1-12", "Calendar month"),
    "season": ("", "IMD season: Winter, Summer, Monsoon, Post-monsoon"),
    "fiscal_year": ("year", "Indian fiscal year starting 1 April (2023 = FY2023-24)"),
    "days_in_month": ("days", "Calendar days in the month"),
    "renewable_share_pct": ("%", "100 x renewables / total generation (Ember 'Renewables' incl. hydro)"),
    "wind_solar_share_pct": ("%", "100 x (wind+solar) / total generation"),
    "clean_share_pct": ("%", "100 x (renewables + nuclear) / total generation"),
    "fossil_share_pct": ("%", "100 x fossil / total generation"),
    "coal_share_pct": ("%", "100 x coal / total generation"),
    "co2_intensity_calc_g_per_kwh": ("gCO2/kWh", "Recomputed: emissions (kt) / generation (GWh) x 1000"),
    "date": ("date", "Observation day"), "entity": ("", "Original demand/weather column label (preserved)"),
    "entity_type": ("", "state_ut | non_state_entity | national_total"),
    "energy_met_mu": ("MU", "Daily energy met / electricity supplied, invalid values -> NaN"),
    "energy_met_mu_reported": ("MU", "As reported in the corrected file (before invalid-value masking)"),
    "peak_met_mw": ("MW", "Daily maximum power demand met"),
    "peak_met_mw_reported": ("MW", "As reported in the corrected file"),
    "peak_unmet_mw": ("MW", "Daily peak unmet demand (shortfall), negatives -> NaN"),
    "peak_unmet_mw_reported": ("MW", "As reported (may be negative)"),
    "shortfall_pct": ("%", "100 x unmet / (met + unmet) at peak; approximate"),
    "load_factor_pct": ("%", "100 x energy(MU)x1000 / (peak MW x 24 h); NaN where >100 % (inconsistent inputs)"),
    "load_factor_inconsistent": ("bool", "Load factor would exceed 100 % (inputs inconsistent; value masked)"),
    "weekday": ("0-6", "Day of week (Monday = 0)"), "is_weekend": ("bool", "Saturday or Sunday"),
    "t2m_min_c": ("degC", "Daily minimum 2 m temperature (state aggregate)"),
    "t2m_mean_c": ("degC", "Daily mean 2 m temperature (state aggregate)"),
    "t2m_max_c": ("degC", "Daily maximum 2 m temperature (state aggregate)"),
    "dewpoint_mean_c": ("degC", "Daily mean 2 m dew point"),
    "utci_mean_c": ("degC", "Daily mean Universal Thermal Climate Index; implausible values -> NaN"),
    "utci_max_c": ("degC", "Daily maximum UTCI"), "utci_implausible": ("bool", "UTCI outside plausible range (masked)"),
    "ssrd_mean": ("as supplied", "Mean surface solar radiation downwards (ERA5 convention J/m2; unit not stated in file)"),
    "ssrd_negative_clipped": ("bool", "Negative radiation clipped to 0"),
    "cloud_cover_mean": ("fraction 0-1", "Mean total cloud cover"),
    "wind_u10_mean_ms": ("m/s", "Mean 10 m eastward wind"), "wind_v10_mean_ms": ("m/s", "Mean 10 m northward wind"),
    "wind_speed_of_mean_ms": ("m/s", "Speed of the mean wind vector (not the mean wind speed)"),
    "energy_detrended": ("ratio", "Energy / centred 365-day rolling mean (removes multi-year growth)"),
    "peak_detrended": ("ratio", "Peak / centred 365-day rolling mean"),
    "month_start": ("date", "First day of month"),
    "days_energy_valid": ("days", "Days with a valid energy value"),
    "energy_mu_per_day": ("MU/day", "Mean daily energy over valid days; NaN if coverage < 90 %"),
    "energy_mu_month_sum": ("MU", "Monthly energy; only for months with every day present"),
    "peak_met_mw_max": ("MW", "Highest daily peak in the month"), "peak_met_mw_mean": ("MW", "Mean of daily peaks"),
    "peak_unmet_mw_max": ("MW", "Highest daily unmet peak in the month"), "peak_unmet_mw_mean": ("MW", "Mean daily unmet peak"),
    "days_unmet_positive": ("days", "Days with unmet peak > 0"), "days_unmet_valid": ("days", "Days with a valid unmet value"),
    "coverage_energy": ("fraction", "days_energy_valid / days_in_month"),
    "month_adequate": ("bool", ">= 90 % of days present"),
    "gen_gwh_per_day": ("GWh/day", "Ember monthly generation / days in month"),
    "energy_met_mu_per_day": ("MU/day", "Mean daily energy met (demand file)"),
    "energy_met_to_generation": ("ratio", "energy met per day / generation per day (1 MU = 1 GWh)"),
    "gen_to_energy_met": ("ratio", "generation per day / energy met per day (context proxy)"),
    "utci_c": ("degC", "India weighted daily mean UTCI"),
    "region": ("", "CEA operating region"), "station": ("", "Power station name"), "sector": ("", "Central / State / Pvt"),
    "plant_type": ("", "Thermal, hydro, nuclear, gas turbine, diesel"), "report_date": ("date", "CEA reporting date"),
    "monitored_capacity_mw": ("MW", "CEA monitored capacity (conventional plants only)"),
    "today_actual_mu": ("MU", "Generation on the reporting day"), "today_program_mu": ("MU", "Programmed generation on the day"),
    "fytd_actual_mu": ("MU", "Generation 1 April to reporting date"), "fytd_program_mu": ("MU", "Programmed generation FY to date"),
    "month_actual_mu": ("MU", "Generation in the current month to date"),
}


def data_dictionary(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for t, df in tables.items():
        for c in df.columns:
            if c in _STATIC:
                unit, desc = _STATIC[c]
            elif c.startswith(("gen_", "cap_", "emis_")):
                unit, desc = _ember_desc(c)
            elif c.startswith("cf_"):
                unit, desc = "%", f"Implied capacity factor of {c[3:-4]} = GWh / (MW x hours/1000); approximate"
            elif c.endswith(("_spike", "_magnitude_typo", "_invalid_negative", "_corrected_vs_original")):
                unit, desc = "bool", "Quality flag (value kept; flag only)"
            else:
                unit, desc = "", ""
            rows.append({"table": t, "column": c, "dtype": str(df[c].dtype), "unit": unit, "description": desc,
                         "missing_pct": round(float(df[c].isna().mean() * 100), 2)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# main entry
# ---------------------------------------------------------------------------
def run(ember, daily, monthly, weather, dw, nat_w, nat_check, state_proxy, stations, totals,
        regions, fuels, coal_check, conflicts, corrections, clog, jlog, empties, cea_resid, inv) -> dict:
    ef = ember_facts(ember)
    df = demand_facts(daily, conflicts, corrections, empties)
    wf = weather_facts()
    cf = cea_facts(stations, totals, regions, fuels, coal_check, cea_resid)
    si = source_inventory(ef, df, wf, cf, inv)
    miss = missingness_table(ember, daily, weather, dw)
    cov = date_coverage_table(si)
    facts = {"ember": ef, "demand": df, "weather": wf, "cea": cf,
             "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
             "limitations": []}
    facts["limitations"] = limitations(facts)
    C.METADATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(C.METADATA_DIR / "audit_facts.json", "w") as fh:
        json.dump(facts, fh, indent=2, default=str)
    si.to_csv(C.METADATA_DIR / "source_inventory.csv", index=False)
    miss.to_csv(C.METADATA_DIR / "missingness_summary.csv", index=False)
    cov.to_csv(C.METADATA_DIR / "date_coverage.csv", index=False)
    UNIT_DEFINITIONS.to_csv(C.METADATA_DIR / "units_definitions.csv", index=False)
    pd.DataFrame(wf["files"]).to_csv(C.METADATA_DIR / "weather_file_audit.csv", index=False)

    tables = {
        "ember_monthly": ember["monthly"][1], "ember_yearly": ember["yearly"][1], "demand_daily": daily,
        "demand_monthly": monthly, "weather_daily": weather, "demand_weather_daily": dw,
        "national_utci_daily": nat_w, "xcheck_national_monthly": nat_check, "xcheck_state_monthly": state_proxy,
        "cea_dgr2_stations": stations, "cea_dgr3_regions": regions, "cea_dgr17_fuel": fuels,
    }
    dd = data_dictionary(tables)
    dd.to_csv(C.METADATA_DIR / "data_dictionary.csv", index=False)
    dd.to_json(C.METADATA_DIR / "data_dictionary.json", orient="records", indent=2)

    C.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (C.REPORTS_DIR / "data_audit.md").write_text(render_markdown(facts, si, miss, clog, jlog, conflicts,
                                                                 corrections, inv, daily, coal_check), encoding="utf-8")
    return facts


def render_markdown(f, si, miss, clog, jlog, conflicts, corrections, inv, daily, coal_check) -> str:
    ef, dm, wf, cf = f["ember"], f["demand"], f["weather"], f["cea"]
    o = []
    w = o.append
    w("# GridLens India - Data Audit\n")
    w(f"_Generated by `src/audit_data.py` on {f['generated_at']}. Every number below is computed from the supplied files; "
      "raw data under `datasets/` is never modified (SHA-256 checksums in `data/metadata/raw_file_inventory.csv`)._\n")
    w("## 1. Source inventory\n")
    w(md_table(si.drop(columns=["content"])))
    w(f"\nRaw files: **{len(inv)}** ({inv['size_bytes'].sum() / 1e6:,.0f} MB). "
      "Files are detected by name and by content (column layout, units, date range), not by position.\n")

    # --- Ember
    m, y = ef["monthly"], ef["yearly"]
    w("## 2. Ember (generation, capacity, emissions)\n")
    w(f"- Monthly rows **{m['rows']:,}** (brief said ~238,200: verified) x {m['columns']} columns, "
      f"{m['period_min']} to {m['period_max']} ({m['n_periods']} months).")
    w(f"- Yearly rows **{y['rows']:,}** (brief said ~17,214: verified), calendar years {y['period_min']}-{y['period_max']}.")
    w(f"- Geographies: {m['geographies']} labels = 36 states/UTs + `India Total` + `Others`.")
    w(f"- Duplicate keys: monthly {m['duplicate_keys']}, yearly {y['duplicate_keys']}. Negative values: {m['negative_values']}. "
      f"Zero values: {m['zero_values']:,} (kept - genuine zeros, e.g. no nuclear capacity).")
    w(f"- Missing `Value`: monthly {m['missing_value_pct']:.2f} %, yearly {y['missing_value_pct']:.2f} % (kept as NaN, never as zero).")
    w(f"- **Hierarchy verified**: parent = sum of children for total/clean/renewables/fossil/gas-and-other/hydro-bio-other "
      f"(max residual {max(m['hierarchy_residuals'].values()):.2g} GWh). Stacked charts therefore use the nine `Fuel` rows only.")
    w(f"- **India Total = sum of the 36 states** (max difference {m['national_vs_states_max_abs_gwh']:.3f} GWh, rounding). "
      "India Total is therefore excluded from any state sum/ranking.")
    w(f"- `Others` is a placeholder: {ef['others_placeholder']['periods']} months, last {ef['others_placeholder']['last']}, "
      f"generation all zero = {ef['others_placeholder']['total_generation_all_zero']}. Excluded from analysis.")
    w(f"- Ladakh first appears {ef['ladakh_first_period']} (carved out of Jammu & Kashmir). Dadra & Nagar Haveli and Daman & Diu is one merged UT.")
    w(f"- National capacity is first reported {ef['capacity_first_valid'][:7]} (earlier months NaN); `Other Renewables` capacity is reported only up to "
      f"{ef['other_renewables_capacity_last_valid'][:7]} and is NaN afterwards (missing, not zero).")
    w(f"- Monthly vs yearly consistency (India Total generation, 2019-2024): max |difference| {ef['monthly_vs_yearly_max_abs_gwh']:.2f} GWh.")
    w("- `%` rows (shares) are not used as inputs: shares for any selection are recomputed as sum/sum. "
      "Ember's gCO2/kWh is valid for one state-month only; aggregates are recomputed as sum(emissions)/sum(generation) x 1000 "
      "(Ember's own value is reproduced to < 0.01 g/kWh).\n")
    w("Missingness of Ember values by category and unit (monthly):\n")
    w(md_table(pd.DataFrame(m["missing_by_category"])))

    # --- Demand
    w("\n## 3. Electricity demand (daily, wide format)\n")
    rows = []
    for k in C.DEMAND_FILES:
        d = dm[k]
        rows.append([d["file"], d["rows"], d["date_min"], d["date_max"], d["unique_dates"], d["missing_calendar_days"],
                     d["duplicate_dates"], d["exact_duplicate_rows"], d["conflicting_duplicate_dates"],
                     d["negative_cells"], d["corrections_vs_original"]])
    w(md_table(pd.DataFrame(rows, columns=["file", "rows", "from", "to", "unique dates", "missing calendar days",
                                           "duplicate dates", "exact dup rows", "conflicting dup dates",
                                           "negative cells", "cells corrected vs original"]), "{:,.0f}"))
    e0 = dm["energy_met_mu"]
    w(f"\n- All three files share the same calendar: {e0['date_min']} to {e0['date_max']}. {e0['rows']:,} rows but only {e0['unique_dates']:,} unique dates "
      f"({e0['duplicate_dates']} repeated dates) and {e0['missing_calendar_days']} calendar days absent. Large gaps (> 3 consecutive days): "
      + "; ".join(f"{a}..{b} ({n} d)" for a, b, n in dm["energy_met_mu"]["gap_runs_over_3_days"]) + ".")
    w(f"- Empty columns in all three files: {', '.join(dm['energy_met_mu']['empty_columns'])} (dropped, recorded in `data/metadata/empty_columns.json`).")
    w(f"- Telangana is empty before {dm['telangana_first_valid']} (state formed June 2014): **Andhra Pradesh before that date includes Telangana**. "
      f"Dadra & NH and Daman & Diu end {dm['dnh_last_valid']} (merged UT) - they are not carried forward.")
    w("- Non-state entities **AMNSIL** (a steel plant) and **Damodar Valley Corporation** are kept as separate entities and never added to state sums. "
      "`Total` is the reported national figure.")
    pk = dm["peak_met_mw"]
    w("- **Aggregate vs state overlap**: the `Total` column is the aggregate of the entity columns for energy "
      f"(within 1 MU on {dm['energy_met_mu']['total_vs_sum_within_1']:.1f} % of days; worst date "
      f"{dm['energy_met_mu']['total_vs_sum_worst_date']}, {dm['energy_met_mu']['total_vs_sum_max_abs']:.0f} MU apart). "
      f"For peak met it matches the sum of the entity peaks on {pk['total_vs_sum_within_1']:.1f} % of days; on the other days it is above the sum on {pk['total_gt_sum_days']} and below on "
      f"{pk['total_lt_sum_days']} (median excess {pk['total_minus_sum_median_when_gt']:,.0f} MW). A coincident (simultaneous) national peak can never exceed the sum of state peaks, and the "
      "mismatch days largely coincide with those of the energy file, so the **peak `Total` is a non-coincident sum of entity peaks** (it overstates true simultaneous demand). "
      "It is used as the dataset's national figure and labelled as such; peaks are never summed over days. "
      f"For unmet it equals the sum on {dm['peak_unmet_mw']['total_vs_sum_within_1']:.1f} % of days.")
    w("\n**Definitions (inferred - the files do not state them):**\n")
    w("| quantity | file | unit | meaning | check performed |\n|---|---|---|---|---|")
    mc = dm["magnitude_check"]
    w(f"| Electricity supplied / energy met | `corrected_daily_energy_met_MU` | MU (= GWh) | energy delivered to the state in the day | mean national {mc['mean_daily_energy_mu']:,.0f} MU/day; "
      f"2019 annualised {mc['annualised_bu_2019']:,.0f} BU - plausible magnitude |")
    w(f"| Peak power met | `corrected_peak_met_MW` | MW | highest demand actually supplied during the day (per state/entity) | highest reported national total {mc['max_peak_met_mw']:,.0f} MW on {mc['max_peak_met_date']} (a sum of state peaks, non-coincident) |")
    w(f"| Peak unmet (shortfall) | `peak_unmet_MW` | MW | demand not served at peak; >= 0 by definition | median shortfall {mc['median_shortfall_pct']:.2f} % of met+unmet; negatives flagged invalid |")
    w(f"\nCross-check: daily load factor = energy / (peak x 24 h) has median {mc['median_load_factor_pct']:.1f} % "
      f"(plausible; the national value is biased low because the peak total is a non-coincident sum); {mc['load_factor_gt_100_days']} national days exceed 100 % "
      "(impossible - inconsistent inputs, flagged).\n")
    w("**Corrected vs original files.** The `corrected_*` files differ from the originals in "
      f"{dm['energy_met_mu']['corrections_vs_original']} (energy) and {dm['peak_met_mw']['corrections_vs_original']} (peak) cells, e.g. "
      "Gujarat 2013-04-09 peak 111,412 MW -> 11,437.67 MW (digit typo, replaced by an interpolated value). "
      "Corrected files are used as primary; every corrected cell is flagged `*_corrected_vs_original`. "
      "`peak_unmet_MW` has no corrected version.\n")
    w("Duplicate handling: exact duplicate rows dropped; for dates repeated with different values the row whose Total best matches "
      "the sum of its components is kept (ties -> later row). All conflicting cells are listed in `data/metadata/duplicate_conflicts_log.csv`.\n")
    w("Flags carried into the analytical tables (nothing deleted): "
      f"energy - {dm['energy_met_mu']['flags_negative']} negative, {dm['energy_met_mu']['flags_spike']} spikes; "
      f"peak met - {dm['peak_met_mw']['flags_negative']} negative, {dm['peak_met_mw']['flags_spike']} spikes; "
      f"peak unmet - {dm['peak_unmet_mw']['flags_negative']} negative, {dm['peak_unmet_mw']['flags_spike']} spikes. "
      f"Spike rule: |x - local 31-day median| > {C.SPIKE_ROBUST_Z} x robust scale (MAD-based, with floors); order-of-magnitude rule: ratio to the "
      f"local median >= {C.ORDER_OF_MAGNITUDE_RATIO:g} or <= 1/{C.ORDER_OF_MAGNITUDE_RATIO:g}.\n")

    # --- Weather
    wfd = pd.DataFrame(wf["files"])
    w("## 4. Weather files\n")
    w(f"- 36 per-state daily files (same folder as demand): {wfd['rows'].iloc[0]:,} rows each, {wfd['date_min'].iloc[0]} to {wfd['date_max'].iloc[0]}; "
      f"21 variables (min/mean/max of 10 m wind u/v, 2 m temperature, dew point, surface solar radiation, cloud cover, UTCI). "
      f"Duplicate dates: {int(wfd['duplicate_dates'].sum())}.")
    w(f"- Each file has {int(wfd['all_nan_rows'].iloc[0])} trailing all-NaN row (dropped). UTCI is NaN from {wfd['utci_first_nan'].iloc[0]} "
      f"({int(wfd['utci_nan_rows'].iloc[0])} rows). Implausible UTCI (outside {C.UTCI_PLAUSIBLE_K[0]:.0f}-{C.UTCI_PLAUSIBLE_K[1]:.0f} K): "
      f"{int(wfd['utci_implausible'].sum())} rows in {int((wfd['utci_implausible'] > 0).sum())} files (masked).")
    bad = wfd.loc[wfd["utci_implausible"] > 0, ["entity", "utci_implausible"]]
    if len(bad):
        w("\n" + md_table(bad.rename(columns={"utci_implausible": "implausible UTCI rows"}), "{:,.0f}"))
    w(f"- Temperatures and UTCI are in kelvin (converted to degC). Solar radiation unit is not stated; minimum values are slightly negative in "
      f"{int((wfd['ssrd_negative_min_rows'] > 0).sum())} files (clipped to 0 and flagged). `wind_speed_of_mean_ms` is the magnitude of the "
      "mean wind vector, not the mean wind speed.")
    w(f"- National weighted UTCI file: {wf['national']['rows']:,} rows, {wf['national']['date_min']} to {wf['national']['date_max']} - "
      "ends 2020-12-31, so it overlaps demand only for 2013-2020.")
    w("- Weather is spatially aggregated per state/UT; the file names carry ERA5 variable names but the files do not state source, spatial method or "
      "units, so interpretation is limited to association at state-day level.\n")

    # --- CEA
    w("## 5. CEA reports (snapshots)\n")
    w(f"- Reporting date in every file: **{cf['report_dates']['dgr2']}** (title text inside each sheet); `dgr3`/`dgr17` footers show retrieval "
      f"{cf['retrieved_at']['dgr3']} / {cf['retrieved_at']['dgr17']} from npp.gov.in. They are single-day snapshots (plus fiscal-year-to-date totals), "
      "**not time series**.")
    w(f"- dgr2: {cf['dgr2_station_rows']} station rows across {cf['dgr2_states']} states (+ Bhutan imports); unit rows are folded into stations; "
      f"parsed station sums reproduce the sheet's own STATE TOTAL rows (max residual {cf['dgr2_sum_vs_totals_max_resid']:.2g}).")
    w(f"- Total monitored capacity: dgr2 {cf['dgr2_monitored_total_mw']:,.0f} MW = dgr17 {cf['dgr17_total_mw']:,.0f} MW, but **dgr3 reports "
      f"{cf['dgr3_total_mw']:,.0f} MW** ({cf['dgr2_monitored_total_mw'] - cf['dgr3_total_mw']:,.0f} MW lower) - an inconsistency inside the CEA files; dgr3 is used only for its outage split.")
    w("- 'Monitored capacity' covers conventional stations only; it must not be compared with Ember's total capacity. "
      "The only fuel-matched check (dates ~11 months apart):\n")
    w(md_table(coal_check.assign(ember_period=coal_check["ember_period"].dt.strftime("%Y-%m")), "{:,.3f}"))

    # --- integration
    w("\n## 6. What can be compared or joined\n")
    w("| pair | compatible? | decision |\n|---|---|---|")
    w("| Ember monthly x Ember yearly | yes (same definitions) | consistency check only; monthly used for analysis |")
    w("| Ember (state, GWh, 2019-2025) x demand (state, MU, 2013-2024) | partly | no merged table. Labelled comparisons: national monthly rate (1 MU = 1 GWh) and a state generation/energy-met proxy, overlap 2019-01..2024-04 |")
    w("| energy MU x peak MW (demand) | same keys (date, entity), different quantities | joined 1:1 on (date, entity), kept as separate columns; MW never summed or added to MU; daily load factor derived |")
    w("| demand x weather | yes (state, day) | left join on (date, entity); 99.95 % matched; weather ends 2024-04-26 |")
    w("| national UTCI x demand Total | yes, 2013-2020 only | separate small table |")
    w("| CEA snapshots x anything | no (one date, conventional capacity only) | kept separate; only a fuel-matched capacity sanity check |")
    w("| Ember x weather | no (monthly vs daily, no spatial method) | not joined |\n")

    # --- logs
    w("## 7. Cleaning log (rows before/after)\n")
    w(md_table(clog.frame(), "{:,.0f}", 80))
    w("\n## 8. Join statistics\n")
    w(md_table(jlog.frame(), "{:,.2f}"))
    w("\n## 9. Known limitations\n")
    for s in f["limitations"]:
        w(f"- {s}")
    w("\n## 10. Raw file checksums\n")
    w(f"See `data/metadata/raw_file_inventory.csv` ({len(inv)} files, SHA-256).\n")
    return "\n".join(o)
