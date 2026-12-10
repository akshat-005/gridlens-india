"""Cleaning functions.  Every function is pure (DataFrame in -> DataFrame out) and
records what it changed in a ``CleanLog`` so the audit can report row counts
before/after and the reason for every transformation.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import config as C
from .utils import (
    EMBER_NON_STATE, DEMAND_NON_STATE, entity_type, kelvin_to_celsius,
    map_demand_label, normalize_columns, parse_dates,
)


@dataclass
class CleanLog:
    steps: list[dict] = field(default_factory=list)

    def add(self, dataset: str, step: str, before: int | None, after: int | None, detail: str = "") -> None:
        self.steps.append({"dataset": dataset, "step": step, "rows_before": before,
                           "rows_after": after, "detail": detail})

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.steps)

    def collapse(self, prefix: str, label: str) -> None:
        """Replace many per-file entries (e.g. 36 weather files) by one summary row."""
        part = [s for s in self.steps if s["dataset"].startswith(prefix)]
        if not part:
            return
        rest = [s for s in self.steps if not s["dataset"].startswith(prefix)]
        n_bad = sum(int(s["detail"].split()[0]) for s in part if s["detail"][:1].isdigit())
        rest.append({"dataset": label, "step": part[0]["step"], "rows_before": sum(s["rows_before"] or 0 for s in part),
                     "rows_after": sum(s["rows_after"] or 0 for s in part),
                     "detail": f"{len(part)} files; {n_bad} implausible UTCI values -> NaN (all files combined)"})
        self.steps = rest


# ---------------------------------------------------------------------------
# Ember
# ---------------------------------------------------------------------------
_UNIT_SUFFIX = {"GWh": "gwh", "MW": "mw", "ktCO2": "ktco2", "gCO2/kWh": "g_per_kwh"}
_CAT_PREFIX = {"Electricity generation": "gen", "Capacity": "cap", "Power sector emissions": "emis"}
_VAR_SPECIAL = {
    "Total Generation": "total", "Total emissions": "total",
    "CO2 intensity": "co2_intensity_provided",
    "Gas and Other Fossil": "gas_other_fossil",
    "Hydro, Bioenergy and Other Renewables": "hydro_bio_other",
    "Wind and Solar": "wind_solar",
}


def ember_column_name(category: str, variable: str, unit: str) -> str:
    var = _VAR_SPECIAL.get(variable, re.sub(r"[^a-z0-9]+", "_", variable.lower()).strip("_"))
    return f"{_CAT_PREFIX[category]}_{var}_{_UNIT_SUFFIX[unit]}"


def clean_ember(raw: pd.DataFrame, freq: str, log: CleanLog) -> pd.DataFrame:
    """Normalise one Ember long-format file; keep every original label."""
    name = f"ember_{freq}"
    d = normalize_columns(raw)
    n0 = len(d)
    d = d.rename(columns={"state": "state_label_raw", "yoy_pct_change": "yoy_pct", "yoy_absolute_change": "yoy_abs"})
    d["state"] = d["state_label_raw"].str.strip()
    if freq == "monthly":
        d["period"], failed = parse_dates(d["date"], "%Y-%m-%d")
        d = d.drop(columns="date")
        log.add(name, "parse dates", n0, len(d), f"{failed} unparseable dates")
    else:
        d["period"] = pd.to_datetime(d["year"].astype(str) + "-01-01")
        d["year"] = d["year"].astype(int)
        log.add(name, "build year-start date", n0, len(d), "yearly rows keyed by calendar year")
    key = ["state", "period", "category", "subcategory", "variable", "unit"]
    n_dup = int(d.duplicated(subset=key).sum())
    d = d.drop_duplicates(subset=key, keep="first")
    log.add(name, "drop duplicate keys", n0, len(d), f"{n_dup} duplicate (state, period, variable, unit) keys")
    d["geo_type"] = d["state"].map(EMBER_NON_STATE).fillna("state_ut")
    d["value_missing"] = d["value"].isna()
    log.add(name, "flag missing values", len(d), len(d),
            f"{int(d['value_missing'].sum())} NaN values kept as NaN (not zero)")
    return d.reset_index(drop=True)


def ember_to_wide(tidy: pd.DataFrame) -> pd.DataFrame:
    """Absolute-unit variables only (GWh, MW, ktCO2, gCO2/kWh) as one wide row per
    (state, period).  '%' rows are shares that are recomputed from sums instead."""
    d = tidy.loc[tidy["unit"] != "%"].copy()
    d["col"] = [ember_column_name(c, v, u) for c, v, u in zip(d["category"], d["variable"], d["unit"])]
    idx = ["state", "geo_type", "state_type", "period"]
    wide = d.pivot(index=idx, columns="col", values="value")
    wide.columns.name = None
    wide = wide.reset_index().sort_values(["state", "period"]).reset_index(drop=True)
    return wide


EMBER_HIERARCHY_CHECKS = {
    # parent = sum(children)   (Ember's own aggregate definitions, verified in the audit)
    "gen_total_gwh": ["gen_clean_gwh", "gen_fossil_gwh"],
    "gen_clean_gwh": ["gen_renewables_gwh", "gen_nuclear_gwh"],
    "gen_renewables_gwh": ["gen_wind_solar_gwh", "gen_hydro_bio_other_gwh"],
    "gen_fossil_gwh": ["gen_coal_gwh", "gen_gas_other_fossil_gwh"],
    "gen_gas_other_fossil_gwh": ["gen_gas_gwh", "gen_other_fossil_gwh"],
    "gen_hydro_bio_other_gwh": ["gen_hydro_gwh", "gen_bioenergy_gwh", "gen_other_renewables_gwh"],
}


def hierarchy_residuals(wide: pd.DataFrame) -> dict[str, float]:
    """Max |parent - sum(children)| over rows where parent and all children exist."""
    out = {}
    for parent, kids in EMBER_HIERARCHY_CHECKS.items():
        if parent not in wide or not all(k in wide for k in kids):
            continue
        sub = wide[[parent, *kids]].dropna()
        out[parent] = float((sub[parent] - sub[kids].sum(axis=1)).abs().max()) if len(sub) else float("nan")
    return out


def national_vs_state_sum(wide: pd.DataFrame, col: str = "gen_total_gwh") -> pd.Series:
    """India Total minus the sum of the 36 state/UT rows, per period (Others excluded:
    it is an all-zero placeholder)."""
    nat = wide.loc[wide.geo_type == "national_total"].set_index("period")[col]
    states = wide.loc[wide.geo_type == "state_ut"].groupby("period")[col].sum(min_count=1)
    return (nat - states).dropna()


# ---------------------------------------------------------------------------
# Demand (wide -> tidy long)
# ---------------------------------------------------------------------------
ABS_FLOOR = {"energy_met_mu": 0.5, "peak_met_mw": 5.0, "peak_unmet_mw": 50.0}


def _choose_duplicate_rows(df: pd.DataFrame, comp_cols: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Resolve repeated dates.  Exact duplicates are dropped.  For conflicting
    duplicates keep the row whose reported Total best matches the sum of its
    components (ties -> the later row); every conflicting cell is logged."""
    value_cols = comp_cols + ["Total"]
    exact = df.duplicated(subset=["date", *value_cols], keep="first")
    d = df.loc[~exact]
    conflict_dates = d.loc[d["date"].duplicated(keep=False), "date"].unique()
    d = d.assign(_resid=(d["Total"] - d[comp_cols].sum(axis=1)).abs())
    conflict_log = []
    keep_idx = []
    for dt, g in d.groupby("date", sort=False):
        if len(g) == 1:
            keep_idx.append(g.index[0])
            continue
        best = g.sort_values("_resid", kind="stable").index[0]
        # ties on residual -> later row
        tied = g.index[np.isclose(g["_resid"], g.loc[best, "_resid"])]
        best = tied[-1]
        keep_idx.append(best)
        for col in value_cols:
            vals = g[col].to_numpy()
            if not np.allclose(vals, vals[0], equal_nan=True):
                for i, v in zip(g.index, vals):
                    conflict_log.append({"date": dt, "entity": col, "src_row": int(g.loc[i, "src_row"]),
                                         "value": v, "kept": bool(i == best)})
    kept = d.loc[keep_idx].drop(columns="_resid").sort_values("date").reset_index(drop=True)
    return kept, pd.DataFrame(conflict_log), int(exact.sum()), len(conflict_dates)


def local_spike_flags(s: pd.Series, kind: str) -> pd.DataFrame:
    """Robust spike screen against a centred 31-day rolling median.

    ``spike`` : |x - median| > Z * max(1.4826*MAD, 5 % of |median|, absolute floor)
    ``magnitude_typo`` : ratio to the local median >= 5 or <= 1/5 (met series only)
    Nothing is removed; flags are carried through to the analytical tables.
    """
    s = s.dropna()
    if len(s) < 15:
        return pd.DataFrame({"spike": False, "magnitude_typo": False}, index=s.index)
    roll = s.rolling(f"{C.SPIKE_WINDOW_DAYS}D", center=True, min_periods=7)
    med = roll.median()
    mad = (s - med).abs().rolling(f"{C.SPIKE_WINDOW_DAYS}D", center=True, min_periods=7).median()
    scale = np.maximum.reduce([1.4826 * mad.to_numpy(), 0.05 * med.abs().to_numpy(),
                               np.full(len(s), ABS_FLOOR[kind])])
    spike = (s - med).abs() > C.SPIKE_ROBUST_Z * pd.Series(scale, index=s.index)
    ratio = s / med.where(med > 0)
    typo = ((ratio >= C.ORDER_OF_MAGNITUDE_RATIO) | (ratio <= 1 / C.ORDER_OF_MAGNITUDE_RATIO)) if kind != "peak_unmet_mw" \
        else pd.Series(False, index=s.index)
    return pd.DataFrame({"spike": spike.fillna(False), "magnitude_typo": typo.fillna(False)}, index=s.index)


def clean_demand(kind: str, raw: pd.DataFrame, original: pd.DataFrame | None, log: CleanLog):
    """Return (tidy long table, duplicate conflict log, corrections log, empty entities)."""
    name = kind
    d = raw.copy()
    d.insert(0, "src_row", np.arange(len(d)))
    d["date"], failed = parse_dates(d["Date"], "%Y-%m-%d")
    d = d.drop(columns="Date")
    n0 = len(d)
    log.add(name, "parse dates", n0, len(d), f"{failed} unparseable dates")
    ent_cols = [c for c in raw.columns if c != "Date"]
    empty = [c for c in ent_cols if raw[c].isna().all()]
    comp_cols = [c for c in ent_cols if c != "Total" and c not in empty]
    kept, conflicts, n_exact, n_conf = _choose_duplicate_rows(d, comp_cols)
    log.add(name, "resolve repeated dates", n0, len(kept),
            f"{n_exact} exact duplicate rows dropped; {n_conf} dates with conflicting values resolved "
            "by best Total-vs-components match (later row on ties)")
    long = kept.melt(id_vars=["src_row", "date"], value_vars=[*comp_cols, "Total"],
                     var_name="entity", value_name="value_reported")
    long["entity_type"] = long["entity"].map(entity_type)
    long["state"] = long["entity"].map(map_demand_label)
    # corrections: compare the corrected file with the uncorrected original, same row position
    long["corrected_vs_original"] = False
    corr_log = pd.DataFrame()
    if original is not None and len(original) == len(raw):
        o = original.drop(columns="Date").reset_index(drop=True)
        o.insert(0, "src_row", np.arange(len(o)))
        o_long = o.melt(id_vars="src_row", var_name="entity", value_name="value_original")
        long = long.merge(o_long, on=["src_row", "entity"], how="left", validate="m:1")
        diff = ~np.isclose(long["value_reported"], long["value_original"], equal_nan=True, atol=1e-6)
        long["corrected_vs_original"] = diff
        corr_log = long.loc[diff, ["date", "entity", "value_original", "value_reported"]] \
            .rename(columns={"value_reported": "value_corrected"}).assign(metric=kind)
        long = long.drop(columns="value_original")
    # invalid values: negative energy/power is not physically meaningful for these definitions
    long["invalid_negative"] = long["value_reported"] < 0
    long["value"] = long["value_reported"].where(~long["invalid_negative"])
    log.add(name, "negative values -> NaN + flag", len(long), len(long),
            f"{int(long['invalid_negative'].sum())} negative cells set to NaN in `value` "
            "(original kept in `value_reported`)")
    # spike screen per entity
    flags = []
    for ent, g in long.sort_values("date").groupby("entity", sort=False):
        s = g.set_index("date")["value"]
        s = s[~s.index.duplicated()]
        f = local_spike_flags(s, kind)
        f["entity"] = ent
        flags.append(f.reset_index())
    flags = pd.concat(flags, ignore_index=True) if flags else pd.DataFrame(columns=["date", "entity", "spike", "magnitude_typo"])
    long = long.merge(flags, on=["date", "entity"], how="left", validate="m:1")
    long[["spike", "magnitude_typo"]] = long[["spike", "magnitude_typo"]].fillna(False).astype(bool)
    log.add(name, "spike screen (flag only)", len(long), len(long),
            f"{int(long['spike'].sum())} spikes (robust z>{C.SPIKE_ROBUST_Z}), "
            f"{int(long['magnitude_typo'].sum())} order-of-magnitude flags; none removed")
    long["metric"] = kind
    return long.drop(columns="src_row"), conflicts, corr_log, empty


# ---------------------------------------------------------------------------
# Weather
# ---------------------------------------------------------------------------
WEATHER_KEEP = [
    "2m_temperature_min", "2m_temperature_mean", "2m_temperature_max",
    "2m_dewpoint_temperature_mean", "utci_mean", "utci_max",
    "surface_solar_radiation_downwards_mean", "total_cloud_cover_mean",
    "10m_u_component_of_wind_mean", "10m_v_component_of_wind_mean",
]


def clean_weather_state(raw: pd.DataFrame, entity: str, state: str | None, log: CleanLog) -> pd.DataFrame:
    d = raw.copy()
    n0 = len(d)
    d["date"], failed = parse_dates(d["date"])
    d = d.loc[d["date"] >= pd.Timestamp(C.WEATHER_START)]
    numeric = [c for c in d.columns if c != "date"]
    all_nan = d[numeric].isna().all(axis=1)
    d = d.loc[~all_nan]
    out = pd.DataFrame({"date": d["date"], "entity": entity, "state": state})
    for col in ("min", "mean", "max"):
        out[f"t2m_{col}_c"] = kelvin_to_celsius(d[f"2m_temperature_{col}"])
    out["dewpoint_mean_c"] = kelvin_to_celsius(d["2m_dewpoint_temperature_mean"])
    utci = kelvin_to_celsius(d["utci_mean"])
    lo, hi = (v - 273.15 for v in C.UTCI_PLAUSIBLE_K)
    out["utci_implausible"] = utci.notna() & ((utci < lo) | (utci > hi))
    out["utci_mean_c"] = utci.where(~out["utci_implausible"])
    out["utci_max_c"] = kelvin_to_celsius(d["utci_max"]).where(~out["utci_implausible"])
    ssrd = d["surface_solar_radiation_downwards_mean"]
    out["ssrd_mean"] = ssrd.clip(lower=0)
    out["ssrd_negative_clipped"] = ssrd < 0
    out["cloud_cover_mean"] = d["total_cloud_cover_mean"]
    out["wind_u10_mean_ms"] = d["10m_u_component_of_wind_mean"]
    out["wind_v10_mean_ms"] = d["10m_v_component_of_wind_mean"]
    out["wind_speed_of_mean_ms"] = np.hypot(out["wind_u10_mean_ms"], out["wind_v10_mean_ms"])
    log.add(f"weather:{entity}", "restrict to >=2013, drop all-NaN rows, K->C", n0, len(out),
            f"{int(out['utci_implausible'].sum())} implausible UTCI values -> NaN")
    return out.reset_index(drop=True)
