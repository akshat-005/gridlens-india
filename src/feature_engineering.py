"""Derived metrics.  Ratios over groups are always sum/sum, never the mean of ratios.
MW (power, a stock/instantaneous quantity) is never summed over time; MU/GWh (energy)
may be."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from .utils import (
    capacity_factor, co2_intensity_g_per_kwh, load_factor, safe_ratio,
)


# ---------------------------------------------------------------------------
# Calendar
# ---------------------------------------------------------------------------
def add_calendar(df: pd.DataFrame, col: str = "date") -> pd.DataFrame:
    out = df.copy()
    d = out[col]
    out["year"] = d.dt.year
    out["month"] = d.dt.month
    out["season"] = d.dt.month.map(C.SEASONS)
    out["fiscal_year"] = np.where(d.dt.month >= 4, d.dt.year, d.dt.year - 1)  # FY starts 1 April
    out["days_in_month"] = d.dt.days_in_month
    return out


def add_weekday(df: pd.DataFrame, col: str = "date") -> pd.DataFrame:
    out = df.copy()
    out["weekday"] = out[col].dt.dayofweek
    out["is_weekend"] = out["weekday"] >= 5
    return out


# ---------------------------------------------------------------------------
# Ember generation / capacity / emissions
# ---------------------------------------------------------------------------
def add_ember_features(wide: pd.DataFrame) -> pd.DataFrame:
    w = add_calendar(wide.rename(columns={"period": "date"})).rename(columns={"date": "period"})
    tot = w["gen_total_gwh"]
    for name, col in {
        "renewable_share_pct": "gen_renewables_gwh",       # Ember 'Renewables' (incl. hydro)
        "wind_solar_share_pct": "gen_wind_solar_gwh",
        "clean_share_pct": "gen_clean_gwh",                # renewables + nuclear
        "fossil_share_pct": "gen_fossil_gwh",
        "coal_share_pct": "gen_coal_gwh",
    }.items():
        w[name] = safe_ratio(w[col], tot) * 100.0
    w["co2_intensity_calc_g_per_kwh"] = co2_intensity_g_per_kwh(w["emis_total_ktco2"], tot)
    # implied capacity factor: only monthly rows (yearly rows carry a year-start date)
    for fuel in ["coal", "gas", "nuclear", "hydro", "solar", "wind"]:
        gen, cap = f"gen_{fuel}_gwh", f"cap_{fuel}_mw"
        if gen in w and cap in w:
            w[f"cf_{fuel}_pct"] = capacity_factor(w[gen], w[cap], w["days_in_month"]) * 100.0
    return w


def add_yoy(df: pd.DataFrame, value_col: str, group: str = "state") -> pd.Series:
    """Same-month year-on-year % change; NaN where the prior-year month is missing/zero."""
    prev = df[[group, "period", value_col]].rename(columns={value_col: "_prev"})
    prev["period"] = prev["period"] + pd.DateOffset(years=1)
    m = df[[group, "period"]].merge(prev, on=[group, "period"], how="left")
    cur = df[value_col].to_numpy(dtype=float)
    prv = m["_prev"].where(m["_prev"] != 0).to_numpy(dtype=float)
    return pd.Series((cur / prv - 1) * 100.0, index=df.index)


def ratio_of_sums(df: pd.DataFrame, num: str, den: str, by: list[str] | None = None,
                  scale: float = 100.0) -> pd.Series | float:
    """sum(num)/sum(den)*scale, optionally per group (never a mean of ratios)."""
    if by:
        g = df.groupby(by)[[num, den]].sum(min_count=1)
        return safe_ratio(g[num], g[den]) * scale
    n, d = df[num].sum(min_count=1), df[den].sum(min_count=1)
    return safe_ratio(n, d) * scale if pd.notna(n) and pd.notna(d) else np.nan


# ---------------------------------------------------------------------------
# Demand
# ---------------------------------------------------------------------------
def add_demand_features(daily: pd.DataFrame) -> pd.DataFrame:
    d = add_weekday(add_calendar(daily))
    both = d["peak_met_mw"].notna() & d["peak_unmet_mw"].notna() & (d["peak_met_mw"] > 0)
    # shortfall % = unmet / (met + unmet) at peak.  For the all-India row both figures are sums of entity peaks
    # (the reported Total is a non-coincident sum), so the ratio is internally consistent.
    d["shortfall_pct"] = np.where(both, d["peak_unmet_mw"] / (d["peak_met_mw"] + d["peak_unmet_mw"]) * 100, np.nan)
    lf = load_factor(d["energy_met_mu"], d["peak_met_mw"]) * 100.0
    # average power can never exceed the peak: >100 % means the two inputs are inconsistent
    d["load_factor_inconsistent"] = lf > 100.0
    d["load_factor_pct"] = lf.where(~d["load_factor_inconsistent"])
    return d


def demand_monthly(daily: pd.DataFrame) -> pd.DataFrame:
    """Entity x month.  Energy (MU) sums only over complete months; power (MW) uses
    max/mean and is never summed.  Months below 90 % coverage are flagged inadequate."""
    d = daily.copy()
    d["month_start"] = d["date"].dt.to_period("M").dt.to_timestamp()
    g = d.groupby(["entity", "entity_type", "state", "month_start"], dropna=False)
    out = g.agg(
        days_energy_valid=("energy_met_mu", "count"),
        energy_mu_per_day=("energy_met_mu", "mean"),
        energy_mu_month_sum=("energy_met_mu", lambda s: s.sum() if s.notna().all() else np.nan),
        peak_met_mw_max=("peak_met_mw", "max"),
        peak_met_mw_mean=("peak_met_mw", "mean"),
        peak_unmet_mw_max=("peak_unmet_mw", "max"),
        peak_unmet_mw_mean=("peak_unmet_mw", "mean"),
        days_unmet_positive=("peak_unmet_mw", lambda s: int((s > 0).sum())),
        days_unmet_valid=("peak_unmet_mw", "count"),
    ).reset_index()
    out["days_in_month"] = out["month_start"].dt.days_in_month
    out["coverage_energy"] = out["days_energy_valid"] / out["days_in_month"]
    out["month_adequate"] = out["coverage_energy"] >= C.MIN_MONTH_COVERAGE
    # blank out means computed from too few days so they cannot be mistaken for full months
    for col in ["energy_mu_per_day"]:
        out.loc[~out["month_adequate"], col] = np.nan
    # the sum is only valid if every calendar day is present
    out.loc[out["coverage_energy"] < 1.0, "energy_mu_month_sum"] = np.nan
    return out


def detrend_ratio(df: pd.DataFrame, value: str, entity: str = "entity", window: int = 365) -> pd.Series:
    """value / centred rolling mean(window days) per entity, on observed dates.  Removes the
    multi-year growth trend so weather correlations are not just 'both trend upwards'."""
    out = pd.Series(np.nan, index=df.index, dtype=float)
    for _, g in df.groupby(entity, sort=False):
        s = g.set_index("date")[value]
        s = s[~s.index.duplicated()]
        base = s.rolling(f"{window}D", center=True, min_periods=int(window * 0.8)).mean()
        out.loc[g.index] = (s / base).reindex(g["date"]).to_numpy()
    return out
