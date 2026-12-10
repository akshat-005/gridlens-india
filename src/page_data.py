"""Filtering and aggregation helpers shared by the dashboard pages.  Pure pandas (no Streamlit)
so they can be unit-tested, including the empty-selection cases."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from .utils import safe_ratio

GEN_COLS = [f"gen_{f}_gwh" for f in C.FUELS]
CAP_COLS = [f"cap_{f}_mw" for f in C.FUELS]
EMIS_COLS = [f"emis_{f}_ktco2" for f in C.FUELS]


def ember_states_df(em: pd.DataFrame) -> pd.DataFrame:
    """The 36 state/UT rows (India Total and the 'Others' placeholder excluded)."""
    return em.loc[em["geo_type"] == "state_ut"]


def state_list(em: pd.DataFrame) -> list[str]:
    return sorted(ember_states_df(em)["state"].unique())


def month_list(em: pd.DataFrame) -> list[pd.Timestamp]:
    return sorted(pd.to_datetime(em["period"].unique()))


def top_states(em: pd.DataFrame, n: int = 5, year: int | None = None) -> list[str]:
    s = ember_states_df(em)
    year = year or int(s.loc[s.groupby("year")["period"].transform("nunique") == 12, "year"].max())
    return s[s["year"] == year].groupby("state")["gen_total_gwh"].sum().nlargest(n).index.tolist()


def select(em: pd.DataFrame, start, end, states: list[str]) -> pd.DataFrame:
    s = ember_states_df(em)
    m = (s["period"] >= pd.Timestamp(start)) & (s["period"] <= pd.Timestamp(end)) & s["state"].isin(states)
    return s.loc[m]


def add_shares(df: pd.DataFrame) -> pd.DataFrame:
    """Row-wise shares from already-summed columns (sum/sum, never a mean of ratios)."""
    out = df.copy()
    tot = out["gen_total_gwh"]
    for name, col in {"renewable_share_pct": "gen_renewables_gwh", "wind_solar_share_pct": "gen_wind_solar_gwh",
                      "clean_share_pct": "gen_clean_gwh", "fossil_share_pct": "gen_fossil_gwh",
                      "coal_share_pct": "gen_coal_gwh"}.items():
        out[name] = safe_ratio(out[col], tot) * 100.0
    if "emis_total_ktco2" in out:
        out["co2_intensity_g_per_kwh"] = safe_ratio(out["emis_total_ktco2"], tot) * 1000.0
    return out


def monthly_totals(sel: pd.DataFrame) -> pd.DataFrame:
    """Sum the selected states per month.  Capacity (a stock) is summed across states within
    each month only; it is never summed over time."""
    if sel.empty:
        return pd.DataFrame(columns=["period"])
    cols = [c for c in sel.columns if c.startswith(("gen_", "cap_", "emis_")) and not c.endswith("_g_per_kwh")]
    g = sel.groupby("period")[cols].sum(min_count=1).reset_index()
    g["days_in_month"] = g["period"].dt.days_in_month
    return add_shares(g)


def yearly_totals(sel: pd.DataFrame) -> pd.DataFrame:
    """Calendar-year sums; `months` tells the page which years are partial."""
    if sel.empty:
        return pd.DataFrame(columns=["year"])
    cols = [c for c in sel.columns if c.startswith(("gen_", "emis_")) and not c.endswith("_g_per_kwh")]
    g = sel.groupby("year")[cols].sum(min_count=1)
    g["months"] = sel.groupby("year")["period"].nunique()
    return add_shares(g.reset_index())


def window_totals(em: pd.DataFrame, start, end, states: list[str]) -> dict:
    """Totals and ratios (sum/sum) over a period and set of states."""
    sel = select(em, start, end, states)
    if sel.empty:
        return {}
    gen = sel["gen_total_gwh"].sum(min_count=1)
    return {
        "gen_gwh": gen, "renewables_gwh": sel["gen_renewables_gwh"].sum(min_count=1),
        "renewable_share_pct": float(safe_ratio(sel["gen_renewables_gwh"].sum(min_count=1), gen) * 100),
        "wind_solar_share_pct": float(safe_ratio(sel["gen_wind_solar_gwh"].sum(min_count=1), gen) * 100),
        "emissions_kt": sel["emis_total_ktco2"].sum(min_count=1),
        "co2_intensity": float(safe_ratio(sel["emis_total_ktco2"].sum(min_count=1), gen) * 1000),
        "n_states": int(sel["state"].nunique()), "n_months": int(sel["period"].nunique()),
    }


# ---------------------------------------------------------------------------
# demand
# ---------------------------------------------------------------------------
def demand_entities(daily_or_monthly: pd.DataFrame, states: list[str], all_india: bool) -> list[str]:
    """Entities (original labels) behind a canonical state selection.  All-India uses the
    reported Total.  Entities without any data are not offered."""
    if all_india:
        return ["Total"]
    d = daily_or_monthly
    ok = d.loc[(d["entity_type"] == "state_ut") & d["state"].isin(states)]
    return sorted(ok["entity"].unique())


def demand_state_options(dm: pd.DataFrame) -> list[str]:
    """Canonical states for which the demand files hold at least one energy value."""
    d = dm.loc[(dm["entity_type"] == "state_ut") & dm["energy_mu_per_day"].notna()]
    return sorted(d["state"].dropna().unique())


def monthly_energy_for(dm: pd.DataFrame, entities: list[str], start, end) -> pd.DataFrame:
    """Monthly mean daily energy (MU/day) for the entity set.  Energy is additive, so entities are
    summed, but only in months where EVERY selected entity has >= 90 % day coverage."""
    if dm.empty or not entities:
        return pd.DataFrame(columns=["month_start", "energy_mu_per_day", "peak_met_mw_max", "peak_unmet_mw_max"])
    d = dm.loc[dm["entity"].isin(entities) & (dm["month_start"] >= pd.Timestamp(start)) & (dm["month_start"] <= pd.Timestamp(end))]
    if d.empty:
        return pd.DataFrame(columns=["month_start", "energy_mu_per_day"])
    g = d.groupby("month_start").agg(
        energy_mu_per_day=("energy_mu_per_day", lambda s: s.sum() if s.notna().all() and len(s) == len(entities) else np.nan),
        peak_met_mw_max=("peak_met_mw_max", "max"), peak_unmet_mw_max=("peak_unmet_mw_max", "max")).reset_index()
    return g


def daily_for(daily: pd.DataFrame, entities: list[str], start, end) -> pd.DataFrame:
    m = (daily["entity"].isin(entities) & (daily["date"] >= pd.Timestamp(start)) & (daily["date"] <= pd.Timestamp(end)))
    return daily.loc[m]


def filtered_for_download(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    keep = [c for c in cols if c in df.columns]
    out = df[keep].copy()
    for c in out.columns:
        if pd.api.types.is_datetime64_any_dtype(out[c]):
            out[c] = out[c].dt.strftime("%Y-%m-%d")
    return out
