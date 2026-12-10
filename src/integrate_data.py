"""Joins between sources.  Every join asserts key uniqueness first and records match
statistics.  Incompatible geographies/frequencies are NOT merged: Ember (generation,
GWh, state, monthly), demand (energy met MU / power MW, state + entities, daily),
weather (state, daily) and CEA (one-day snapshot) stay in separate tables; the only
cross-source tables built here are explicit, labelled comparisons."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import config as C
from .utils import DNHDD, assert_unique


@dataclass
class JoinLog:
    rows: list[dict] = field(default_factory=list)

    def add(self, name: str, left: str, right: str, key: list[str], n_left: int, n_right: int,
            n_matched: int, note: str = "") -> None:
        self.rows.append({
            "join": name, "left": left, "right": right, "key": ", ".join(key),
            "left_rows": n_left, "right_rows": n_right, "matched_rows": n_matched,
            "left_unmatched": n_left - n_matched,
            "match_rate_pct": round(100 * n_matched / n_left, 2) if n_left else np.nan, "note": note,
        })

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows)


DEMAND_FLAG_COLS = ["invalid_negative", "spike", "magnitude_typo", "corrected_vs_original"]


def build_demand_daily(tidy: dict[str, pd.DataFrame], jlog: JoinLog) -> pd.DataFrame:
    """Merge the three demand metrics on (date, entity) -- a 1:1 join after dedupe."""
    key = ["date", "entity"]
    base = None
    for kind, long in tidy.items():
        assert_unique(long, key, kind)
        part = long[[*key, "entity_type", "state", "value", "value_reported", *DEMAND_FLAG_COLS]].copy()
        short = {"energy_met_mu": "energy", "peak_met_mw": "peak_met", "peak_unmet_mw": "peak_unmet"}[kind]
        part = part.rename(columns={
            "value": kind, "value_reported": f"{kind}_reported",
            **{c: f"{short}_{c}" for c in DEMAND_FLAG_COLS}})
        if base is None:
            base = part
            continue
        part = part.drop(columns=["entity_type", "state"])
        n_left = len(base)
        merged = base.merge(part, on=key, how="outer", validate="1:1", indicator=True)
        matched = int((merged["_merge"] == "both").sum())
        jlog.add(f"demand metrics ({kind})", "demand (accumulated)", kind, key, n_left, len(part), matched,
                 "outer join; expect 100 % match since all three files share the same calendar")
        base = merged.drop(columns="_merge")
    base = base.sort_values(key).reset_index(drop=True)
    assert_unique(base, key, "demand_daily")
    return base


def build_demand_weather(daily: pd.DataFrame, weather: pd.DataFrame, jlog: JoinLog) -> pd.DataFrame:
    """Left join (state/UT entities only) of daily demand to daily state weather."""
    key = ["date", "entity"]
    assert_unique(weather, key, "weather_daily")
    left = daily.loc[daily["entity_type"] == "state_ut"].copy()
    # entities with no demand data at all cannot be matched -- they are excluded, not mismatched
    left = left.loc[left.groupby("entity")["energy_met_mu"].transform("count") > 0]
    wcols = [c for c in weather.columns if c not in ("state",)]
    merged = left.merge(weather[wcols], on=key, how="left", validate="1:1", indicator=True)
    matched = int((merged["_merge"] == "both").sum())
    jlog.add("demand x weather", "demand daily (state/UT entities with data)", "weather daily", key,
             len(left), len(weather), matched,
             "weather ends 2024-04-26 (last row all-NaN, dropped); demand ends 2024-04-28")
    return merged.drop(columns="_merge")


def build_national_crosscheck(ember_wide: pd.DataFrame, demand_monthly: pd.DataFrame, jlog: JoinLog) -> pd.DataFrame:
    """India monthly: Ember generation (GWh) vs reported all-India energy met (MU).
    1 MU = 1 GWh, so daily rates are directly comparable; the two concepts still differ
    (generation includes auxiliary use and exports; energy met is at the demand end)."""
    nat = ember_wide.loc[ember_wide["geo_type"] == "national_total", ["period", "gen_total_gwh"]].copy()
    nat["gen_gwh_per_day"] = nat["gen_total_gwh"] / nat["period"].dt.days_in_month
    dm = demand_monthly.loc[demand_monthly["entity"] == "Total",
                            ["month_start", "energy_mu_per_day", "month_adequate", "coverage_energy"]]
    merged = nat.merge(dm, left_on="period", right_on="month_start", how="inner", validate="1:1")
    jlog.add("India monthly: Ember x demand Total", "Ember India Total (monthly)", "demand Total (monthly)",
             ["period"], len(nat), len(dm), len(merged), "overlap window only (2019-01 .. 2024-04)")
    merged["energy_met_to_generation"] = merged["energy_mu_per_day"] / merged["gen_gwh_per_day"]
    return merged.drop(columns="month_start").rename(columns={"energy_mu_per_day": "energy_met_mu_per_day"})


def build_state_balance_proxy(ember_wide: pd.DataFrame, demand_monthly: pd.DataFrame, jlog: JoinLog) -> pd.DataFrame:
    """State monthly generation (Ember) vs energy met (demand file).  Labelled an
    import/export PROXY: generation location differs from consumption location.
    DNH + Daman&Diu energy is summed (MU is additive) to match Ember's merged UT;
    Jammu & Kashmir demand is compared with Ember J&K + Ladakh (no Ladakh column in demand)."""
    e = ember_wide.loc[ember_wide["geo_type"] == "state_ut", ["state", "period", "gen_total_gwh"]].copy()
    e["state"] = e["state"].replace({"Ladakh": "Jammu and Kashmir"})
    e = e.groupby(["state", "period"], as_index=False)["gen_total_gwh"].sum(min_count=1)
    e["gen_gwh_per_day"] = e["gen_total_gwh"] / e["period"].dt.days_in_month

    dm = demand_monthly.loc[demand_monthly["entity_type"] == "state_ut"].copy()
    dm = dm.dropna(subset=["state"])
    # a combined month is only adequate if every contributing entity is adequate
    agg = dm.groupby(["state", "month_start"]).agg(
        energy_mu_per_day=("energy_mu_per_day", lambda s: s.sum(min_count=len(s)) if len(s) else np.nan),
        adequate=("month_adequate", "all"),
        n_entities=("entity", "nunique")).reset_index()
    agg.loc[~agg["adequate"], "energy_mu_per_day"] = np.nan
    merged = e.merge(agg, left_on=["state", "period"], right_on=["state", "month_start"],
                     how="inner", validate="1:1").drop(columns="month_start")
    jlog.add("state monthly: Ember x demand (proxy)", "Ember state generation", "demand energy met",
             ["state", "period"], len(e), len(agg), len(merged),
             "J&K compared with J&K+Ladakh; DNH & DD summed; context only (imports/exports unobserved)")
    merged["gen_to_energy_met"] = merged["gen_gwh_per_day"] / merged["energy_mu_per_day"]
    return merged


def cea_vs_ember_coal_check(dgr17: pd.DataFrame, ember_wide: pd.DataFrame) -> pd.DataFrame:
    """Fuel-matched capacity sanity check only (dates ~11 months apart)."""
    cea = dgr17.set_index("particulars")["monitored_capacity_mw"]
    last = ember_wide.loc[(ember_wide["geo_type"] == "national_total")].sort_values("period").iloc[-1]
    rows = [
        ("Coal + lignite", float(cea.get("COAL", np.nan) + cea.get("LIGNITE", np.nan)), last["cap_coal_mw"]),
        ("Nuclear", float(cea.get("NUCLEAR", np.nan)), last["cap_nuclear_mw"]),
        ("Hydro", float(cea.get("HYDRO", np.nan)), last["cap_hydro_mw"]),
        ("Natural gas", float(cea.get("NATURAL GAS", np.nan)), last["cap_gas_mw"]),
    ]
    out = pd.DataFrame(rows, columns=["fuel", "cea_monitored_mw_2026_10_26", "ember_capacity_mw"])
    out["ember_period"] = last["period"]
    out["ratio_cea_to_ember"] = out["cea_monitored_mw_2026_10_26"] / out["ember_capacity_mw"]
    return out
