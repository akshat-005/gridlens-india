"""End-to-end reproducible pipeline:  raw -> cleaned -> analytical tables -> audit -> findings -> figures.

Run with:  python -m src.pipeline   (add --skip-figures for a faster run)
"""
from __future__ import annotations

import argparse
import json
import time

import pandas as pd

from . import config as C
from . import clean_data as K
from . import feature_engineering as F
from . import integrate_data as I
from . import load_data as L
from .utils import (
    DEMAND_STATE_MAP, REGION_OVERRIDES, assert_unique, state_table, weather_entity,
)


def _save(df: pd.DataFrame, name: str) -> None:
    C.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(C.PROCESSED_DIR / f"{name}.parquet", index=False)


def _save_meta(df: pd.DataFrame, name: str) -> None:
    C.METADATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(C.METADATA_DIR / f"{name}.csv", index=False)


def build_ember(clog: K.CleanLog):
    out = {}
    for freq, loader in (("monthly", L.load_ember_monthly), ("yearly", L.load_ember_yearly)):
        raw = loader()
        tidy = K.clean_ember(raw, freq, clog)
        wide = K.ember_to_wide(tidy)
        res = K.hierarchy_residuals(wide)
        assert max(res.values()) < 0.1, f"Ember {freq} hierarchy broken: {res}"
        diff = K.national_vs_state_sum(wide)
        assert diff.abs().max() < 0.2, f"Ember {freq}: India Total != sum of states (max {diff.abs().max()})"
        clog.add(f"ember_{freq}", "pivot to wide (absolute units only)", len(tidy), len(wide),
                 f"{wide.shape[1] - 4} measure columns; '%' rows dropped and recomputed as sum/sum; "
                 f"hierarchy residual max {max(res.values()):.2g}; India Total vs sum of states max {diff.abs().max():.3g}")
        feat = F.add_ember_features(wide)
        out[freq] = (tidy, feat)
    return out


def build_demand(clog: K.CleanLog, jlog: I.JoinLog):
    tidy, conflicts, corrections, empties = {}, [], [], {}
    for kind in C.DEMAND_FILES:
        orig = L.load_demand_wide(kind, True) if kind in C.DEMAND_RAW_COMPARISON else None
        long, conf, corr, empty = K.clean_demand(kind, L.load_demand_wide(kind), orig, clog)
        tidy[kind] = long
        conflicts.append(conf.assign(metric=kind))
        if len(corr):
            corrections.append(corr)
        empties[kind] = empty
    daily = I.build_demand_daily(tidy, jlog)
    daily = F.add_demand_features(daily)
    monthly = F.demand_monthly(daily)
    return daily, monthly, pd.concat(conflicts, ignore_index=True), \
        pd.concat(corrections, ignore_index=True), empties


def build_weather(clog: K.CleanLog) -> pd.DataFrame:
    parts = []
    for p in L.weather_state_files():
        ent = weather_entity(p.stem)
        assert ent in DEMAND_STATE_MAP, f"weather file {p.name} has no demand-entity mapping ({ent})"
        parts.append(K.clean_weather_state(L.load_weather_state(p), ent, DEMAND_STATE_MAP[ent], clog))
    w = pd.concat(parts, ignore_index=True)
    assert_unique(w, ["date", "entity"], "weather_daily")
    clog.collapse("weather:", "weather_state_files")
    return w


def build_national_weather(daily: pd.DataFrame) -> pd.DataFrame:
    u = L.load_weather_national()
    u["date"] = pd.to_datetime(u["date"])
    u = u.loc[u["date"] >= pd.Timestamp(C.WEATHER_START)].copy()
    u["utci_c"] = u["utci"] - 273.15
    tot = daily.loc[daily["entity"] == "Total", ["date", "energy_met_mu", "peak_met_mw", "peak_unmet_mw"]]
    m = u[["date", "utci_c"]].merge(tot, on="date", how="left", validate="1:1")
    m["entity"] = "Total"
    m["energy_detrended"] = F.detrend_ratio(m, "energy_met_mu")
    return m


def build_cea():
    stations, totals = L.parse_dgr2()
    region_of_state = stations.dropna(subset=["state"]).groupby("state")["region"].first().to_dict()
    # validate parsed station sums against the sheet's own STATE TOTAL rows
    sv = stations.groupby("state_raw")[["monitored_capacity_mw", "fytd_actual_mu"]].sum()
    tv = totals.loc[totals["level"] == "state"].set_index("state_raw")[["monitored_capacity_mw", "fytd_actual_mu"]]
    resid = float((sv - tv.reindex(sv.index)).abs().max().max())
    assert resid < 0.5, f"CEA dgr2 station sums disagree with STATE TOTAL rows ({resid})"
    return stations, totals, L.parse_dgr3(), L.parse_dgr17(), region_of_state, resid


def run(skip_figures: bool = False) -> dict:
    t0 = time.time()
    clog, jlog = K.CleanLog(), I.JoinLog()
    C.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    C.METADATA_DIR.mkdir(parents=True, exist_ok=True)

    print("raw inventory + checksums ...")
    inv = L.raw_file_inventory()
    _save_meta(inv, "raw_file_inventory")

    print("Ember ...")
    ember = build_ember(clog)
    _save(ember["monthly"][1], "ember_monthly")
    _save(ember["yearly"][1], "ember_yearly")

    print("demand ...")
    daily, monthly, conflicts, corrections, empties = build_demand(clog, jlog)

    print("weather ...")
    weather = build_weather(clog)
    dw = I.build_demand_weather(daily, weather, jlog)
    dw["energy_detrended"] = F.detrend_ratio(dw, "energy_met_mu")
    dw["peak_detrended"] = F.detrend_ratio(dw, "peak_met_mw")
    nat_w = build_national_weather(daily)

    print("cross-source comparisons ...")
    ewide = ember["monthly"][1]
    nat_check = I.build_national_crosscheck(ewide, monthly, jlog)
    state_proxy = I.build_state_balance_proxy(ewide, monthly, jlog)

    print("CEA ...")
    stations, totals, regions, fuels, region_of_state, cea_resid = build_cea()
    region_of_state.update(REGION_OVERRIDES)
    coal_check = I.cea_vs_ember_coal_check(fuels, ewide)

    # region lookup (derived from the CEA hierarchy) used for grouping in the dashboard
    st = state_table()
    st["region"] = st["state"].map(region_of_state)
    _save_meta(st, "state_mapping")

    for name, df in {
        "demand_daily": daily, "demand_monthly": monthly, "weather_daily": weather,
        "demand_weather_daily": dw, "national_utci_daily": nat_w,
        "xcheck_national_monthly": nat_check, "xcheck_state_monthly": state_proxy,
        "cea_dgr2_stations": stations, "cea_dgr2_totals": totals,
        "cea_dgr3_regions": regions, "cea_dgr17_fuel": fuels, "cea_coal_check": coal_check,
    }.items():
        _save(df, name)

    clog.add("cea_dgr2", "parse station hierarchy", None, len(stations),
             f"{len(totals)} STATE/REGION TOTAL rows used only for validation (max residual {cea_resid:.2g})")
    _save_meta(clog.frame(), "cleaning_log")
    _save_meta(jlog.frame(), "join_stats")
    _save_meta(conflicts, "duplicate_conflicts_log")
    _save_meta(corrections, "corrections_vs_original_log")
    with open(C.METADATA_DIR / "empty_columns.json", "w") as fh:
        json.dump(empties, fh, indent=2)

    print("audit + dictionary ...")
    from . import audit_data
    audit_data.run(ember, daily, monthly, weather, dw, nat_w, nat_check, state_proxy,
                   stations, totals, regions, fuels, coal_check, conflicts, corrections,
                   clog, jlog, empties, cea_resid, inv)

    print("analysis ...")
    from . import analysis
    findings = analysis.compute_findings()
    with open(C.PROCESSED_DIR / "findings.json", "w") as fh:
        json.dump(findings, fh, indent=2, default=str)

    if not skip_figures:
        print("figures ...")
        from . import eda_figures
        eda_figures.make_all()
    print(f"done in {time.time() - t0:.1f}s")
    return findings


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-figures", action="store_true")
    run(ap.parse_args().skip_figures)
