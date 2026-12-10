"""Lightweight validation of the data pipeline and calculations.

Synthetic-fixture tests always run.  Tests marked `processed` check the built tables and are
skipped if `python -m src.pipeline` has not been run yet.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import analysis as A  # noqa: E402
from src import clean_data as K  # noqa: E402
from src import config as C  # noqa: E402
from src import feature_engineering as F  # noqa: E402
from src import integrate_data as I  # noqa: E402
from src import load_data as L  # noqa: E402
from src import page_data as P  # noqa: E402
from src import utils as U  # noqa: E402

needs_processed = pytest.mark.skipif(not (C.PROCESSED_DIR / "ember_monthly.parquet").exists(),
                                     reason="run `python -m src.pipeline` first")


# ---------------------------------------------------------------------------
# date parsing
# ---------------------------------------------------------------------------
def test_parse_dates_counts_failures():
    s = pd.Series(["2020-01-31", "2020-02-30", "not a date", None])
    parsed, failed = U.parse_dates(s, "%Y-%m-%d")
    assert parsed.iloc[0] == pd.Timestamp("2020-01-31")
    assert failed == 2          # Feb 30 and the text; the genuine None is not counted
    assert parsed.isna().sum() == 3


def test_ember_month_start_and_calendar_features():
    d = pd.DataFrame({"date": pd.to_datetime(["2023-02-01", "2024-02-01", "2024-04-01"])})
    out = F.add_calendar(d)
    assert out["days_in_month"].tolist() == [28, 29, 30]
    assert out["fiscal_year"].tolist() == [2022, 2023, 2024]     # FY starts 1 April
    assert out["season"].tolist() == ["Winter", "Winter", "Summer"]


# ---------------------------------------------------------------------------
# duplicates and joins
# ---------------------------------------------------------------------------
def test_duplicate_detection_and_assert_unique():
    df = pd.DataFrame({"k": [1, 1, 2], "v": [1, 2, 3]})
    assert U.duplicate_count(df, ["k"]) == 1
    with pytest.raises(ValueError):
        U.assert_unique(df, ["k"], "t")
    U.assert_unique(df.drop_duplicates("k"), ["k"], "t")


def _wide(dates, a, b, total):
    return pd.DataFrame({"date": pd.to_datetime(dates), "A": a, "B": b, "Total": total, "src_row": range(len(dates))})


def test_repeated_dates_exact_duplicates_dropped_and_conflicts_resolved():
    df = _wide(["2020-01-01", "2020-01-01", "2020-01-02", "2020-01-02", "2020-01-03"],
               [1, 1, 2, 9, 3], [1, 1, 2, 2, 3], [2, 2, 4, 4, 6])
    kept, conflicts, n_exact, n_conf = K._choose_duplicate_rows(df, ["A", "B"])
    assert n_exact == 1 and n_conf == 1
    assert kept["date"].is_unique and len(kept) == 3
    # on 2020-01-02 the row whose components sum to the Total (A=2) must win over A=9
    assert kept.loc[kept["date"] == "2020-01-02", "A"].iloc[0] == 2
    assert set(conflicts["entity"]) == {"A"} and conflicts["kept"].sum() == 1


def test_demand_merge_is_one_to_one_and_logged():
    mk = lambda v: pd.DataFrame({"date": pd.to_datetime(["2020-01-01", "2020-01-02"] * 2), "entity": ["X", "X", "Y", "Y"],
                                 "entity_type": "state_ut", "state": ["X", "X", "Y", "Y"], "value": v, "value_reported": v,
                                 "invalid_negative": False, "spike": False, "magnitude_typo": False, "corrected_vs_original": False})
    jl = I.JoinLog()
    out = I.build_demand_daily({"energy_met_mu": mk([1., 2, 3, 4]), "peak_met_mw": mk([5., 6, 7, 8]), "peak_unmet_mw": mk([0., 0, 1, 2])}, jl)
    assert len(out) == 4 and not out.duplicated(["date", "entity"]).any()
    assert jl.frame()["match_rate_pct"].eq(100).all()
    bad = mk([1., 2, 3, 4])
    bad = pd.concat([bad, bad.iloc[:1]])
    with pytest.raises(ValueError):
        I.build_demand_daily({"energy_met_mu": bad}, I.JoinLog())


# ---------------------------------------------------------------------------
# state mapping
# ---------------------------------------------------------------------------
def test_every_source_label_is_mapped_or_intentionally_unmapped():
    ember = pd.read_csv(C.EMBER_DIR / C.EMBER_MONTHLY, usecols=["State"])["State"].unique()
    for s in ember:
        assert s in U.CANONICAL_STATES or s in U.EMBER_NON_STATE, f"Ember label {s}"
    demand_cols = pd.read_csv(C.DEMAND_DIR / C.DEMAND_FILES["energy_met_mu"], nrows=0).columns.drop("Date")
    for c in demand_cols:
        assert c in U.DEMAND_STATE_MAP or c in U.DEMAND_NON_STATE, f"demand column {c}"
    for p in L.weather_state_files():
        assert U.weather_entity(p.stem) in U.DEMAND_STATE_MAP, p.name
        assert U.map_weather_label(p.stem) in U.CANONICAL_STATES, p.name
    for lab in ["CHHATISGARH", "ANDAMAN & NICOBAR ISLANDS", "DELHI", "JAMMU AND KASHMIR", "LADAKH", "WEST BENGAL", "UTTAR PRADESH"]:
        assert U.map_cea_label(lab) in U.CANONICAL_STATES, lab
    assert U.map_cea_label("BHUTAN") is None  # intentionally unmapped (import, not a state)


def test_dnh_and_daman_diu_map_to_the_merged_ember_ut():
    assert U.DEMAND_STATE_MAP["Dadra and Nagar Haveli"] == U.DEMAND_STATE_MAP["Daman and Diu"] == U.DNHDD
    assert len(U.CANONICAL_STATES) == 36 and len(set(U.CANONICAL_STATES)) == 36


# ---------------------------------------------------------------------------
# units and derived metrics
# ---------------------------------------------------------------------------
def test_unit_conversions():
    assert U.mu_to_gwh(10.0) == 10.0                    # 1 MU = 1 GWh
    assert U.gwh_to_twh(2500.0) == 2.5
    assert U.mw_to_gw(1500.0) == 1.5
    assert U.kelvin_to_celsius(273.15) == pytest.approx(0.0)
    assert U.kelvin_to_celsius(pd.Series([300.15]))[0] == pytest.approx(27.0)


def test_co2_intensity_formula_and_units():
    # 100 kt CO2 over 100 GWh = 1 kt/GWh = 1000 g/kWh
    assert U.co2_intensity_g_per_kwh(pd.Series([100.0]), pd.Series([100.0]))[0] == pytest.approx(1000.0)
    assert np.isnan(U.co2_intensity_g_per_kwh(pd.Series([5.0]), pd.Series([0.0]))[0])   # zero denominator -> NaN, not inf


def test_capacity_and_load_factor():
    # 1 MW for a 30-day month can make 0.72 GWh; 0.36 GWh = 50 %
    assert U.capacity_factor(pd.Series([0.36]), pd.Series([1.0]), 30)[0] == pytest.approx(0.5)
    # 24 MU/day = 1000 MWh/h; a 2000 MW peak -> 50 % load factor
    assert U.load_factor(pd.Series([24.0]), pd.Series([2000.0]))[0] == pytest.approx(0.5)


def test_share_is_ratio_of_sums_not_mean_of_ratios():
    df = pd.DataFrame({"gen_renewables_gwh": [1.0, 90.0], "gen_total_gwh": [10.0, 100.0], "emis_total_ktco2": [9.0, 10.0]})
    sos = A.share_sum_over_sum(df, "gen_renewables_gwh")
    assert sos == pytest.approx(91 / 110 * 100)
    assert sos != pytest.approx((10 + 90) / 2)          # the naive mean of the two row shares
    assert A.co2_intensity(df) == pytest.approx(19 / 110 * 1000)


def test_yoy_uses_same_month_and_needs_prior_year():
    d = pd.DataFrame({"state": "X", "period": pd.to_datetime(["2020-01-01", "2020-02-01", "2021-01-01", "2021-03-01"]), "v": [100.0, 50.0, 110.0, 70.0]})
    y = F.add_yoy(d, "v")
    assert np.isnan(y.iloc[0]) and np.isnan(y.iloc[1])
    assert y.iloc[2] == pytest.approx(10.0)
    assert np.isnan(y.iloc[3])                          # no March 2020 -> no comparison


def test_cagr_and_pct_change_edge_cases():
    assert A.cagr(100, 121, 2) == pytest.approx(10.0)
    assert np.isnan(A.cagr(0, 5, 2)) and np.isnan(A.pct_change(5, 0))


# ---------------------------------------------------------------------------
# MW vs MU handling and monthly aggregation
# ---------------------------------------------------------------------------
def _daily_fixture(n=31, drop=()):
    d = pd.DataFrame({"date": pd.date_range("2022-01-01", periods=n), "entity": "S", "entity_type": "state_ut", "state": "S",
                      "energy_met_mu": 100.0, "peak_met_mw": np.arange(n) + 1000.0, "peak_unmet_mw": 10.0})
    for i in drop:
        d.loc[i, "energy_met_mu"] = np.nan
    return d


def test_monthly_peak_is_max_never_a_sum_and_energy_is_additive():
    m = F.demand_monthly(_daily_fixture())
    r = m.iloc[0]
    assert r["peak_met_mw_max"] == 1030.0                 # max of the daily peaks, not the sum 31,465
    assert r["peak_met_mw_mean"] == pytest.approx(1015.0)
    assert r["energy_mu_month_sum"] == pytest.approx(3100.0)   # energy may be summed
    assert r["energy_mu_per_day"] == 100.0 and r["month_adequate"]


def test_incomplete_month_has_no_energy_sum_and_low_coverage_is_blanked():
    m = F.demand_monthly(_daily_fixture(drop=[0]))
    assert np.isnan(m.iloc[0]["energy_mu_month_sum"]) and m.iloc[0]["month_adequate"]       # 30/31 days
    m2 = F.demand_monthly(_daily_fixture(drop=range(10)))
    assert not m2.iloc[0]["month_adequate"] and np.isnan(m2.iloc[0]["energy_mu_per_day"])  # 21/31 < 90 %


def test_missing_stays_missing_not_zero():
    d = _daily_fixture(drop=[3])
    assert d["energy_met_mu"].isna().sum() == 1
    assert F.demand_monthly(d).iloc[0]["days_energy_valid"] == 30


def test_invalid_negative_values_are_masked_and_flagged_not_deleted():
    raw = pd.DataFrame({"Date": ["2020-01-01", "2020-01-02", "2020-01-03"], "A": [10.0, -1.0, 12.0], "Total": [10.0, -1.0, 12.0]})
    long, conf, corr, empty = K.clean_demand("energy_met_mu", raw, None, K.CleanLog())
    a = long[long["entity"] == "A"].sort_values("date")
    assert len(a) == 3                                   # the row is kept
    assert a["invalid_negative"].tolist() == [False, True, False]
    assert np.isnan(a["value"].iloc[1]) and a["value_reported"].iloc[1] == -1.0


def test_spike_screen_flags_but_does_not_remove_a_magnitude_typo():
    s = pd.Series(np.full(60, 100.0) + np.random.default_rng(0).normal(0, 1, 60), index=pd.date_range("2020-01-01", periods=60))
    s.iloc[30] = 10000.0
    f = K.local_spike_flags(s, "energy_met_mu")
    assert f["spike"].iloc[30] and f["magnitude_typo"].iloc[30]
    assert f["spike"].sum() == 1


def test_load_factor_above_100_is_masked_with_flag():
    d = pd.DataFrame({"date": pd.to_datetime(["2020-01-01", "2020-01-02"]), "entity": "S", "entity_type": "state_ut", "state": "S",
                      "energy_met_mu": [24.0, 60.0], "peak_met_mw": [2000.0, 2000.0], "peak_unmet_mw": [0.0, 5.0]})
    out = F.add_demand_features(d)
    assert out["load_factor_pct"].iloc[0] == pytest.approx(50.0)
    assert np.isnan(out["load_factor_pct"].iloc[1]) and out["load_factor_inconsistent"].tolist() == [False, True]
    assert out["shortfall_pct"].iloc[1] == pytest.approx(5 / 2005 * 100)


# ---------------------------------------------------------------------------
# filtering and empty selections
# ---------------------------------------------------------------------------
def _ember_fixture():
    rows = []
    for st in ["A", "B"]:
        for i, p in enumerate(pd.date_range("2020-01-01", periods=24, freq="MS")):
            rows.append({"state": st, "geo_type": "state_ut", "period": p, "year": p.year, "month": p.month, "days_in_month": p.days_in_month,
                         "gen_total_gwh": 100.0, "gen_renewables_gwh": 20.0 if st == "A" else 60.0, "gen_wind_solar_gwh": 10.0, "gen_clean_gwh": 25.0,
                         "gen_fossil_gwh": 75.0, "gen_coal_gwh": 70.0, "emis_total_ktco2": 50.0,
                         **{f"gen_{f}_gwh": 1.0 for f in C.FUELS}})
    rows.append({"state": "India Total", "geo_type": "national_total", "period": pd.Timestamp("2020-01-01"), "year": 2020, "month": 1, "days_in_month": 31,
                 "gen_total_gwh": 200.0, "gen_renewables_gwh": 80.0, "gen_wind_solar_gwh": 20.0, "gen_clean_gwh": 50.0, "gen_fossil_gwh": 150.0,
                 "gen_coal_gwh": 140.0, "emis_total_ktco2": 100.0, **{f"gen_{f}_gwh": 1.0 for f in C.FUELS}})
    return pd.DataFrame(rows)


def test_selection_excludes_national_total_and_respects_filters():
    em = _ember_fixture()
    sel = P.select(em, "2020-01-01", "2020-06-01", ["A"])
    assert set(sel["state"]) == {"A"} and sel["period"].nunique() == 6
    assert "India Total" not in P.state_list(em)


def test_window_totals_use_sum_over_sum():
    em = _ember_fixture()
    t = P.window_totals(em, "2020-01-01", "2020-12-01", ["A", "B"])
    assert t["renewable_share_pct"] == pytest.approx((20 + 60) / 200 * 100)
    assert t["gen_gwh"] == pytest.approx(2400.0) and t["n_states"] == 2


def test_empty_selections_do_not_crash():
    em = _ember_fixture()
    assert P.select(em, "2020-01-01", "2020-12-01", []).empty
    assert P.window_totals(em, "2020-01-01", "2020-12-01", []) == {}
    assert P.monthly_totals(P.select(em, "2030-01-01", "2030-12-01", ["A"])).empty
    assert P.yearly_totals(em.iloc[0:0]).empty
    assert A.generation_observations(em.iloc[0:0]) == []
    assert A.demand_observations(pd.DataFrame(), "x") == []
    assert P.monthly_energy_for(pd.DataFrame({"entity": [], "month_start": [], "energy_mu_per_day": [], "peak_met_mw_max": [], "peak_unmet_mw_max": []}),
                                ["X"], "2020-01-01", "2020-12-01").empty


def test_capacity_is_a_stock_summed_across_states_but_not_over_time():
    em = _ember_fixture()
    em["cap_solar_mw"] = 5.0
    mt = P.monthly_totals(P.select(em, "2020-01-01", "2020-12-01", ["A", "B"]))
    assert (mt["cap_solar_mw"] == 10.0).all()           # two states, same month; each month stays 10 (not 120)


def test_comparison_window_rules():
    from src import ui
    ts = pd.Timestamp
    assert ui.comparison_window(ts("2024-03-01"), ts("2024-05-01"), ts("2019-01-01")) == (ts("2023-03-01"), ts("2023-05-01"))
    assert ui.comparison_window(ts("2023-01-01"), ts("2024-12-01"), ts("2019-01-01")) == (ts("2021-01-01"), ts("2022-12-01"))
    assert ui.comparison_window(ts("2020-01-01"), ts("2021-05-01"), ts("2019-01-01")) is None    # 17 months: not comparable
    assert ui.comparison_window(ts("2019-03-01"), ts("2019-05-01"), ts("2019-01-01")) is None    # prior year not in the data
    txt, kind = ui.delta_chip(110, 100, "ref", "pct", True)
    assert txt.startswith("+10.0%") and kind == "pos"
    assert ui.delta_chip(1, None, "ref")[0] is None


# ---------------------------------------------------------------------------
# processed-data integrity (needs the pipeline output)
# ---------------------------------------------------------------------------
@needs_processed
def test_ember_hierarchy_and_national_total_hold_in_processed_tables():
    em = A.load("ember_monthly")
    assert max(K.hierarchy_residuals(em).values()) < 0.1
    assert K.national_vs_state_sum(em).abs().max() < 0.2
    assert not em.duplicated(["state", "period"]).any()


@needs_processed
def test_ember_row_counts_match_the_brief_and_nan_is_preserved():
    raw = L.load_ember_monthly()
    assert len(raw) == 238200
    tidy = K.clean_ember(raw, "monthly", K.CleanLog())
    assert tidy["value"].isna().sum() == raw["Value"].isna().sum() and len(tidy) == len(raw)
    em = A.load("ember_monthly")
    lad = em[em["state"] == "Ladakh"]
    assert lad["gen_total_gwh"].isna().sum() == 0 and lad["period"].min() == pd.Timestamp("2021-07-01")
    assert (em["gen_total_gwh"].dropna() >= 0).all()


@needs_processed
def test_processed_demand_has_unique_keys_and_no_negative_energy_or_power():
    d = A.load("demand_daily")
    assert not d.duplicated(["date", "entity"]).any()
    for c in ["energy_met_mu", "peak_met_mw", "peak_unmet_mw"]:
        assert (d[c].dropna() >= 0).all(), c
    assert d.loc[d["energy_invalid_negative"], "energy_met_mu"].isna().all()
    assert not {"Andaman and Nicobar Islands", "Lakshadweep"} & set(d["entity"])
    m = A.load("demand_monthly")
    assert not m.duplicated(["entity", "month_start"]).any()


@needs_processed
def test_peak_is_never_summed_in_monthly_table():
    d, m = A.load("demand_daily"), A.load("demand_monthly")
    x = d[(d["entity"] == "Total") & (d["date"].dt.to_period("M") == "2023-08")]
    r = m[(m["entity"] == "Total") & (m["month_start"] == "2023-08-01")].iloc[0]
    assert r["peak_met_mw_max"] == x["peak_met_mw"].max() < 300_000      # a power level, not 31 days of MW added up


@needs_processed
def test_weather_join_is_one_to_one_and_units_are_celsius():
    w, dw = A.load("weather_daily"), A.load("demand_weather_daily")
    assert not w.duplicated(["date", "entity"]).any() and not dw.duplicated(["date", "entity"]).any()
    assert w["t2m_mean_c"].between(-40, 50).all()
    assert w["utci_mean_c"].dropna().between(-50, 70).all()
    assert (w["ssrd_mean"].dropna() >= 0).all()


@needs_processed
def test_carbon_intensity_recomputation_matches_ember():
    em = A.national(A.load("ember_monthly")).dropna(subset=["emis_co2_intensity_provided_g_per_kwh"])
    diff = (em["co2_intensity_calc_g_per_kwh"] - em["emis_co2_intensity_provided_g_per_kwh"]).abs()
    assert diff.max() < 0.01


@needs_processed
def test_cea_parse_reproduces_sheet_totals():
    st, tot = L.parse_dgr2()
    sv = st.groupby("state_raw")["monitored_capacity_mw"].sum()
    tv = tot[tot["level"] == "state"].set_index("state_raw")["monitored_capacity_mw"]
    assert (sv - tv.reindex(sv.index)).abs().max() < 0.5
    assert L.cea_report_date("dgr2") == pd.Timestamp("2026-10-26")


@needs_processed
def test_raw_files_unchanged_since_pipeline_ran():
    inv = pd.read_csv(C.METADATA_DIR / "raw_file_inventory.csv")
    for _, r in inv.sample(min(8, len(inv)), random_state=1).iterrows():
        assert U.sha256_file(C.RAW_DIR / r["file"]) == r["sha256"], r["file"]


def test_line_chart_keeps_month_order_and_sorts_dates():
    from src import charts
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    df = pd.DataFrame({"name": months, "v": range(12)})
    fig = charts.line_chart(df, "name", {"v": "v"}, "t", "y", "u")
    assert list(fig.data[0].x) == months                          # not alphabetical (Apr, Aug, Dec, ...)
    assert list(fig.layout.xaxis.categoryarray) == months
    dates = pd.DataFrame({"d": pd.to_datetime(["2020-03-01", "2020-01-01", "2020-02-01"]), "v": [3, 1, 2]})
    assert list(charts.line_chart(dates, "d", {"v": "v"}, "t", "y", "u").data[0].y) == [1, 2, 3]


def test_long_chart_titles_wrap_instead_of_clipping():
    from src import charts
    t = charts.wrap_title("Demand: energy and peak power, monthly (All India, Dec 2022 - Nov 2025)")
    assert "<br>" in t and all(len(x) <= 44 for x in t.split("<br>"))
    assert charts.wrap_title("Short title") == "Short title"
    sub = charts.wrap_title("Title<br><span>thin line = raw</span>")
    assert sub.count("<br>") == 1                                  # explicit subtitle left alone


def test_semantic_colours_do_not_collide():
    assert C.RENEWABLE != C.FUEL_COLORS["wind"] and C.RENEWABLE != C.TEAL
    assert len(set(C.SEASON_COLORS.values())) == 4
    assert not set(C.SEASON_COLORS.values()) & {C.TEAL, C.WARNING, C.DANGER}


def test_alt_text_describes_the_chart():
    from src import charts, ui
    fig = charts.line_chart(pd.DataFrame({"d": pd.date_range("2020-01-01", periods=4), "v": [1, 2, 3, 4]}), "d", {"Generation": "v"}, "Monthly generation", "TWh", "TWh")
    alt = ui.chart_alt(fig)
    assert "Monthly generation" in alt and "Generation" in alt and "TWh" in alt
