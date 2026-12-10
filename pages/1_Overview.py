import pandas as pd
import streamlit as st

from src import analysis as A
from src import charts, store, ui
from src import config as C
from src import page_data as P

ui.require_data()
em, dm = store.table("ember_monthly"), store.table("demand_monthly")
months, states_all = P.month_list(em), P.state_list(em)
d_first, d_last = dm["month_start"].min(), dm["month_start"].max()

ui.page_header(
    "GridLens India",
    "Understanding India's electricity system through data: generation, fuel mix, demand, peak power and power-sector emissions "
    "from public datasets, explored and audited end to end.",
    [("Generation", f"{months[0]:%b %Y} - {months[-1]:%b %Y} (Ember, monthly)"),
     ("Demand", f"{d_first:%b %Y} - {dm['month_start'].max():%b %Y} (daily files)"),
     ("Latest generation month", f"{months[-1]:%B %Y}"),
     ("!Static dataset", "files supplied once; not a live feed")])

with st.container(key="filters"):
    c1, c2, c3 = st.columns([3.2, 3.6, 1.0], vertical_alignment="bottom")
    with c1:
        start, end = ui.f_months("ember_range", months, default=(months[-36], months[-1]))
    with c2:
        geo_choice = ui.f_geo()
    with c3:
        ui.reset_button("overview")
    sel_states, is_all = ui.f_states(geo_choice, states_all, P.top_states(em))

sel = P.select(em, start, end, sel_states)
if sel.empty:
    ui.no_data()
    st.stop()

geo = "All India" if is_all else f"{len(sel_states)} selected state(s)"
per = ui.period_label(start, end)
cur = P.window_totals(em, start, end, sel_states)
win = ui.comparison_window(pd.Timestamp(start), pd.Timestamp(end), months[0])
prev = P.window_totals(em, win[0], win[1], sel_states) if win else {}
ref = ui.period_label(*win) if win else ""

# --- KPI cards ---------------------------------------------------------------------------------------------
d1, k1 = ui.delta_chip(cur["gen_gwh"], prev.get("gen_gwh"), ref, "pct", higher_is_good=None) if prev else (None, "neutral")
d2, k2 = ui.delta_chip(cur["renewable_share_pct"], prev.get("renewable_share_pct"), ref, "pp", higher_is_good=True) if prev else (None, "neutral")
d4, k4 = ui.delta_chip(cur["co2_intensity"], prev.get("co2_intensity"), ref, "pct", higher_is_good=False) if prev else (None, "neutral")

entities = P.demand_entities(dm, sel_states, is_all)
de = P.monthly_energy_for(dm, entities, start, end).dropna(subset=["energy_mu_per_day"])
overlap = bool(len(de))
if overlap:
    mean_mu = de["energy_mu_per_day"].mean()
    d3 = k3 = None
    # the comparison is rebuilt from the part of the selection the demand files actually cover, and shown only if both
    # windows contain the same number of adequate months
    o_a, o_b = max(pd.Timestamp(start), d_first), min(pd.Timestamp(end), d_last)
    win_d = ui.comparison_window(o_a, o_b, d_first) if o_a <= o_b else None
    if win_d:
        dprev = P.monthly_energy_for(dm, entities, win_d[0], win_d[1]).dropna(subset=["energy_mu_per_day"])
        if len(dprev) == len(de):
            d3, k3 = ui.delta_chip(mean_mu, dprev["energy_mu_per_day"].mean(), ui.period_label(*win_d), "pct", higher_is_good=None)
    card3 = dict(label="Electricity supplied (energy met)", value=ui.fnum(mean_mu, 0), unit="MU/day",
                 sub=f"Mean daily, {ui.period_label(de['month_start'].min(), de['month_start'].max())}; {len(de)} months with >=90% of days",
                 delta=d3, delta_kind=k3 or "neutral")
else:
    card3 = dict(label="Demand data coverage", value=f"to {d_last:%b %Y}", unit="",
                 sub="The selected period has no demand observations (daily files end April 2024)", tone="grey")

latest = sel[sel["period"] == sel["period"].max()]
latest_ci = float(latest["emis_total_ktco2"].sum() / latest["gen_total_gwh"].sum() * 1000) if latest["gen_total_gwh"].sum() else float("nan")
ui.kpi_cards([
    dict(label="Total generation", value=ui.fnum(cur["gen_gwh"] / 1000, 1), unit="TWh", sub=f"{per} - {geo}", delta=d1, delta_kind=k1),
    dict(label="Renewable share", value=ui.fnum(cur["renewable_share_pct"], 1), unit="%",
         sub=f"Renewables incl. hydro / total; wind + solar {cur['wind_solar_share_pct']:.1f}%", delta=d2, delta_kind=k2, tone="teal"),
    card3,
    dict(label="Carbon intensity of generation", value=ui.fnum(cur["co2_intensity"], 0), unit="gCO2/kWh",
         sub=f"{per}; emissions {cur['emissions_kt'] / 1000:,.0f} MtCO2; latest month ({sel['period'].max():%b %Y}) {latest_ci:,.0f}",
         delta=d4, delta_kind=k4, tone="warn"),
])

# --- charts -----------------------------------------------------------------------------------------------
mt = P.monthly_totals(sel)
mt["gen_twh"] = mt["gen_total_gwh"] / 1000
a, b = st.columns([7, 5])
with a:
    ui.show(charts.line_chart(mt, "period", {"Monthly generation": "gen_twh"}, "Electricity generation, monthly", "TWh per month", "TWh",
                              colors={"Monthly generation": C.DEEP_BLUE}, rolling=12 if len(mt) >= 12 else None, fmt=",.1f", height=380,
                              rolling_label="month mean"), key="ov_trend")
with b:
    mix = mt.copy()
    for f in C.FUELS:
        mix[f"gen_{f}_gwh"] = mix[f"gen_{f}_gwh"] / 1000
    ui.show(charts.stacked_area(mix, "period", [f"gen_{f}_gwh" for f in C.FUELS], {f"gen_{f}_gwh": C.FUEL_LABELS[f] for f in C.FUELS},
                                {f"gen_{f}_gwh": C.FUEL_COLORS[f] for f in C.FUELS}, "Generation mix by fuel", "TWh per month", "TWh",
                                height=380, fmt=",.1f"), key="ov_mix")

a, b = st.columns([5, 7])
with a:
    g = sel.groupby("state").agg(gen=("gen_total_gwh", "sum"), ren=("gen_renewables_gwh", "sum")).reset_index()
    g["gen_twh"] = g["gen"] / 1000
    g["renewable_share_pct"] = g["ren"] / g["gen"].where(g["gen"] > 0) * 100
    ui.show(charts.rank_bar(g, "state", "gen_twh", f"Top states by generation, {per}", "Generation (TWh)", "TWh", top=10,
                            color_col="renewable_share_pct", colorscale=[[0, "#C9D3DF"], [1, C.RENEWABLE]], color_title="darker green = higher renewable share",
                            hover_extra={"renewable_share_pct": "Renewable share (%)"}, height=380), key="ov_states")
with b:
    if overlap:
        dd = P.monthly_energy_for(dm, entities, start, end)
        shown_note = f"{geo}, {per}"
    else:
        dd = P.monthly_energy_for(dm, entities, d_last - pd.DateOffset(months=35), d_last)
        shown_note = f"{geo}; selected period is outside the demand window, showing the latest 36 months"
    dd["peak_gw"] = dd["peak_met_mw_max"] / 1000
    if is_all:
        ui.show(charts.dual_axis(dd, "month_start", ("energy_mu_per_day", "Energy met (MU/day)", C.DEEP_BLUE),
                                 ("peak_gw", "Highest daily peak, reported total (GW)", C.DEMAND), f"Demand: energy and peak power, monthly ({shown_note})", height=380),
                key="ov_demand")
    else:
        ui.show(charts.line_chart(dd, "month_start", {"Energy met": "energy_mu_per_day"}, f"Demand: energy met, monthly ({shown_note})",
                                  "MU per day", "MU/day", colors={"Energy met": C.DEEP_BLUE}, height=380), key="ov_demand")
        st.caption("Peak power (MW) is not summed across states, so the peak line is shown for All India only.")

# --- observations ----------------------------------------------------------------------------------------
ui.section("Key observations", "Computed from the filtered data above. Descriptive only - no causes are inferred.")
obs = A.generation_observations(sel)
obs.append({"metric": "Carbon intensity", "period": per, "kind": "descriptive",
            "text": f"Generation emitted {cur['co2_intensity']:,.0f} gCO2/kWh on average (sum of emissions / sum of generation); "
                    f"{cur['emissions_kt'] / 1000:,.0f} MtCO2 in total."})
if overlap:
    daily = store.table("demand_daily")
    ents = entities
    lo, hi = max(pd.Timestamp(start), daily["date"].min()), min(pd.Timestamp(end) + pd.offsets.MonthEnd(0), daily["date"].max())
    label = "All India" if is_all else (", ".join(sel_states) if len(sel_states) <= 3 else f"{len(sel_states)} states")
    if is_all:
        obs.extend(A.demand_observations(P.daily_for(daily, ents, lo, hi), label))
ui.observations(obs[:8])
