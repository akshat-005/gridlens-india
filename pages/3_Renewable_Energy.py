import numpy as np
import pandas as pd
import streamlit as st

from src import analysis as A
from src import charts, store, ui
from src import config as C
from src import page_data as P

ui.require_data()
em = store.table("ember_monthly")
months, states_all = P.month_list(em), P.state_list(em)

ui.page_header(
    "Renewable Energy",
    "How much of India's electricity comes from renewables, which sources drive it, how fast each is growing and how it varies by state and season.",
    [("Source", "Ember, monthly generation (GWh)"), ("Coverage", f"{months[0]:%b %Y} - {months[-1]:%b %Y}"),
     ("Definition", "Renewables = hydro + solar + wind + bioenergy + other renewables; Clean = renewables + nuclear")])

with st.container(key="filters"):
    c1, c2, c3 = st.columns([3.2, 3.6, 1.0], vertical_alignment="bottom")
    with c1:
        start, end = ui.f_months("ember_range", months, default=(months[0], months[-1]))
    with c2:
        geo_choice = ui.f_geo()
    with c3:
        ui.reset_button("ren")
    sel_states, is_all = ui.f_states(geo_choice, states_all, P.top_states(em))

sel = P.select(em, start, end, sel_states)
if sel.empty:
    ui.no_data()
    st.stop()
mt = P.monthly_totals(sel)
per = ui.period_label(start, end)
cur = P.window_totals(em, start, end, sel_states)
nonren = cur["gen_gwh"] - cur["renewables_gwh"]
win = ui.comparison_window(pd.Timestamp(start), pd.Timestamp(end), months[0])
prev = P.window_totals(em, win[0], win[1], sel_states) if win else {}
ref = ui.period_label(*win) if win else ""
dr, kr = ui.delta_chip(cur["renewable_share_pct"], prev.get("renewable_share_pct"), ref, "pp", True) if prev else (None, "neutral")
dw, kw = ui.delta_chip(cur["wind_solar_share_pct"], prev.get("wind_solar_share_pct"), ref, "pp", True) if prev else (None, "neutral")
ui.kpi_cards([
    dict(label="Renewable share", value=ui.fnum(cur["renewable_share_pct"], 1), unit="%", sub=f"{per}; sum of renewables / sum of generation", delta=dr, delta_kind=kr, tone="teal"),
    dict(label="Wind + solar share", value=ui.fnum(cur["wind_solar_share_pct"], 1), unit="%", sub=f"{per}; excludes hydro", delta=dw, delta_kind=kw, tone="teal"),
    dict(label="Renewable generation", value=ui.fnum(cur["renewables_gwh"] / 1000, 1), unit="TWh", sub=f"{per}; hydro, solar, wind, bio, other"),
    dict(label="Non-renewable generation", value=ui.fnum(nonren / 1000, 1), unit="TWh", sub=f"{per}; coal, gas, nuclear, other fossil", tone="grey"),
])

tabs = st.tabs(["Share over time", "Sources", "States", "Growth", "Seasonality"])

with tabs[0]:
    a, b = st.columns([7, 5])
    with a:
        ui.show(charts.line_chart(mt, "period", {"Renewables (incl. hydro)": "renewable_share_pct", "Wind + solar": "wind_solar_share_pct",
                                                 "Clean (renewables + nuclear)": "clean_share_pct"},
                                  "Share of generation by source group, monthly", "% of generation", "%",
                                  colors={"Renewables (incl. hydro)": C.RENEWABLE, "Wind + solar": C.WARNING, "Clean (renewables + nuclear)": C.DEEP_BLUE},
                                  dashes={"Clean (renewables + nuclear)": "dash"},
                                  rolling=12 if len(mt) >= 12 else None, height=380, rolling_label="month mean"), key="re_share")
    with b:
        yr = P.yearly_totals(sel)
        yr["Renewable"] = yr["gen_renewables_gwh"] / 1000
        yr["Non-renewable"] = (yr["gen_total_gwh"] - yr["gen_renewables_gwh"]) / 1000
        yr["label"] = np.where(yr["months"] < 12, yr["year"].astype(str) + f" ({'partial'})", yr["year"].astype(str))
        ui.show(charts.stacked_bar(yr, "label", ["Renewable", "Non-renewable"], {}, {"Renewable": C.RENEWABLE, "Non-renewable": C.FUEL_COLORS["coal"]},
                                   "Renewable vs non-renewable generation by year", "TWh", "TWh", height=380, fmt=",.0f"), key="re_vs")
    st.caption("Partial calendar years (fewer than 12 months in the selected period) are labelled; do not compare their totals with full years.")

with tabs[1]:
    ren_fuels = ["solar", "wind", "hydro", "bioenergy", "other_renewables"]
    a, b = st.columns([7, 5])
    with a:
        mix = mt.copy()
        for f in ren_fuels:
            mix[f"gen_{f}_gwh"] = mix[f"gen_{f}_gwh"] / 1000
        ui.show(charts.stacked_area(mix, "period", [f"gen_{f}_gwh" for f in ren_fuels], {f"gen_{f}_gwh": C.FUEL_LABELS[f] for f in ren_fuels},
                                    {f"gen_{f}_gwh": C.FUEL_COLORS[f] for f in ren_fuels}, "Renewable generation by source", "TWh per month", "TWh",
                                    height=380, fmt=",.2f"), key="re_sources")
    with b:
        tot = pd.DataFrame({"source": [C.FUEL_LABELS[f] for f in ren_fuels], "key": ren_fuels,
                            "twh": [sel[f"gen_{f}_gwh"].sum(min_count=1) / 1000 for f in ren_fuels]})
        tot["share_of_renewables_pct"] = tot["twh"] / tot["twh"].sum() * 100
        fig = charts.rank_bar(tot, "source", "twh", f"Renewable sources, {per}", "Generation (TWh)", "TWh", height=380,
                              hover_extra={"share_of_renewables_pct": "Share of renewable generation (%)"})
        fig.update_traces(marker_color=[C.FUEL_COLORS[k] for k in tot.sort_values("twh")["key"]])
        ui.show(fig, key="re_src_bar")

with tabs[2]:
    sd = sel.groupby("state").agg(ren=("gen_renewables_gwh", "sum"), ws=("gen_wind_solar_gwh", "sum"), tot=("gen_total_gwh", "sum")).reset_index()
    min_gwh = st.slider("Hide states with generation below (GWh in the period)", 0, 20000, 500, 100, key=ui.wk("re_min"),
                        help="Shares of very small systems are volatile; they are hidden, not deleted.")
    sd = sd[sd["tot"] >= min_gwh]
    sd["renewable_share_pct"] = sd["ren"] / sd["tot"] * 100
    sd["wind_solar_share_pct"] = sd["ws"] / sd["tot"] * 100
    sd["gen_twh"] = sd["tot"] / 1000
    a, b = st.columns(2)
    with a:
        ui.show(charts.rank_bar(sd, "state", "renewable_share_pct", f"Renewable share by state, {per}", "Renewables share (%)", "%", top=15, color=C.RENEWABLE,
                                height=460, hover_extra={"gen_twh": "State generation (TWh)"}), key="re_state_share")
    with b:
        ui.show(charts.rank_bar(sd, "state", "wind_solar_share_pct", f"Wind + solar share by state, {per}", "Wind + solar share (%)", "%", top=15,
                                color=C.WARNING, height=460, hover_extra={"gen_twh": "State generation (TWh)"}), key="re_state_ws")
    ui.note("Shares compare composition, not size: a small state with one hydro plant can reach 100%. Read them next to the state's generation (hover).")

with tabs[3]:
    yr = P.yearly_totals(sel)
    full = yr[yr["months"] == 12].set_index("year")
    if len(full) < 2:
        ui.note("Growth rates need at least two complete calendar years in the selected period (12 months each). Widen the period.", "warn")
    else:
        g = pd.DataFrame({"Solar": full["gen_solar_gwh"], "Wind": full["gen_wind_gwh"], "Hydro": full["gen_hydro_gwh"],
                          "All renewables": full["gen_renewables_gwh"], "Total generation": full["gen_total_gwh"]})
        yoy = (g.pct_change() * 100).dropna(how="all").reset_index()
        yoy["year"] = yoy["year"].astype(str)
        a, b = st.columns([7, 5])
        with a:
            ui.show(charts.grouped_bar(yoy, "year", {c: c for c in ["Solar", "Wind", "Hydro", "All renewables", "Total generation"]},
                                       "Year-on-year growth of generation (complete years)", "% change vs previous year", "%",
                                       colors={"Solar": C.FUEL_COLORS["solar"], "Wind": C.FUEL_COLORS["wind"], "Hydro": C.FUEL_COLORS["hydro"],
                                               "All renewables": C.RENEWABLE, "Total generation": C.NEUTRAL}, height=380), key="re_yoy")
        with b:
            n = int(full.index.max() - full.index.min())
            cagr = pd.DataFrame({"source": g.columns, "cagr": [A.cagr(g[c].iloc[0], g[c].iloc[-1], n) for c in g.columns]})
            ui.show(charts.rank_bar(cagr, "source", "cagr", f"Compound annual growth, {full.index.min()}-{full.index.max()}", "% per year", "%", height=380,
                                    color=C.RENEWABLE), key="re_cagr")
        ui.note("Growth is computed on complete calendar years only. Solar grows from a small base, so large percentages do not mean large absolute additions - compare with the TWh chart.")

with tabs[4]:
    s = mt.assign(month=mt["period"].dt.month, year=mt["period"].dt.year)
    s["month_name"] = s["period"].dt.strftime("%b")
    order = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    if s["year"].nunique() < 2:
        ui.note("Seasonality needs more than one year in the selected period to be meaningful; single-year profiles are shown but not averaged.", "warn")
    cm = s.groupby("month").agg(ren=("gen_renewables_gwh", "sum"), sol=("gen_solar_gwh", "sum"), win=("gen_wind_gwh", "sum"),
                                hyd=("gen_hydro_gwh", "sum"), tot=("gen_total_gwh", "sum")).reset_index()
    for k in ["ren", "sol", "win", "hyd"]:
        cm[k] = cm[k] / cm["tot"] * 100
    cm["name"] = cm["month"].map(lambda m: order[m - 1])
    a, b = st.columns([6, 6])
    with a:
        ui.show(charts.line_chart(cm, "name", {"Renewables": "ren", "Solar": "sol", "Wind": "win", "Hydro": "hyd"},
                                  "Share of generation by calendar month", "% of generation", "%",
                                  colors={"Renewables": C.RENEWABLE, "Solar": C.FUEL_COLORS["solar"], "Wind": C.FUEL_COLORS["wind"], "Hydro": C.FUEL_COLORS["hydro"]},
                                  mode="lines+markers", height=380), key="re_season")
    with b:
        ui.show(charts.box(s, "month_name", "renewable_share_pct", "Spread of monthly renewable share by calendar month", "", "Renewable share (%)", "%",
                           color=C.RENEWABLE, height=380, order=order), key="re_season_box")
    hi, lo = cm.loc[cm["ren"].idxmax()], cm.loc[cm["ren"].idxmin()]
    top_src = cm.loc[cm["ren"].idxmax(), ["sol", "win", "hyd"]].astype(float)
    ui.note(f"In the selected period the renewable share is highest in {hi['name']} ({hi['ren']:.1f}%) and lowest in {lo['name']} ({lo['ren']:.1f}%). "
            f"Solar contributes {cm['sol'].min():.1f}-{cm['sol'].max():.1f}% across months, wind {cm['win'].min():.1f}-{cm['win'].max():.1f}% and hydro "
            f"{cm['hyd'].min():.1f}-{cm['hyd'].max():.1f}%. This describes the data; it does not by itself identify weather as the cause.")
