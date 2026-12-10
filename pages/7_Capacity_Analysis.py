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
years_full = sorted(em.loc[em["geo_type"] == "state_ut"].groupby("year")["period"].nunique().loc[lambda s: s == 12].index.astype(int))

ui.page_header(
    "Capacity Analysis",
    "Installed capacity (MW, a stock) versus actual generation (GWh, energy): how intensively each fuel and state uses its capacity, and where combinations look unusual.",
    [("Capacity", "MW installed at month level (Ember)"), ("Generation", "GWh produced over the period"),
     ("Ratio", "implied capacity factor = GWh / (MW x hours / 1000)")])

with st.container(key="filters"):
    c1, c2, c3 = st.columns([3.2, 3.6, 1.0], vertical_alignment="bottom")
    with c1:
        start, end = ui.f_months("ember_range", months, default=(months[0], months[-1]))
    with c2:
        geo_choice = ui.f_geo()
    with c3:
        ui.reset_button("cap")
    sel_states, is_all = ui.f_states(geo_choice, states_all, P.top_states(em))
    year = ui.f_select("cap_year", "Year for generation vs capacity", years_full, default=years_full[-1])

sel = P.select(em, start, end, sel_states)
if sel.empty:
    ui.no_data()
    st.stop()
mt = P.monthly_totals(sel)
last = mt[mt["period"] == mt["period"].max()].iloc[0]
first_cap = mt.dropna(subset=["cap_clean_mw"]).iloc[0] if mt["cap_clean_mw"].notna().any() else None
cap_total = lambda r: np.nansum([r["cap_fossil_mw"], r["cap_clean_mw"]])
ref = f"{first_cap['period']:%b %Y}" if first_cap is not None else ""
d1, k1 = ui.delta_chip(cap_total(last), cap_total(first_cap), ref, "pct") if first_cap is not None and first_cap["period"] != last["period"] else (None, "neutral")
ds, ks = ui.delta_chip(last["cap_solar_mw"], first_cap["cap_solar_mw"], ref, "pct") if first_cap is not None and first_cap["period"] != last["period"] else (None, "neutral")
ui.kpi_cards([
    dict(label="Installed capacity", value=ui.fnum(cap_total(last) / 1000, 1), unit="GW", sub=f"Fossil + clean, as at {last['period']:%b %Y}", delta=d1, delta_kind=k1),
    dict(label="Fossil capacity", value=ui.fnum(last["cap_fossil_mw"] / 1000, 1), unit="GW", sub=f"Coal + gas + other fossil, {last['period']:%b %Y}", tone="grey"),
    dict(label="Solar capacity", value=ui.fnum(last["cap_solar_mw"] / 1000, 1), unit="GW", sub=f"As at {last['period']:%b %Y}", delta=ds, delta_kind=ks),
    dict(label="Wind capacity", value=ui.fnum(last["cap_wind_mw"] / 1000, 1), unit="GW", sub=f"As at {last['period']:%b %Y}"),
])

ui.note("Capacity and generation are different quantities: capacity is the maximum power that could be produced (MW); generation is the energy actually produced (GWh). "
        "Their ratio over a year is the implied capacity factor. Capacity is never summed over time.", "teal")

tabs = st.tabs(["Capacity trend", "Capacity vs generation", "Capacity factors", "Unusual combinations", "CEA snapshot"])
cap_fuels = ["coal", "gas", "other_fossil", "nuclear", "hydro", "bioenergy", "other_renewables", "wind", "solar"]

with tabs[0]:
    cap = mt.copy()
    for f in cap_fuels:
        cap[f"cap_{f}_mw"] = cap[f"cap_{f}_mw"] / 1000
    ui.show(charts.stacked_area(cap, "period", [f"cap_{f}_mw" for f in cap_fuels], {f"cap_{f}_mw": C.FUEL_LABELS[f] for f in cap_fuels},
                                {f"cap_{f}_mw": C.FUEL_COLORS[f] for f in cap_fuels}, "Installed capacity by fuel (stock)", "GW", "GW", height=400, fmt=",.1f"), key="cap_trend")
    ui.note("Capacity is reported for Mar 2019 onward; earlier months are missing (shown as a gap, not zero). 'Other renewables' capacity is not reported after "
            "2022 and is therefore blank rather than zero.")

cf = A.capacity_factor_table(em, int(year))
cf = cf[cf["state"].isin(sel_states)]
with tabs[1]:
    fuels_sel = st.multiselect("Fuels", ["coal", "gas", "nuclear", "hydro", "solar", "wind"], default=["coal", "gas", "hydro", "solar", "wind", "nuclear"],
                               format_func=lambda f: C.FUEL_LABELS[f], key=ui.wk("cap_fuels"))
    d = cf[cf["fuel"].isin(fuels_sel) & (cf["cap"] > 0) & (cf["gen"] > 0)].copy()
    d["gen_twh"] = d["gen"] / 1000
    d["fuel_label"] = d["fuel"].map(C.FUEL_LABELS)
    if d.empty:
        ui.no_data("No state-fuel pairs with both capacity and generation for this selection.")
    else:
        fig = charts.scatter(d, "cap", "gen_twh", f"Generation vs installed capacity, {year} (one point per state and fuel)", "Installed capacity, annual mean (MW, log)",
                             "Generation (TWh, log)", label="state", color="fuel_label", color_map={C.FUEL_LABELS[f]: C.FUEL_COLORS[f] for f in C.FUELS},
                             logx=True, logy=True, hover={"cf_pct": "Implied capacity factor (%)"}, height=480)
        xs = np.array([d["cap"].min(), d["cap"].max()])
        hrs = 8784 if int(year) % 4 == 0 else 8760
        for pct in (10, 30, 60, 90):
            fig.add_scatter(x=xs, y=xs * hrs * pct / 100 / 1e6, mode="lines", line=dict(color=C.NEUTRAL, width=1, dash="dot"), name=f"{pct}% capacity factor",
                            hoverinfo="skip")
        ui.show(fig, key="cap_scatter")
        st.caption("Dotted lines are constant capacity factors: points on a line run at that share of nameplate all year. Both axes are logarithmic.")

with tabs[2]:
    d = cf[(cf["cap"] >= 100)].dropna(subset=["cf_pct"]).copy()
    if d.empty:
        ui.no_data()
    else:
        a, b = st.columns([5, 7])
        order = ["nuclear", "coal", "hydro", "wind", "solar", "gas"]
        with a:
            d["fuel_label"] = d["fuel"].map(C.FUEL_LABELS)
            ui.show(charts.box(d, "fuel_label", "cf_pct", f"Implied capacity factor by fuel across states, {year}", "", "Capacity factor (%)", "%", height=440,
                               order=[C.FUEL_LABELS[f] for f in order if f in d["fuel"].unique()]), key="cap_box")
        with b:
            pv = d.pivot(index="state", columns="fuel", values="cf_pct")[[f for f in order if f in d["fuel"].unique()]]
            pv.columns = [C.FUEL_LABELS[c] for c in pv.columns]
            ui.show(charts.heatmap(pv, f"Capacity factor by state and fuel, {year} (states with >= 100 MW)", "CF %", "%", fmt=",.0f", zmin=0, zmax=100), key="cap_heat")
        ui.note("Capacity factors are implied from monthly capacity stocks, so they are approximate: rapidly expanding solar and wind capacity depresses the ratio for a year "
                "because new plants only produced for part of it.")

with tabs[3]:
    un = A.unusual_capacity_combos(cf)
    if un.empty:
        ui.no_data("No unusual state-fuel combinations in this selection (rule: >= 300 MW, robust z > 2.5 within fuel, zero generation, or generation above nameplate).")
    else:
        un = un.assign(fuel=un["fuel"].map(C.FUEL_LABELS), cap=un["cap"].round(0), gen=un["gen"].round(0), cf_pct=un["cf_pct"].round(1), robust_z=un["robust_z"].round(2))
        un.columns = ["State", "Fuel", "Capacity (MW, mean)", "Generation (GWh)", "Capacity factor (%)", "Robust z vs peers", "Why flagged"]
        st.dataframe(un, hide_index=True, width="stretch")
        ui.download("Download list (CSV)", un, f"gridlens_unusual_capacity_{year}.csv", "dl_unusual")
    ui.note("These are candidates for investigation, not errors: a state can legitimately run a plant harder than its peers (for example a nuclear unit near full output) or have "
            "capacity that is offline or must-run elsewhere. The cause cannot be determined from these data.", "warn")

with tabs[4]:
    st.caption("CEA operating-report snapshots for 26 Oct 2026 (retrieved 28 Oct 2026). One reporting day plus fiscal-year-to-date totals - not a time series. "
               "'Monitored capacity' covers conventional stations only and must not be compared with the Ember totals above.")
    fu = store.table("cea_dgr17_fuel")
    rg = store.table("cea_dgr3_regions")
    stn = store.table("cea_dgr2_stations")
    a, b = st.columns([6, 6])
    with a:
        fu2 = fu[~fu["particulars"].isin(["Total", "Total THERMAL"])].copy()
        fu2["fytd_actual_twh"] = fu2["fytd_actual_mu"] / 1000
        ui.show(charts.rank_bar(fu2.sort_values("fytd_actual_twh", ascending=False), "particulars", "fytd_actual_twh", "Generation by fuel, 1 Apr - 26 Oct 2026 (CEA)",
                                "TWh (1 MU = 1 GWh)", "TWh", height=360, color=C.DEEP_BLUE, top=12), key="cea_fuel")
    with b:
        r2 = rg[rg["region"] != "Total"].copy()
        r2["online"] = r2["capacity_online_mw"] / 1000
        r2["planned"] = r2["planned_maintenance_mw"] / 1000
        r2["forced"] = r2["forced_outage_mw"] / 1000
        r2["other"] = r2["other_reasons_mw"] / 1000
        ui.show(charts.stacked_bar(r2, "region", ["online", "planned", "forced", "other"], {"online": "Online", "planned": "Planned maintenance", "forced": "Forced outage",
                                                                                          "other": "Other reasons"},
                                   {"online": C.TEAL, "planned": C.WARNING, "forced": C.DANGER, "other": C.NEUTRAL}, "Monitored capacity by operating status, 26 Oct 2026",
                                   "GW", "GW", height=360, fmt=",.1f"), key="cea_region")
    cc = store.table("cea_coal_check")
    cc = cc.assign(ember_period=pd.to_datetime(cc["ember_period"]).dt.strftime("%b %Y"))
    cc.columns = ["Fuel", "CEA monitored (MW), 26 Oct 2026", "Ember capacity (MW)", "Ember month", "CEA / Ember"]
    st.markdown("**Fuel-matched sanity check** (dates are ~11 months apart, definitions differ, so only rough agreement is expected):")
    st.dataframe(cc, hide_index=True, width="stretch", column_config={"CEA / Ember": st.column_config.NumberColumn(format="%.3f"),
                                                                       "CEA monitored (MW), 26 Oct 2026": st.column_config.NumberColumn(format="%,.0f"),
                                                                       "Ember capacity (MW)": st.column_config.NumberColumn(format="%,.0f")})
    top = stn.nlargest(10, "monitored_capacity_mw")[["station", "state", "sector", "plant_type", "monitored_capacity_mw", "today_actual_mu"]]
    top.columns = ["Station", "State", "Sector", "Type", "Monitored capacity (MW)", "Generation on 26 Oct (MU)"]
    st.markdown("**Ten largest monitored stations:**")
    st.dataframe(top, hide_index=True, width="stretch")
