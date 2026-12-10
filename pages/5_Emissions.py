import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats

from src import charts, store, ui
from src import config as C
from src import page_data as P

ui.require_data()
em = store.table("ember_monthly")
months, states_all = P.month_list(em), P.state_list(em)

ui.page_header(
    "Emissions and Carbon Intensity",
    "Power-sector CO2 emissions, how they relate to generation and the fuel mix, and the carbon intensity of each unit of electricity.",
    [("Source", "Ember, monthly: emissions (ktCO2), generation (GWh)"), ("Coverage", f"{months[0]:%b %Y} - {months[-1]:%b %Y}"),
     ("Intensity", "gCO2/kWh = sum(emissions) / sum(generation) x 1000, recomputed for every selection")])

with st.container(key="filters"):
    c1, c2, c3 = st.columns([3.2, 3.6, 1.0], vertical_alignment="bottom")
    with c1:
        start, end = ui.f_months("ember_range", months, default=(months[0], months[-1]))
    with c2:
        geo_choice = ui.f_geo()
    with c3:
        ui.reset_button("emis")
    sel_states, is_all = ui.f_states(geo_choice, states_all, P.top_states(em))

sel = P.select(em, start, end, sel_states)
if sel.empty:
    ui.no_data()
    st.stop()
mt = P.monthly_totals(sel)
mt["emis_mt"] = mt["emis_total_ktco2"] / 1000
per = ui.period_label(start, end)
cur = P.window_totals(em, start, end, sel_states)
win = ui.comparison_window(pd.Timestamp(start), pd.Timestamp(end), months[0])
prev = P.window_totals(em, win[0], win[1], sel_states) if win else {}
ref = ui.period_label(*win) if win else ""
de, ke = ui.delta_chip(cur["emissions_kt"], prev.get("emissions_kt"), ref, "pct", False) if prev else (None, "neutral")
di, ki = ui.delta_chip(cur["co2_intensity"], prev.get("co2_intensity"), ref, "pct", False) if prev else (None, "neutral")
coal_share = float(sel["gen_coal_gwh"].sum() / sel["gen_total_gwh"].sum() * 100)
ui.kpi_cards([
    dict(label="Power-sector emissions", value=ui.fnum(cur["emissions_kt"] / 1000, 0), unit="MtCO2", sub=f"{per}; sum over selected states", delta=de, delta_kind=ke, tone="warn"),
    dict(label="Carbon intensity", value=ui.fnum(cur["co2_intensity"], 0), unit="gCO2/kWh", sub=f"{per}; emissions / generation", delta=di, delta_kind=ki, tone="warn"),
    dict(label="Generation", value=ui.fnum(cur["gen_gwh"] / 1000, 1), unit="TWh", sub=f"{per}; denominator of the intensity"),
    dict(label="Coal share of generation", value=ui.fnum(coal_share, 1), unit="%", sub=f"{per}; sum of coal / sum of generation", tone="grey"),
])

tabs = st.tabs(["Trends", "Mix and emissions", "States", "Relationships"])
with tabs[0]:
    a, b = st.columns(2)
    with a:
        ui.show(charts.line_chart(mt, "period", {"Emissions": "emis_mt"}, "Power-sector emissions, monthly", "MtCO2 per month", "MtCO2",
                                  colors={"Emissions": C.FUEL_COLORS["coal"]}, rolling=12 if len(mt) >= 12 else None, height=370, rolling_label="month mean"), key="em_trend")
    with b:
        ui.show(charts.line_chart(mt, "period", {"Carbon intensity": "co2_intensity_g_per_kwh"}, "Carbon intensity of generation, monthly", "gCO2 per kWh", "gCO2/kWh",
                                  colors={"Carbon intensity": C.DANGER}, rolling=12 if len(mt) >= 12 else None, fmt=",.0f", height=370, rolling_label="month mean"), key="em_ci")
    ui.note("Intensity is recomputed as sum(emissions) / sum(generation) for the selected states and months - never an average of per-state values. "
            "It reproduces Ember's published value to within 0.01 g/kWh where both exist.")

with tabs[1]:
    a, b = st.columns(2)
    with a:
        e = mt.copy()
        for f in C.FUELS:
            e[f"emis_{f}_ktco2"] = e[f"emis_{f}_ktco2"] / 1000
        fuels_e = [f for f in C.FUELS if e[f"emis_{f}_ktco2"].fillna(0).sum() > 0]
        ui.show(charts.stacked_area(e, "period", [f"emis_{f}_ktco2" for f in fuels_e], {f"emis_{f}_ktco2": C.FUEL_LABELS[f] for f in fuels_e},
                                    {f"emis_{f}_ktco2": C.FUEL_COLORS[f] for f in fuels_e}, "Emissions by fuel", "MtCO2 per month", "MtCO2", height=380, fmt=",.1f"), key="em_by_fuel")
    with b:
        g = pd.DataFrame({"fuel": [C.FUEL_LABELS[f] for f in C.FUELS], "key": C.FUELS,
                          "gen": [sel[f"gen_{f}_gwh"].sum(min_count=1) for f in C.FUELS], "emis": [sel[f"emis_{f}_ktco2"].sum(min_count=1) for f in C.FUELS]})
        g["gen_share"] = g["gen"] / g["gen"].sum() * 100
        g["emis_share"] = g["emis"] / g["emis"].sum() * 100
        g = g[(g["gen"] > 0) | (g["emis"] > 0)].sort_values("emis_share", ascending=False)
        ui.show(charts.grouped_bar(g, "fuel", {"Share of generation": "gen_share", "Share of emissions": "emis_share"}, f"Generation share vs emissions share by fuel, {per}",
                                   "% of total", "%", colors={"Share of generation": C.DEEP_BLUE, "Share of emissions": C.DANGER}, height=380), key="em_share")
    top_e = g.iloc[0]
    zero_e = ", ".join(g.loc[g["emis"].fillna(0) <= 0, "fuel"]) or "none"
    ui.note(f"{top_e['fuel']} supplied {top_e['gen_share']:.1f}% of generation and {top_e['emis_share']:.1f}% of emissions in {per}. "
            f"Fuels with zero reported emissions here: {zero_e}.")

with tabs[2]:
    sd = sel.groupby("state").agg(e=("emis_total_ktco2", "sum"), g=("gen_total_gwh", "sum"), c=("gen_coal_gwh", "sum")).reset_index()
    min_g = st.slider("Hide states with generation below (GWh in the period)", 0, 20000, 1000, 500, key=ui.wk("em_min"))
    sd = sd[sd["g"] >= min_g]
    sd["emis_mt"] = sd["e"] / 1000
    sd["intensity"] = sd["e"] / sd["g"].where(sd["g"] > 0) * 1000
    sd["coal_share_pct"] = sd["c"] / sd["g"].where(sd["g"] > 0) * 100
    a, b = st.columns(2)
    with a:
        ui.show(charts.rank_bar(sd, "state", "emis_mt", f"Emissions by state, {per}", "MtCO2", "MtCO2", top=15, color=C.FUEL_COLORS["coal"], height=470,
                                hover_extra={"intensity": "Intensity (gCO2/kWh)"}), key="em_state_e")
    with b:
        ui.show(charts.rank_bar(sd, "state", "intensity", f"Carbon intensity by state, {per}", "gCO2/kWh", "gCO2/kWh", top=15, color=C.DANGER, fmt=",.0f", height=470,
                                hover_extra={"emis_mt": "Emissions (MtCO2)"}), key="em_state_ci")
    ui.note("Absolute emissions (left) reflect size; intensity (right) normalises by generation. A large state can have moderate intensity and still emit the most.")

with tabs[3]:
    sd = sel.groupby("state").agg(e=("emis_total_ktco2", "sum"), g=("gen_total_gwh", "sum"), c=("gen_coal_gwh", "sum")).reset_index()
    sd = sd[sd["g"] >= 1000].copy()
    sd["intensity"] = sd["e"] / sd["g"] * 1000
    sd["coal_share_pct"] = sd["c"] / sd["g"] * 100
    sd["gen_twh"], sd["emis_mt"] = sd["g"] / 1000, sd["e"] / 1000
    if len(sd) < 4:
        ui.note("Relationships across states need at least four states with >= 1,000 GWh in the period. Select more states or widen the period.", "warn")
    else:
        a, b = st.columns(2)
        with a:
            ui.show(charts.scatter(sd, "coal_share_pct", "intensity", f"Coal share vs carbon intensity, {per}", "Coal share of generation (%)", "gCO2/kWh",
                                   label="state", size="gen_twh", trend=True, height=420, hover={"gen_twh": "Generation (TWh)"}), key="em_sc1")
        with b:
            ui.show(charts.scatter(sd, "gen_twh", "emis_mt", f"Generation vs emissions, {per}", "Generation (TWh, log)", "Emissions (MtCO2, log)", label="state",
                                   logx=True, logy=True, trend=True, height=420), key="em_sc2")
        rows = []
        for xn, yn, nm in [("coal_share_pct", "intensity", "Coal share vs intensity"), ("gen_twh", "emis_mt", "Generation vs emissions")]:
            r_p, p_p = stats.pearsonr(sd[xn], sd[yn])
            r_s, p_s = stats.spearmanr(sd[xn], sd[yn])
            rows.append({"relationship": nm, "n states": len(sd), "Pearson r": r_p, "p (Pearson)": p_p, "Spearman rho": r_s, "p (Spearman)": p_s})
        st.dataframe(pd.DataFrame(rows).style.format({"Pearson r": "{:.2f}", "Spearman rho": "{:.2f}", "p (Pearson)": "{:.1e}", "p (Spearman)": "{:.1e}"}),
                     hide_index=True, width="stretch")
        ui.note("These are cross-sectional associations between states. Emissions are partly an accounting product of the fuel mix (emissions are computed "
                "from fuel-specific factors), so a strong link between coal share and intensity is expected by construction and is not evidence of a separate effect.", "warn")

    out = P.filtered_for_download(sel.sort_values(["state", "period"]), ["state", "period", "gen_total_gwh", "emis_total_ktco2", "gen_coal_gwh", "emis_coal_ktco2"])
    ui.download("Download filtered data (CSV)", out.rename(columns={"period": "month"}), "gridlens_emissions_filtered.csv", "dl_emis")
