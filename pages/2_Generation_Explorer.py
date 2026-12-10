import pandas as pd
import streamlit as st

from src import charts, store, ui
from src import config as C
from src import page_data as P

ui.require_data()
em = store.table("ember_monthly")
months, states_all = P.month_list(em), P.state_list(em)

ui.page_header(
    "Generation Explorer",
    "Explore monthly electricity generation by fuel and state: trends, mix, fuel-wise totals and state rankings, with the filtered data downloadable.",
    [("Source", "Ember, monthly, GWh"), ("Coverage", f"{months[0]:%b %Y} - {months[-1]:%b %Y}"),
     ("Unit", "TWh = 1,000 GWh; share = % of total generation")])

fuel_opts = C.FUELS
with st.container(key="filters"):
    r1 = st.columns([3.2, 3.6, 1.0], vertical_alignment="bottom")
    with r1[0]:
        start, end = ui.f_months("ember_range", months, default=(months[0], months[-1]))
    with r1[1]:
        geo_choice = ui.f_geo()
    with r1[2]:
        ui.reset_button("gen")
    sel_states, is_all = ui.f_states(geo_choice, states_all, P.top_states(em))
    r2 = st.columns([4.6, 2.2, 2.0])
    with r2[0]:
        fuels = ui.f_multi("gen_fuels", "Fuels", fuel_opts, default=["coal", "gas", "nuclear", "hydro", "solar", "wind"],
                           format_func=lambda f: C.FUEL_LABELS[f])
    with r2[1]:
        mode = ui.f_radio("gen_mode", "Value", ["Generation (TWh)", "Share of total (%)"])
    with r2[2]:
        smooth = st.toggle("Smooth (12-mo)", value=False, key=ui.wk("gen_smooth"), help="12-month rolling mean, applied to the trend lines only")

sel = P.select(em, start, end, sel_states)
if sel.empty or not fuels:
    ui.no_data("Select at least one state and one fuel, and a period that contains data.")
    st.stop()

mt = P.monthly_totals(sel)
per = ui.period_label(start, end)
share = mode.startswith("Share")
for f in C.FUELS:
    mt[f"v_{f}"] = (mt[f"gen_{f}_gwh"] / mt["gen_total_gwh"] * 100) if share else mt[f"gen_{f}_gwh"] / 1000
unit, ytitle = ("%", "Share of total generation (%)") if share else ("TWh", "TWh per month")
geo = "All India" if is_all else f"{len(sel_states)} states"

a, b = st.columns([7, 5])
with a:
    series = {C.FUEL_LABELS[f]: f"v_{f}" for f in fuels}
    ui.show(charts.line_chart(mt, "period", series, f"Generation by fuel, monthly ({geo})", ytitle, unit,
                              colors={C.FUEL_LABELS[f]: C.FUEL_COLORS[f] for f in fuels}, rolling=12 if smooth and len(mt) >= 12 else None,
                              fmt=",.1f", height=400, rolling_label="month mean"), key="ge_trend")
with b:
    tot = P.window_totals(em, start, end, sel_states)
    fuel_tot = pd.DataFrame({"fuel": [C.FUEL_LABELS[f] for f in fuels], "key": fuels,
                             "gwh": [sel[f"gen_{f}_gwh"].sum(min_count=1) for f in fuels]})
    fuel_tot["twh"] = fuel_tot["gwh"] / 1000
    fuel_tot["share_pct"] = fuel_tot["gwh"] / tot["gen_gwh"] * 100
    fig = charts.rank_bar(fuel_tot, "fuel", "twh", f"Fuel-wise generation, {per}", "Generation (TWh)", "TWh", top=12, fmt=",.1f",
                          height=400, hover_extra={"share_pct": "Share of total (%)"})
    fig.update_traces(marker_color=[C.FUEL_COLORS[k] for k in fuel_tot.sort_values("twh")["key"]])
    ui.show(fig, key="ge_fuels")

a, b = st.columns([7, 5])
with a:
    mix = mt.copy()
    for f in C.FUELS:
        mix[f"gen_{f}_gwh"] = mix[f"gen_{f}_gwh"] / 1000
    ui.show(charts.stacked_area(mix, "period", [f"gen_{f}_gwh" for f in C.FUELS], {f"gen_{f}_gwh": C.FUEL_LABELS[f] for f in C.FUELS},
                                {f"gen_{f}_gwh": C.FUEL_COLORS[f] for f in C.FUELS}, f"Generation mix, all fuels ({geo})", "TWh per month", "TWh",
                                share=share, height=400, fmt=",.1f"), key="ge_mix")
with b:
    rank_by = st.selectbox("Rank states by", ["total"] + fuels, format_func=lambda f: "Total generation" if f == "total" else C.FUEL_LABELS[f],
                           key=ui.wk("gen_rank"))
    col = "gen_total_gwh" if rank_by == "total" else f"gen_{rank_by}_gwh"
    rk = sel.groupby("state").agg(v=(col, "sum"), tot=("gen_total_gwh", "sum")).reset_index()
    rk["twh"] = rk["v"] / 1000
    rk["share_pct"] = rk["v"] / rk["tot"].where(rk["tot"] > 0) * 100
    label = "total generation" if rank_by == "total" else C.FUEL_LABELS[rank_by].lower() + " generation"
    fig = charts.rank_bar(rk, "state", "twh", f"Top states by {label}, {per}", "Generation (TWh)", "TWh", top=12, height=360,
                          color=C.FUEL_COLORS.get(rank_by, C.DEEP_BLUE), hover_extra={"share_pct": "Share of the state's generation (%)"})
    ui.show(fig, key="ge_rank")

with st.expander("Filtered data (monthly, by state)", expanded=False):
    cols = ["state", "period"] + [f"gen_{f}_gwh" for f in fuels] + ["gen_total_gwh"]
    out = P.filtered_for_download(sel.sort_values(["state", "period"]), cols).rename(columns={"period": "month"})
    st.dataframe(out, hide_index=True, width="stretch", height=300)
    ui.download("Download filtered data (CSV)", out, "gridlens_generation_filtered.csv", "dl_gen")
    st.caption("Values are GWh per state per month exactly as filtered above (1 TWh = 1,000 GWh). Missing observations stay blank - they are not zero.")
