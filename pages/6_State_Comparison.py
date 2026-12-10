import numpy as np
import pandas as pd
import streamlit as st

from src import charts, store, ui
from src import config as C
from src import page_data as P

ui.require_data()
em, dm = store.table("ember_monthly"), store.table("demand_monthly")
months, states_all = P.month_list(em), P.state_list(em)
dmonths = sorted(dm["month_start"].unique())
regions = store.state_regions()

ui.page_header(
    "State Comparison",
    "Compare states on a common period, using totals, shares or per-unit-capacity measures - each chart states which basis it uses.",
    [("Generation basis", "Ember GWh, 2019-2025"), ("Demand basis", "daily files, energy met (MU) and peak power (MW), 2013-2024"),
     ("!No map", "no state geometry was supplied, so rankings and heatmaps replace a choropleth")])

with st.container(key="filters"):
    r0 = st.columns([3.0, 5.0, 1.0], vertical_alignment="bottom")
    with r0[0]:
        dataset = ui.f_radio("cmp_dataset", "Dataset", ["Generation and emissions", "Demand and peak"])
    with r0[2]:
        ui.reset_button("cmp")
    if dataset == "Generation and emissions":
        opts = {"Generation (GWh)": "gen_gwh", "Renewable share (%)": "renewable_share_pct", "Wind + solar share (%)": "wind_solar_share_pct",
                "Coal share (%)": "coal_share_pct", "Emissions (ktCO2)": "emissions_kt", "Carbon intensity (gCO2/kWh)": "co2_intensity",
                "Generation per MW of installed capacity (GWh/MW)": "gen_per_mw"}
        r1 = st.columns([3.2, 3.2, 2.4])
        with r1[0]:
            start, end = ui.f_months("ember_range", months, default=(months[-12], months[-1]), label="Common period")
        with r1[1]:
            metric_label = ui.f_select("cmp_metric_gen", "Metric", list(opts), default="Renewable share (%)")
        with r1[2]:
            basis = ui.f_select("cmp_basis", "Basis", ["Absolute", "Share of selected states (%)", "Index (period start = 100)"], default="Absolute")
        avail = states_all
    else:
        opts = {"Mean daily energy met (MU/day)": "energy_mu_per_day", "Highest daily peak met (MW)": "peak_met_mw_max", "Mean shortfall at peak (%)": "shortfall",
                "Mean reported unmet peak (MW)": "peak_unmet_mw_mean"}
        r1 = st.columns([3.2, 3.2, 2.4])
        with r1[0]:
            start, end = ui.f_months("cmp_demand_months", dmonths, default=(dmonths[-36], dmonths[-1]), label="Common period")
        with r1[1]:
            metric_label = ui.f_select("cmp_metric_dem", "Metric", list(opts), default="Mean daily energy met (MU/day)")
        with r1[2]:
            basis = ui.f_select("cmp_basis", "Basis", ["Absolute", "Share of selected states (%)", "Index (period start = 100)"], default="Absolute")
        avail = P.demand_state_options(dm)
    default_sel = P.top_states(em, 8) if dataset.startswith("Gen") else [s for s in P.top_states(em, 8) if s in avail]
    states = ui.f_multi("cmp_states", "States / UTs to compare", avail, default=default_sel)
metric = opts[metric_label]
if not states:
    ui.no_data("Select at least one state to compare.")
    st.stop()
per = ui.period_label(start, end)

if dataset.startswith("Gen"):
    sel = P.select(em, start, end, states)
    if sel.empty:
        ui.no_data()
        st.stop()
    g = sel.groupby("state").agg(gen_gwh=("gen_total_gwh", "sum"), ren=("gen_renewables_gwh", "sum"), ws=("gen_wind_solar_gwh", "sum"),
                                 coal=("gen_coal_gwh", "sum"), emissions_kt=("emis_total_ktco2", "sum"),
                                 cap=("cap_clean_mw", "mean"), capf=("cap_fossil_mw", "mean"), months=("period", "nunique")).reset_index()
    g["renewable_share_pct"] = g["ren"] / g["gen_gwh"].where(g["gen_gwh"] > 0) * 100
    g["wind_solar_share_pct"] = g["ws"] / g["gen_gwh"].where(g["gen_gwh"] > 0) * 100
    g["coal_share_pct"] = g["coal"] / g["gen_gwh"].where(g["gen_gwh"] > 0) * 100
    g["co2_intensity"] = g["emissions_kt"] / g["gen_gwh"].where(g["gen_gwh"] > 0) * 1000
    capsum = g[["cap", "capf"]].sum(axis=1, min_count=1)
    g["gen_per_mw"] = g["gen_gwh"] / capsum.where(capsum > 0)
    value_col = metric
    is_share_metric = metric.endswith("share_pct") or metric in ("co2_intensity", "gen_per_mw")
    unit = metric_label.split("(")[-1].rstrip(")")
    # time series for small multiples / heatmap
    ts = sel.copy()
    ts_agg = ts.groupby(["state", "period"]).agg(gen_gwh=("gen_total_gwh", "sum"), ren=("gen_renewables_gwh", "sum"), ws=("gen_wind_solar_gwh", "sum"),
                                                coal=("gen_coal_gwh", "sum"), emissions_kt=("emis_total_ktco2", "sum")).reset_index()
    ts_agg["renewable_share_pct"] = ts_agg["ren"] / ts_agg["gen_gwh"].where(ts_agg["gen_gwh"] > 0) * 100
    ts_agg["wind_solar_share_pct"] = ts_agg["ws"] / ts_agg["gen_gwh"].where(ts_agg["gen_gwh"] > 0) * 100
    ts_agg["coal_share_pct"] = ts_agg["coal"] / ts_agg["gen_gwh"].where(ts_agg["gen_gwh"] > 0) * 100
    ts_agg["co2_intensity"] = ts_agg["emissions_kt"] / ts_agg["gen_gwh"].where(ts_agg["gen_gwh"] > 0) * 1000
    ts_agg["gen_per_mw"] = np.nan
    tcol, tkey = "period", "state"
    basis_text = {"gen_gwh": "Absolute totals (GWh) over the common period - larger states naturally rank higher; switch the basis to compare shares.",
                  "emissions_kt": "Absolute totals (ktCO2) over the common period - reflects state size as well as fuel mix.",
                  "gen_per_mw": "Generation per MW of mean installed (fossil + clean) capacity - a per-unit-capacity measure, comparable across sizes. Approximate: capacity "
                                "is a monthly stock and Ember reports it with gaps."}.get(metric, "Share or ratio measure (sum over the common period / sum over the period) - comparable across states of different size.")
else:
    d = dm[dm["month_start"].between(pd.Timestamp(start), pd.Timestamp(end)) & (dm["entity_type"] == "state_ut") & dm["state"].isin(states)]
    if d.empty:
        ui.no_data()
        st.stop()
    daily = store.table("demand_daily")
    dd = daily[daily["date"].between(pd.Timestamp(start), pd.Timestamp(end) + pd.offsets.MonthEnd(0)) & (daily["entity_type"] == "state_ut") & daily["state"].isin(states)]
    g = d.groupby("entity").agg(energy_mu_per_day=("energy_mu_per_day", "mean"), peak_met_mw_max=("peak_met_mw_max", "max"),
                                peak_unmet_mw_mean=("peak_unmet_mw_mean", "mean"), months=("month_start", "nunique")).reset_index().rename(columns={"entity": "state"})
    sh = dd.groupby("entity")["shortfall_pct"].mean()
    g["shortfall"] = g["state"].map(sh)
    value_col = metric
    unit = {"energy_mu_per_day": "MU/day", "peak_met_mw_max": "MW", "shortfall": "%", "peak_unmet_mw_mean": "MW"}[metric]
    ts_agg = d.drop(columns="state").rename(columns={"entity": "state", "month_start": "period"})
    ts_agg = ts_agg.assign(shortfall=ts_agg["peak_unmet_mw_mean"] / (ts_agg["peak_met_mw_mean"] + ts_agg["peak_unmet_mw_mean"]) * 100)
    basis_text = {"energy_mu_per_day": "Absolute mean daily energy met (MU/day), months with >=90% of days. Larger states rank higher; use share or index basis for comparison.",
                  "peak_met_mw_max": "Highest single-day peak power (MW) in the period - a maximum, not a sum; compare with state size in mind.",
                  "shortfall": "Mean of daily unmet / (met + unmet) at peak, in % - normalised, so comparable across states.",
                  "peak_unmet_mw_mean": "Absolute mean daily unmet peak (MW) - scales with state size; the shortfall % metric normalises it."}[metric]
    tcol, tkey = "period", "state"

# --- basis transform (ranking) -----------------------------------------------------------------------------------
rank = g[["state", value_col]].dropna().copy()
disp_unit, disp_label = unit, metric_label
if basis.startswith("Share") and not (value_col.endswith("share_pct") or value_col in ("co2_intensity", "gen_per_mw", "shortfall")):
    total = rank[value_col].sum()
    rank["disp"] = rank[value_col] / total * 100
    disp_unit, disp_label = "%", f"{metric_label.split('(')[0].strip()} - share of selected states (%)"
elif basis.startswith("Index"):
    base = ts_agg.sort_values(tcol).groupby("state")[value_col].apply(lambda s: s.dropna().iloc[0] if s.notna().any() else np.nan)
    last = ts_agg.sort_values(tcol).groupby("state")[value_col].apply(lambda s: s.dropna().iloc[-1] if s.notna().any() else np.nan)
    idx = (last / base * 100).rename("disp").reset_index()
    rank = rank.merge(idx, on="state", how="left")
    disp_unit, disp_label = "index", f"{metric_label.split('(')[0].strip()} - index (first month = 100) at period end"
else:
    rank["disp"] = rank[value_col]
rank["region"] = rank["state"].map(regions)
rank = rank.dropna(subset=["disp"])
if rank.empty:
    ui.no_data("No valid values for this metric in the common period.")
    st.stop()

ui.note(f"Basis: {basis_text}" + ("" if basis == "Absolute" else f" Display basis: {basis}."))
a, b = st.columns([5, 7])
with a:
    fig = charts.rank_bar(rank, "state", "disp", f"{disp_label}, {per}", disp_label, disp_unit, top=20, color=C.DEEP_BLUE, fmt=",.1f",
                          height=max(340, 26 * min(len(rank), 20) + 90), hover_extra={value_col: f"{metric_label}"} if basis != "Absolute" else None)
    ui.show(fig, key="cmp_rank")
with b:
    # heatmap of state x year (or month for short periods)
    ts_h = ts_agg.copy()
    ts_h["bucket"] = ts_h["period"].dt.year if (pd.Timestamp(end).year != pd.Timestamp(start).year) else ts_h["period"].dt.strftime("%b %Y")
    how = {"gen_gwh": lambda x: x.sum(min_count=1), "emissions_kt": lambda x: x.sum(min_count=1), "peak_met_mw_max": "max"}.get(value_col, "mean")
    hm = ts_h.groupby(["state", "bucket"])[value_col].agg(how).unstack()
    hm = hm.reindex([s for s in rank.sort_values("disp", ascending=False)["state"] if s in hm.index])
    ui.show(charts.heatmap(hm, f"{metric_label} by state and {'year' if isinstance(hm.columns[0], (int, np.integer)) else 'month'}", metric_label.split("(")[-1].rstrip(")"),
                           unit, fmt=",.1f" if value_col not in ("gen_gwh", "emissions_kt", "peak_met_mw_max") else ",.0f"), key="cmp_heat")
    st.caption("Annual cells in a partial year only cover the months inside the selected period.")

ui.section("Trends by state (small multiples)", "Each panel has its own y-axis scale, so compare shapes and direction, not heights.")
sm = ts_agg[ts_agg["state"].isin(rank["state"])].copy()
if sm["period"].nunique() < 3:
    ui.note("Small multiples need at least three months in the common period.", "warn")
else:
    sm["state"] = pd.Categorical(sm["state"], categories=rank.sort_values("disp", ascending=False)["state"].tolist(), ordered=True)
    ui.show(charts.small_multiples(sm.sort_values(["state", "period"]), "period", value_col, "state", f"{metric_label}, monthly", metric_label, unit.split()[0] if unit else "",
                                   cols=4, color=C.DEEP_BLUE), key="cmp_sm")

ui.section("Data table")
tbl = g.copy()
if dataset.startswith("Gen"):
    tbl = tbl[["state", "months", "gen_gwh", "renewable_share_pct", "wind_solar_share_pct", "coal_share_pct", "emissions_kt", "co2_intensity", "gen_per_mw"]]
else:
    tbl = tbl[["state", "months", "energy_mu_per_day", "peak_met_mw_max", "peak_unmet_mw_mean", "shortfall"]]
tbl.insert(1, "region", tbl["state"].map(regions))
tbl = tbl.sort_values(value_col, ascending=False)
st.dataframe(tbl, hide_index=True, width="stretch", column_config={c: st.column_config.NumberColumn(c.replace("_", " "), format="%.1f") for c in tbl.columns if c not in ("state", "region", "months")})
ui.download("Download comparison table (CSV)", tbl, "gridlens_state_comparison.csv", "dl_cmp")
