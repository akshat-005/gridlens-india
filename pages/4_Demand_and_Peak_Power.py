import numpy as np
import pandas as pd
import streamlit as st

from src import analysis as A
from src import charts, store, ui
from src import config as C
from src import page_data as P

ui.require_data()
daily, dm = store.table("demand_daily"), store.table("demand_monthly")
facts = store.meta_json("audit_facts")["demand"]
d0, d1 = daily["date"].min().date(), daily["date"].max().date()
state_opts = P.demand_state_options(dm)

ui.page_header(
    "Demand and Peak Power",
    "Daily electricity supplied (energy, MU), the highest power demand met (MW) and the reported unmet peak demand, nationally and by state.",
    [("Source", "Corrected daily demand files (+ peak_unmet)"), ("Coverage", f"{d0:%d %b %Y} - {d1:%d %b %Y}"),
     ("!Missing days", f"{facts['energy_met_mu']['missing_calendar_days']} calendar days absent; gaps are shown as breaks, not filled")])

with st.expander("What each metric means (energy in MU vs power in MW)", expanded=False):
    st.markdown(
        "- **Electricity supplied / energy met (MU)** - energy delivered over the day. 1 MU = 1 GWh. Energy can be summed over days and states.\n"
        "- **Peak power met (MW)** - the highest instantaneous power supplied during the day. It is a power level, **never summed over days**. For All India the file's "
        "reported Total is the **sum of the state/entity peaks** (state peaks occur at different times), so it is a non-coincident total that overstates true simultaneous demand. "
        "Monthly = maximum or mean of daily peaks.\n"
        f"- **Reported unmet peak (MW)** - demand that could not be served at the peak. By definition >= 0; {facts['peak_unmet_mw']['flags_negative']} negative cells in the file are flagged invalid and left out.\n"
        "- **Shortfall % = unmet / (met + unmet)** at peak - an approximation of the share of requirement not served.\n"
        "- Definitions are inferred from file names, units and magnitude checks; the files do not carry them (see Data Quality).")

with st.container(key="filters"):
    r1 = st.columns([4.0, 3.2, 1.0], vertical_alignment="bottom")
    with r1[0]:
        start, end = ui.f_dates("demand_range", d0, d1, default=(pd.Timestamp("2021-05-01").date(), d1))
    with r1[1]:
        scope = ui.f_radio("demand_scope", "Geography", ["All India (reported total)", "Selected states"])
    with r1[2]:
        ui.reset_button("demand")
    if scope == "Selected states":
        states = ui.f_multi("demand_states", "States / UTs", state_opts,
                            default=[s for s in ["Maharashtra", "Uttar Pradesh", "Gujarat", "Tamil Nadu"] if s in state_opts])
    else:
        states = []

all_india = scope.startswith("All India")
if not all_india and not states:
    ui.no_data("Select at least one state, or switch to All India.")
    st.stop()
entities = ["Total"] if all_india else P.demand_entities(daily, states, False)
sel = P.daily_for(daily, entities, start, end)
if sel.empty or sel[["energy_met_mu", "peak_met_mw", "peak_unmet_mw"]].dropna(how="all").empty:
    ui.no_data("No demand observations for this selection (check the dates and states).")
    st.stop()

label = "All India" if all_india else (", ".join(states) if len(states) <= 3 else f"{len(states)} states")
per = f"{pd.Timestamp(start):%d %b %Y} - {pd.Timestamp(end):%d %b %Y}"
en = sel.dropna(subset=["energy_met_mu"])
pk = sel.dropna(subset=["peak_met_mw"])
um = sel.dropna(subset=["peak_unmet_mw"])
top_pk = pk.loc[pk["peak_met_mw"].idxmax()] if len(pk) else None
top_um = um.loc[um["peak_unmet_mw"].idxmax()] if len(um) else None
pos_days = float((um["peak_unmet_mw"] > 0).mean() * 100) if len(um) else float("nan")
miss_days = int(len(pd.date_range(start, end)) - sel["date"].nunique())
mean_energy = en.groupby("date")["energy_met_mu"].sum().mean() if len(en) else float("nan")
ui.kpi_cards([
    dict(label="Electricity supplied", value=ui.fnum(mean_energy, 0), unit="MU/day", sub=f"Mean daily energy met, {per}; {label}"),
    dict(label="Highest peak power met" if not all_india else "Highest reported peak (national total)", value=ui.fnum(top_pk["peak_met_mw"], 0) if top_pk is not None else "n/a", unit="MW",
         sub=(f"{top_pk['date']:%d %b %Y}" + (" - sum of state peaks (non-coincident)" if all_india else f" - {top_pk['entity']}")) if top_pk is not None else per),
    dict(label="Days with reported unmet peak", value=ui.fnum(pos_days, 0), unit="% of days", sub=f"Unmet peak > 0 MW; {len(um):,} valid observations", tone="warn"),
    dict(label="Largest reported unmet peak", value=ui.fnum(top_um["peak_unmet_mw"], 0) if top_um is not None else "n/a", unit="MW",
         sub=(f"{top_um['date']:%d %b %Y}" + ("" if all_india else f" - {top_um['entity']}")) if top_um is not None else per, tone="warn"),
])
if miss_days:
    st.caption(f"{miss_days} calendar days in this range have no row in the source files.")

tabs = st.tabs(["Time series", "Distributions", "Peak days", "Shortfall", "Seasonal and weekday", "Flagged values"])

with tabs[0]:
    if all_india:
        series_df = sel.sort_values("date")
        full = series_df.set_index("date").reindex(pd.date_range(start, end)).rename_axis("date").reset_index()
        full["peak_gw"] = full["peak_met_mw"] / 1000
        win = 30 if len(full) > 90 else None
        ui.show(charts.line_chart(full, "date", {"Energy met": "energy_met_mu"}, f"Daily electricity supplied, {label}", "MU per day", "MU",
                                  colors={"Energy met": C.DEEP_BLUE}, rolling=win, height=340, rolling_label="day mean"), key="dm_energy")
        a, b = st.columns(2)
        with a:
            ui.show(charts.line_chart(full, "date", {"Peak power met": "peak_gw"}, f"Daily peak, {label}" + (" (sum of state peaks)" if all_india else ""), "GW", "GW",
                                      colors={"Peak power met": C.DEMAND}, rolling=win, height=320, rolling_label="day mean"), key="dm_peak")
        with b:
            ui.show(charts.line_chart(full, "date", {"Reported unmet peak": "peak_unmet_mw"}, f"Daily reported unmet peak, {label}", "MW", "MW",
                                      colors={"Reported unmet peak": C.WARNING}, rolling=win, height=320, rolling_label="day mean", fmt=",.0f"), key="dm_unmet")
        st.caption("Energy is in MU (million units = GWh); peak and unmet are power in MW (shown as GW for the peak). The two units are never combined.")
    else:
        metric = st.radio("Metric", ["Energy met (MU/day)", "Peak power met (MW)", "Reported unmet peak (MW)"], horizontal=True, key=ui.wk("dm_metric"))
        col, unit, yt = {"Energy met (MU/day)": ("energy_met_mu", "MU", "MU per day"), "Peak power met (MW)": ("peak_met_mw", "MW", "MW"),
                         "Reported unmet peak (MW)": ("peak_unmet_mw", "MW", "MW")}[metric]
        wk = sel.copy()
        top8 = wk.groupby("entity")[col].mean().nlargest(8).index
        ui.show(charts.multi_line(wk[wk["entity"].isin(top8)], "date", col, "entity", f"{metric} by state (top 8 of the selection by mean)", yt, unit,
                                  fmt=",.0f" if "MW" in metric else ",.1f", height=400), key="dm_multi")
        if wk["entity"].nunique() > 8:
            st.caption(f"Showing 8 of {wk['entity'].nunique()} selected states to keep the chart readable; all states are in the table and download below.")

with tabs[1]:
    a, b = st.columns(2)
    with a:
        ui.show(charts.histogram(en, "energy_met_mu", f"Distribution of daily energy met, {label}", "MU per day", "MU", color=C.DEEP_BLUE, logx=not all_india), key="dm_h1")
    with b:
        ui.show(charts.histogram(pk, "peak_met_mw", f"Distribution of daily peak power met, {label}", "MW", "MW", color=C.DEMAND, logx=not all_india), key="dm_h2")
    en2 = en.assign(year=en["date"].dt.year)
    a, b = st.columns(2)
    with a:
        ui.show(charts.box(en2, "year", "energy_met_mu", "Daily energy met by year", "", "MU per day", "MU", height=320), key="dm_b1")
    with b:
        ui.show(charts.box(pk.assign(year=pk["date"].dt.year), "year", "peak_met_mw", "Daily peak power met by year", "", "MW", "MW", color=C.DEMAND, height=320), key="dm_b2")

with tabs[2]:
    n = st.slider("Number of days", 5, 30, 10, key=ui.wk("dm_topn"))
    which = st.radio("Rank days by", ["Peak power met (MW)", "Energy met (MU)", "Reported unmet peak (MW)"], horizontal=True, key=ui.wk("dm_rankby"))
    col = {"Peak power met (MW)": "peak_met_mw", "Energy met (MU)": "energy_met_mu", "Reported unmet peak (MW)": "peak_unmet_mw"}[which]
    td = A.top_days(sel, col, n, entity=not all_india)
    td["day"] = td["date"].dt.strftime("%d %b %Y") + ("" if all_india else " - " + td["entity"])
    unit = "MU" if col == "energy_met_mu" else "MW"
    ui.show(charts.rank_bar(td, "day", col, f"Top {len(td)} days by {which[0].lower() + which[1:]}", which, unit, top=n, fmt=",.0f",
                            color={"peak_met_mw": C.DEMAND, "energy_met_mu": C.DEEP_BLUE, "peak_unmet_mw": C.WARNING}[col]), key="dm_top")
    shown = td[["date", *(["entity"] if not all_india else []), col]].assign(date=lambda x: x["date"].dt.strftime("%d %b %Y"))
    shown = shown.rename(columns={"date": "Date", "entity": "State / entity", col: which})
    st.dataframe(shown, hide_index=True, width="stretch",
                 column_config={which: st.column_config.NumberColumn(format="%,.0f")})

with tabs[3]:
    sh = A.shortfall_by_state(daily[daily["date"].between(pd.Timestamp(start), pd.Timestamp(end))])
    if not all_india:
        sh = sh[sh["entity"].isin(entities)]
    sh = sh[sh["days"] >= 30]
    a, b = st.columns(2)
    with a:
        ui.show(charts.rank_bar(sh, "entity", "mean_shortfall_pct", f"Mean shortfall at peak by state, {per}", "% of (met + unmet) at peak", "%", top=15,
                                color=C.WARNING, fmt=",.2f", hover_extra={"pct_days_positive": "Days with unmet > 0 (%)", "mean_unmet_mw": "Mean unmet (MW)"}), key="dm_sh_state")
    with b:
        if all_india:
            nd = sel.assign(year=sel["date"].dt.year).dropna(subset=["shortfall_pct"])
            ui.show(charts.box(nd, "year", "shortfall_pct", "National shortfall % by year", "", "% at peak", "%", color=C.WARNING, height=420), key="dm_sh_year")
        else:
            nd = sel.assign(year=sel["date"].dt.year).groupby(["year", "entity"])["shortfall_pct"].mean().reset_index()
            ui.show(charts.multi_line(nd, "year", "shortfall_pct", "entity", "Mean shortfall % by year", "% at peak", "%", fmt=",.2f", height=420), key="dm_sh_year2")
    ui.note("Shortfall % = unmet / (met + unmet) at peak. For All India both figures are the file's reported totals (sums of state peaks), so the ratio is internally "
            "consistent but, like the totals, not a simultaneous system measure; state percentages are the cleaner comparison.", "warn")

with tabs[4]:
    wk = sel.dropna(subset=["energy_met_mu"]).copy()
    a, b = st.columns(2)
    with a:
        wk["month_name"] = wk["date"].dt.strftime("%b")
        wk["rel"] = wk["energy_met_mu"] / wk.groupby(["entity", "year"])["energy_met_mu"].transform("mean")
        order = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
        ui.show(charts.box(wk, "month_name", "rel", "Daily energy relative to that year's mean, by month", "", "ratio to annual mean", "x", height=340, order=order), key="dm_seas")
    with b:
        if len(wk) > 60:
            r = wk.set_index("date")
            r["rel7"] = r.groupby("entity")["energy_met_mu"].transform(lambda s: s / s.rolling("28D", center=True, min_periods=20).mean())
            wd = r.reset_index()
            wd = wd.assign(day=wd["date"].dt.day_name().str[:3]).groupby("day")["rel7"].mean().reindex(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]).reset_index()
            ui.show(charts.grouped_bar(wd, "day", {"Energy vs 28-day mean": "rel7"}, "Weekday pattern (ratio to centred 28-day mean)", "ratio", "x", fmt=",.3f", height=340,
                                       colors={"Energy vs 28-day mean": C.DEEP_BLUE}).update_yaxes(range=[.94, 1.03]), key="dm_wd")
        else:
            ui.no_data("Weekday pattern needs more than ~2 months of data.")
    ui.note("Weekday values are relative to the local 28-day average, which removes the trend and the season. A weekend dip is a pattern in the data, "
            "not a statement about its cause.")

with tabs[5]:
    flags = []
    for col, fl, nm in [("energy_met_mu", "energy_spike", "Energy spike"), ("peak_met_mw", "peak_met_spike", "Peak met spike"),
                        ("peak_unmet_mw", "peak_unmet_spike", "Unmet spike"), ("energy_met_mu_reported", "energy_invalid_negative", "Negative energy"),
                        ("peak_unmet_mw_reported", "peak_unmet_invalid_negative", "Negative unmet"),
                        ("energy_met_mu", "energy_corrected_vs_original", "Corrected vs original file")]:
        d = sel.loc[sel[fl].fillna(False).astype(bool), ["date", "entity", col]].rename(columns={col: "value"})
        flags.append(d.assign(flag=nm))
    fl = pd.concat(flags, ignore_index=True)
    st.markdown(f"**{len(fl):,} flagged observations** in this selection. Flags mark values for review - nothing is deleted. Spike rule: more than "
                f"{C.SPIKE_ROBUST_Z:g} robust standard deviations from the local 31-day median.")
    if fl.empty:
        ui.no_data("No flagged values in this selection.")
    else:
        counts = fl.groupby("flag").size().rename("count").reset_index().sort_values("count", ascending=False)
        a, b = st.columns([4, 8])
        with a:
            st.dataframe(counts, hide_index=True, width="stretch")
        with b:
            st.dataframe(fl.sort_values("value", ascending=False, key=lambda s: s.abs()).assign(date=lambda x: x["date"].dt.strftime("%Y-%m-%d")).head(300),
                         hide_index=True, width="stretch", height=300)

dl = P.filtered_for_download(sel.sort_values(["entity", "date"]), ["date", "entity", "state", "energy_met_mu", "peak_met_mw", "peak_unmet_mw",
                                                                     "shortfall_pct", "load_factor_pct"])
ui.download("Download filtered daily data (CSV)", dl, "gridlens_demand_filtered.csv", "dl_demand")
