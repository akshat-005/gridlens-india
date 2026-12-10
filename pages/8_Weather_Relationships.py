import numpy as np
import pandas as pd
import streamlit as st

from src import analysis as A
from src import charts, store, ui
from src import config as C
from src import page_data as P

ui.require_data()
dw = store.table("demand_weather_daily")
nat_w = store.table("national_utci_daily")
d0, d1 = dw["date"].min().date(), dw["date"].max().date()
ents = sorted(dw["entity"].unique())

ui.page_header(
    "Weather and Relationships",
    "How daily temperature and related weather variables move together with daily energy met and peak power, state by state - associations only.",
    [("Weather", "state-level daily aggregates (min / mean / max), converted from kelvin"), ("Demand", "daily energy met (MU) and peak power met (MW)"),
     ("Overlap", f"{d0:%d %b %Y} - {d1:%d %b %Y}"), ("!Geography", "one weather value per state: an approximation of within-state conditions")])
ui.note("Association is not causation. Energy and weather both follow the seasons, and demand also trends upward over the years, so a raw correlation mixes several effects. "
        "'Detrended' energy divides each day by its centred 365-day average to remove the multi-year trend; seasonal comovement remains.", "warn")

WCOLS = {"Mean temperature (degC)": "t2m_mean_c", "Maximum temperature (degC)": "t2m_max_c", "Minimum temperature (degC)": "t2m_min_c",
         "Dew point (degC)": "dewpoint_mean_c", "Thermal comfort index UTCI (degC)": "utci_mean_c", "Cloud cover (fraction)": "cloud_cover_mean",
         "Solar radiation (as supplied)": "ssrd_mean", "Wind speed of mean vector (m/s)": "wind_speed_of_mean_ms"}
VCOLS = {"Energy met, detrended (ratio)": "energy_detrended", "Energy met (MU/day)": "energy_met_mu", "Peak power met, detrended (ratio)": "peak_detrended",
         "Peak power met (MW)": "peak_met_mw", "Reported unmet peak (MW)": "peak_unmet_mw"}

with st.container(key="filters"):
    r1 = st.columns([3.2, 3.0, 3.0, 1.3], vertical_alignment="bottom")
    with r1[0]:
        ent = ui.f_select("wx_entity", "State / UT", ents, default="Delhi")
    with r1[1]:
        wlabel = ui.f_select("wx_weather", "Weather variable", list(WCOLS), default="Mean temperature (degC)")
    with r1[2]:
        vlabel = ui.f_select("wx_value", "Electricity indicator", list(VCOLS), default="Energy met, detrended (ratio)")
    with r1[3]:
        ui.reset_button("wx")
    r2 = st.columns([4.0, 3.0, 3.0])
    with r2[0]:
        dr = ui.f_dates("wx_range", d0, d1, default=(d0, d1))
    with r2[1]:
        seasons = ui.f_multi("wx_seasons", "Seasons", C.SEASON_ORDER, default=C.SEASON_ORDER)
    with r2[2]:
        lag = ui.f_select("wx_lag", "Weather lead (days)", [0, 1, 2, 3], default=0, help="Weather of day t-lag against the indicator of day t")

wcol, vcol = WCOLS[wlabel], VCOLS[vlabel]
base = dw[(dw["date"] >= pd.Timestamp(dr[0])) & (dw["date"] <= pd.Timestamp(dr[1]))].copy()
base["season"] = base["date"].dt.month.map(C.SEASONS)
if not seasons:
    ui.no_data("Select at least one season.")
    st.stop()
d = base[(base["entity"] == ent) & base["season"].isin(seasons)].sort_values("date")
d = d.set_index("date").reindex(pd.date_range(d["date"].min(), d["date"].max())).rename_axis("date") if len(d) else d
if len(d):
    d["season"] = d.index.month.map(C.SEASONS)
    d[wcol + "_lag"] = d[wcol].shift(lag)
    d = d.reset_index()
    d = d[d["season"].isin(seasons)]
pair = d.dropna(subset=[wcol + "_lag", vcol]) if len(d) else d
if len(pair) < 30:
    ui.no_data(f"Only {len(pair)} days have both values for {ent} in this selection (need at least 30). Widen the period or seasons.")
    st.stop()

r_s = pair[wcol + "_lag"].corr(pair[vcol], method="spearman")
r_p = pair[wcol + "_lag"].corr(pair[vcol], method="pearson")
n_all = len(d)
miss_w, miss_v = d[wcol].isna().mean() * 100, d[vcol].isna().mean() * 100
ui.kpi_cards([
    dict(label="Spearman correlation", value=f"{r_s:+.2f}", unit="", sub=f"{ent}; {wlabel.split('(')[0].strip()} (lead {lag} d) vs {vlabel.split('(')[0].strip()}"),
    dict(label="Pearson correlation", value=f"{r_p:+.2f}", unit="", sub="Linear association; sensitive to outliers", tone="grey"),
    dict(label="Sample size", value=f"{len(pair):,}", unit="days", sub=f"{pair['date'].min():%b %Y} - {pair['date'].max():%b %Y}; {n_all:,} days in window"),
    dict(label="Missing share", value=f"{max(miss_w, miss_v):.1f}", unit="%", sub=f"weather {miss_w:.1f}% / indicator {miss_v:.1f}% of days in the window", tone="warn"),
])

tabs = st.tabs(["Time series", "Scatter", "Seasons and lags", "States", "Variable matrix", "India-wide UTCI"])
unit_v = vlabel.split("(")[-1].rstrip(")")
with tabs[0]:
    dd = d.copy()
    ui.show(charts.dual_axis(dd, "date", (vcol, vlabel, C.DEEP_BLUE), (wcol, wlabel, C.WARNING), f"{ent}: {vlabel.split('(')[0].strip()} and {wlabel.split('(')[0].strip()}, daily",
                             height=400, rolling=7), key="wx_ts")
    st.caption("Lines are 7-day rolling means for readability; gaps in the source stay gaps.")

with tabs[1]:
    a, b = st.columns([7, 5])
    with a:
        ui.show(charts.scatter(pair.assign(season=pair["season"]), wcol + "_lag", vcol, f"{ent}: {vlabel.split('(')[0].strip()} vs {wlabel.split('(')[0].strip()} (lead {lag} d)",
                               wlabel + (f", {lag} d earlier" if lag else ""), vlabel, color="season",
                               color_map=C.SEASON_COLORS, trend=False, height=440, opacity=.5, size_max=6),
                key="wx_sc")
    with b:
        ui.show(charts.histogram(pair, vcol, f"Distribution of {vlabel.split('(')[0].strip()}", vlabel, unit_v, color=C.DEEP_BLUE, height=440), key="wx_hist")

with tabs[2]:
    a, b = st.columns(2)
    with a:
        rows = []
        for sname in C.SEASON_ORDER:
            g = d[d["season"] == sname].dropna(subset=[wcol + "_lag", vcol])
            rows.append({"season": sname, "n": len(g), "rho": g[wcol + "_lag"].corr(g[vcol], method="spearman") if len(g) >= 60 else np.nan})
        sr = pd.DataFrame(rows)
        ui.show(charts.grouped_bar(sr, "season", {"Spearman rho": "rho"}, f"{ent}: correlation by season", "Spearman rho", "", signed=True, fmt="+.2f", height=360), key="wx_season")
        st.dataframe(sr.assign(rho=sr["rho"].round(3)), hide_index=True, width="stretch")
        st.caption("Seasons with fewer than 60 paired days show no value.")
    with b:
        lr = []
        for L_ in range(0, 8):
            x = d[wcol].shift(L_)
            ok = x.notna() & d[vcol].notna()
            lr.append({"lag": L_, "n": int(ok.sum()), "rho": x[ok].corr(d.loc[ok, vcol], method="spearman") if ok.sum() >= 60 else np.nan})
        lr = pd.DataFrame(lr)
        ui.show(charts.grouped_bar(lr, "lag", {"Spearman rho": "rho"}, f"{ent}: correlation with weather lagged 0-7 days", "Spearman rho", "", signed=True, fmt="+.2f", height=360), key="wx_lag")
        st.dataframe(lr.assign(rho=lr["rho"].round(3)), hide_index=True, width="stretch")
        st.caption("Lags beyond a few days are shown only to check that a lagged relationship is not stronger than the same-day one; no mechanism is implied.")

@st.cache_data(show_spinner="Computing correlations for every state ...")
def _all_state_corr(wcol_: str, vcol_: str, lag_: int, start_, end_, seasons_: tuple):
    x = dw[(dw["date"] >= pd.Timestamp(start_)) & (dw["date"] <= pd.Timestamp(end_))].copy()
    x["season"] = x["date"].dt.month.map(C.SEASONS)
    x = x[x["season"].isin(seasons_)]
    out = []
    for e, g in x.groupby("entity"):
        g = g.sort_values("date").set_index("date")
        g = g.reindex(pd.date_range(g.index.min(), g.index.max()))
        xx = g[wcol_].shift(lag_)
        ok = xx.notna() & g[vcol_].notna()
        out.append({"state": e, "n": int(ok.sum()), "missing_pct": float(100 * (1 - ok.mean())),
                    "rho": float(xx[ok].corr(g.loc[ok, vcol_], method="spearman")) if ok.sum() >= 100 else np.nan})
    return pd.DataFrame(out)

with tabs[3]:
    sc = _all_state_corr(wcol, vcol, int(lag), dr[0], dr[1], tuple(seasons))
    sc = sc.dropna(subset=["rho"]).sort_values("rho")
    if sc.empty:
        ui.no_data("No state has enough paired days (>=100) for this selection.")
    else:
        fig = charts.rank_bar(sc.assign(abs_rho=sc["rho"]), "state", "rho", f"Spearman correlation by state: {wlabel.split('(')[0].strip()} vs {vlabel.split('(')[0].strip()}",
                              "Spearman rho", "", top=40, fmt="+.2f", height=max(420, 22 * len(sc) + 90), hover_extra={"n": "Paired days", "missing_pct": "Days without a pair (%)"})
        fig.update_traces(marker_color=[C.TEAL if v >= 0 else C.DANGER for v in sc.sort_values("rho")["rho"]])
        ui.show(fig, key="wx_states")
        st.dataframe(sc.rename(columns={"rho": "Spearman rho", "n": "paired days", "missing_pct": "unpaired %"}).sort_values("Spearman rho", ascending=False),
                     hide_index=True, width="stretch", column_config={"Spearman rho": st.column_config.NumberColumn(format="%.3f"), "unpaired %": st.column_config.NumberColumn(format="%.1f")})
        ui.note("Sign differences between states (for example hill states where cold weather coincides with higher demand versus plains states where heat does) are "
                "what the data show; they are not explained by this analysis. Each state's weather is a single state-wide aggregate.")

with tabs[4]:
    cols = {**{k: v for k, v in WCOLS.items()}, **{"Energy met (MU/day)": "energy_met_mu", "Energy detrended": "energy_detrended", "Peak met (MW)": "peak_met_mw"}}
    mat = d[list(cols.values())].corr(method="spearman")
    mat.index = mat.columns = [k.split("(")[0].strip() for k in cols]
    ui.show(charts.heatmap(mat, f"Spearman correlation matrix, {ent}", "rho", "", colorscale=C.DIV_RED_TEAL, fmt="+.2f", zmin=-1, zmax=1, zmid=0, height=520), key="wx_mat")
    st.caption(f"Pairwise-complete observations; {len(d):,} days in the window. Weather variables are strongly inter-correlated by nature, so do not read them as independent drivers.")

with tabs[5]:
    n = nat_w.dropna(subset=["utci_c"])
    n = n[(n["date"] >= pd.Timestamp(dr[0])) & (n["date"] <= pd.Timestamp(dr[1]))]
    nn = n.dropna(subset=["energy_detrended"])
    if len(nn) < 100:
        ui.no_data("The India-wide UTCI file ends 31 Dec 2020, so it only overlaps demand until then; select a window inside 2013-2020.")
    else:
        rr = nn["utci_c"].corr(nn["energy_detrended"], method="spearman")
        a, b = st.columns([7, 5])
        with a:
            ui.show(charts.dual_axis(n, "date", ("energy_detrended", "All-India energy met, detrended (ratio)", C.DEEP_BLUE), ("utci_c", "India-wide mean UTCI (degC)", C.WARNING),
                                     "All-India energy (detrended) and India-wide UTCI, daily", height=380, rolling=7), key="wx_nat")
        with b:
            ui.show(charts.scatter(nn, "utci_c", "energy_detrended", f"Spearman rho = {rr:+.2f} (n = {len(nn):,})", "India-wide UTCI (degC)", "Energy / 365-day mean",
                                   height=380, opacity=.35, size_max=5), key="wx_nat_sc")
        st.caption("The India-wide weighted UTCI series ends on 31 Dec 2020; the state files continue to April 2024 (UTCI to 28 Jan 2024).")
