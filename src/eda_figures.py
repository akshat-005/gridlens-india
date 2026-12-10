"""Static EDA figures (matplotlib / seaborn) saved to reports/figures.  Every figure is drawn
from the processed tables; nothing is hard-coded."""
from __future__ import annotations

import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mt
import numpy as np
import pandas as pd
import seaborn as sns

from . import analysis as A
from . import config as C

warnings.filterwarnings("ignore", category=FutureWarning)
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def _style() -> None:
    sns.set_theme(style="whitegrid", rc={
        "axes.edgecolor": C.BORDER, "grid.color": "#E9EEF4", "axes.labelcolor": C.TEXT, "text.color": C.TEXT,
        "xtick.color": C.TEXT_2, "ytick.color": C.TEXT_2, "axes.titleweight": "bold", "axes.titlesize": 12,
        "axes.titlelocation": "left", "font.family": "DejaVu Sans", "figure.dpi": 110, "savefig.dpi": 150,
        "axes.spines.top": False, "axes.spines.right": False})


def _save(fig, name: str) -> str:
    C.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(C.FIGURES_DIR / f"{name}.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return name


def fig_generation_trend(nat):
    fig, ax = plt.subplots(figsize=(9, 4))
    y = nat.set_index("period")["gen_total_gwh"] / 1000
    ax.plot(y.index, y, color=C.NEUTRAL, lw=1.2, label="Monthly")
    ax.plot(y.index, y.rolling(12, min_periods=12).mean(), color=C.DEEP_BLUE, lw=2.4, label="12-month mean")
    ax.annotate("Apr 2020 (COVID-19 lockdown)", xy=(pd.Timestamp("2020-04-01"), y.loc["2020-04-01"]),
                xytext=(pd.Timestamp("2020-07-01"), y.min()), arrowprops=dict(arrowstyle="->", color=C.DANGER), color=C.DANGER, fontsize=8)
    ax.set(title="India electricity generation (monthly)", ylabel="Generation (TWh per month)", xlabel="")
    ax.legend(frameon=False)
    return _save(fig, "01_generation_trend")


def fig_mix_area(nat):
    fig, ax = plt.subplots(figsize=(9, 4.4))
    order = ["coal", "gas", "other_fossil", "nuclear", "hydro", "bioenergy", "other_renewables", "wind", "solar"]
    d = nat.set_index("period")[[f"gen_{f}_gwh" for f in order]] / 1000
    ax.stackplot(d.index, d.T.values, labels=[C.FUEL_LABELS[f] for f in order], colors=[C.FUEL_COLORS[f] for f in order], alpha=.95)
    ax.set(title="Generation mix by fuel (monthly, stacked)", ylabel="TWh per month")
    ax.legend(ncol=3, frameon=False, fontsize=8, loc="upper left")
    return _save(fig, "02_generation_mix_area")


def fig_mix_shares(nat):
    yrs = [2019, 2024]
    d = pd.DataFrame({y: A.mix_totals(nat[nat.year == y]) / nat[nat.year == y]["gen_total_gwh"].sum() * 100 for y in yrs}).T
    fig, ax = plt.subplots(figsize=(8, 2.8))
    left = np.zeros(len(d))
    for f in C.FUELS:
        ax.barh([str(i) for i in d.index], d[f], left=left, color=C.FUEL_COLORS[f], label=C.FUEL_LABELS[f])
        for i, v in enumerate(d[f]):
            if v > 3.5:
                ax.text(left[i] + v / 2, i, f"{v:.1f}", ha="center", va="center", color="white", fontsize=8)
        left += d[f].to_numpy()
    ax.set(title="Share of generation by fuel: 2019 vs 2024", xlabel="Share of annual generation (%)", xlim=(0, 100))
    ax.legend(ncol=5, frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(.5, -.28))
    return _save(fig, "03_mix_share_2019_2024")


def fig_renewable_share(nat):
    d = nat.set_index("period")
    fig, ax = plt.subplots(figsize=(9, 4))
    for col, lab, colr in [("renewable_share_pct", "Renewables (incl. hydro)", C.TEAL), ("wind_solar_share_pct", "Wind + solar", C.WARNING),
                           ("clean_share_pct", "Clean (renewables + nuclear)", C.EMERALD)]:
        ax.plot(d.index, d[col], color=colr, lw=1, alpha=.5)
        ax.plot(d.index, d[col].rolling(12, min_periods=12).mean(), color=colr, lw=2.4, label=lab + " - 12-mo mean")
    ax.yaxis.set_major_formatter(mt.PercentFormatter(decimals=0))
    ax.set(title="Share of national generation by source group (monthly, thin = raw)", ylabel="% of generation")
    ax.legend(frameon=False, fontsize=8)
    return _save(fig, "04_renewable_share_trend")


def fig_seasonal_box(nat):
    d = nat[nat.year.between(2019, 2024)]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
    for ax, (col, lab, colr) in zip(axes, [("renewable_share_pct", "Renewables share (%)", C.TEAL),
                                           ("gen_total_gwh", "Generation (GWh)", C.DEEP_BLUE), ("coal_share_pct", "Coal share (%)", C.FUEL_COLORS["coal"])]):
        sns.boxplot(data=d, x="month", y=col, color=colr, fliersize=2, ax=ax, linewidth=.8)
        ax.set(xlabel="", ylabel="", title=lab, xticks=range(12), xticklabels=[m[0] for m in MONTHS])
    fig.suptitle("Seasonal pattern by calendar month (2019-2024, national)", x=.01, ha="left", fontweight="bold", fontsize=12)
    return _save(fig, "05_seasonal_boxplots")


def fig_state_bars(em, year):
    s = A.state_summary(em, year).nlargest(15, "gen_gwh").sort_values("gen_gwh")
    fig, ax = plt.subplots(figsize=(8, 5))
    cmap = plt.cm.RdYlGn
    ax.barh(s["state"], s["gen_gwh"] / 1000, color=[cmap(v / 100) for v in s["renewable_share_pct"].fillna(0)])
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 100))
    fig.colorbar(sm, ax=ax, label="Renewables share (%)", shrink=.7)
    ax.set(title=f"Top 15 states by generation, {year}", xlabel="Generation (TWh)")
    return _save(fig, "06_state_generation_top15")


def fig_state_heatmap(em):
    s = A.states_only(em)
    s = s[s.year.between(2019, 2024)]
    g = s.groupby(["state", "year"]).agg(r=("gen_renewables_gwh", "sum"), t=("gen_total_gwh", "sum")).reset_index()
    g["share"] = np.where(g["t"] >= 500, g["r"] / g["t"] * 100, np.nan)
    pv = g.pivot(index="state", columns="year", values="share").dropna(how="all")
    pv = pv.loc[pv.mean(axis=1).sort_values(ascending=False).index]
    fig, ax = plt.subplots(figsize=(7, 10))
    sns.heatmap(pv, cmap="YlGn", annot=True, fmt=".0f", annot_kws={"size": 7}, cbar_kws={"label": "Renewables share (%)"}, ax=ax, linewidths=.3)
    ax.set(title="Renewables share of generation by state and year (states with >=500 GWh)", xlabel="", ylabel="")
    return _save(fig, "07_state_renewable_heatmap")


def fig_capacity_trend(nat):
    order = ["coal", "gas", "nuclear", "hydro", "bioenergy", "wind", "solar"]
    d = nat.set_index("period")[[f"cap_{f}_mw" for f in order]].dropna(how="all") / 1000
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.stackplot(d.index, d.fillna(0).T.values, labels=[C.FUEL_LABELS[f] for f in order], colors=[C.FUEL_COLORS[f] for f in order])
    ax.set(title="Installed capacity by fuel (stock, GW)", ylabel="GW")
    ax.legend(ncol=4, frameon=False, fontsize=8, loc="upper left")
    return _save(fig, "08_capacity_trend")


def fig_capacity_scatter(em, year):
    cf = A.capacity_factor_table(em, year)
    cf = cf[(cf.cap > 0) & (cf.gen > 0)]
    fig, ax = plt.subplots(figsize=(7, 5.4))
    for f in cf.fuel.unique():
        d = cf[cf.fuel == f]
        ax.scatter(d.cap, d.gen / 1000, s=28, color=C.FUEL_COLORS[f], label=C.FUEL_LABELS[f], alpha=.85, edgecolor="white", lw=.4)
    x = np.array([cf.cap.min(), cf.cap.max()])
    hours = 8784 if year % 4 == 0 else 8760
    for cfv, ls in [(20, ":"), (50, "--"), (90, "-.")]:
        ax.plot(x, x * hours * cfv / 100 / 1e6, color=C.NEUTRAL, ls=ls, lw=1)
        ax.text(x[1], x[1] * hours * cfv / 100 / 1e6, f"{cfv}% CF", fontsize=7, color=C.TEXT_2, va="bottom", ha="right")
    ax.set(xscale="log", yscale="log", xlabel="Installed capacity (MW, annual mean)", ylabel="Generation (TWh)",
           title=f"Capacity vs generation by state and fuel, {year}")
    ax.legend(frameon=False, fontsize=8)
    return _save(fig, "09_capacity_vs_generation")


def fig_cf_box(em, year):
    cf = A.capacity_factor_table(em, year)
    cf = cf[cf.cap >= 100]
    fig, ax = plt.subplots(figsize=(7.5, 4))
    order = ["nuclear", "coal", "hydro", "wind", "solar", "gas"]
    sns.boxplot(data=cf, x="fuel", y="cf_pct", order=order, palette=[C.FUEL_COLORS[f] for f in order], ax=ax, fliersize=0, linewidth=.8)
    sns.stripplot(data=cf, x="fuel", y="cf_pct", order=order, color=C.TEXT, size=3, alpha=.6, ax=ax)
    ax.set(title=f"Implied capacity factor by fuel across states, {year} (states with >=100 MW)", ylabel="Implied capacity factor (%)", xlabel="")
    return _save(fig, "10_capacity_factor_by_fuel")


def fig_emissions(nat):
    d = nat.set_index("period")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    axes[0].plot(d.index, d["emis_total_ktco2"] / 1000, color=C.FUEL_COLORS["coal"], lw=1.2)
    axes[0].plot(d.index, (d["emis_total_ktco2"] / 1000).rolling(12).mean(), color=C.DANGER, lw=2.4)
    axes[0].set(title="Power-sector emissions", ylabel="MtCO2 per month")
    ci = d["emis_total_ktco2"] / d["gen_total_gwh"] * 1000
    axes[1].plot(d.index, ci, color=C.NEUTRAL, lw=1.2)
    axes[1].plot(d.index, ci.rolling(12).mean(), color=C.DEEP_BLUE, lw=2.4)
    axes[1].set(title="Carbon intensity = emissions / generation", ylabel="gCO2 per kWh")
    return _save(fig, "11_emissions_and_intensity")


def fig_emissions_scatter(em, year):
    s = A.states_only(em)
    s = s[s.year == year].groupby("state").agg(e=("emis_total_ktco2", "sum"), g=("gen_total_gwh", "sum"), c=("gen_coal_gwh", "sum")).reset_index()
    s = s[s.g >= 5000]
    s["cs"], s["ci"] = s.c / s.g * 100, s.e / s.g * 1000
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    axes[0].scatter(s.cs, s.ci, s=s.g / 1500, color=C.DEEP_BLUE, alpha=.7, edgecolor="white")
    for r in s.itertuples():
        axes[0].annotate(r.state, (r.cs, r.ci), fontsize=6.5, xytext=(3, 3), textcoords="offset points")
    axes[0].set(xlabel="Coal share of generation (%)", ylabel="Carbon intensity (gCO2/kWh)", title=f"Coal share vs carbon intensity, {year}")
    axes[1].scatter(s.g / 1000, s.e / 1000, color=C.DANGER, alpha=.7, edgecolor="white")
    axes[1].set(xscale="log", yscale="log", xlabel="Generation (TWh)", ylabel="Emissions (MtCO2)", title="Generation vs emissions (log-log)")
    return _save(fig, "12_emissions_vs_coal_share")


def fig_demand_series(nd):
    full = nd.set_index("date").reindex(pd.date_range(nd["date"].min(), nd["date"].max()))
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    axes[0].plot(full.index, full["energy_met_mu"], color=C.NEUTRAL, lw=.6)
    axes[0].plot(full.index, full["energy_met_mu"].rolling(30, min_periods=20).mean(), color=C.DEEP_BLUE, lw=1.8)
    axes[0].set(title="All-India daily energy met (gaps shown as breaks)", ylabel="MU per day")
    axes[1].plot(full.index, full["peak_met_mw"] / 1000, color=C.NEUTRAL, lw=.6)
    axes[1].plot(full.index, (full["peak_met_mw"] / 1000).rolling(30, min_periods=20).mean(), color=C.TEAL, lw=1.8)
    axes[1].set(title="All-India daily peak power met", ylabel="GW")
    return _save(fig, "13_demand_daily_series")


def fig_demand_seasonal(nd):
    d = nd.copy()
    d["rel"] = d["energy_met_mu"] / d.groupby("year")["energy_met_mu"].transform("mean")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    sns.boxplot(data=d, x="month", y="rel", color=C.DEEP_BLUE, fliersize=1.5, ax=axes[0], linewidth=.8)
    axes[0].set(title="Daily energy relative to that year's mean", xlabel="", ylabel="ratio", xticks=range(12), xticklabels=[m[0] for m in MONTHS])
    sns.boxplot(data=d, x="month", y="peak_met_mw", color=C.TEAL, fliersize=1.5, ax=axes[1], linewidth=.8)
    axes[1].set(title="Daily peak power met (MW)", xlabel="", ylabel="MW", xticks=range(12), xticklabels=[m[0] for m in MONTHS])
    return _save(fig, "14_demand_seasonal")


def fig_peak_hist(nd, daily):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    yr = nd.groupby("year")["peak_met_mw"].max() / 1000
    axes[0].bar(yr.index, yr.values, color=C.DEEP_BLUE)
    axes[0].set(title="Highest daily peak met in each year (2024: Jan-Apr only)", ylabel="GW")
    st = A.state_daily(daily).dropna(subset=["energy_met_mu"])
    sns.histplot(st[st.energy_met_mu > 0]["energy_met_mu"], bins=60, log_scale=True, color=C.TEAL, ax=axes[1])
    axes[1].set(title="Distribution of state-level daily energy met (log scale)", xlabel="MU per day")
    return _save(fig, "15_peak_and_energy_distributions")


def fig_shortfall(nd, daily):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    full = nd.set_index("date").reindex(pd.date_range(nd["date"].min(), nd["date"].max()))
    axes[0].plot(full.index, full["peak_unmet_mw"], color=C.NEUTRAL, lw=.5)
    axes[0].plot(full.index, full["peak_unmet_mw"].rolling(30, min_periods=20).mean(), color=C.DANGER, lw=1.8)
    axes[0].set(title="Reported unmet peak, sum of states (MW)", ylabel="MW")
    sh = A.shortfall_by_state(daily, pd.Timestamp("2021-05-01"), pd.Timestamp("2024-04-28")).nlargest(12, "mean_shortfall_pct").sort_values("mean_shortfall_pct")
    axes[1].barh(sh["entity"], sh["mean_shortfall_pct"], color=C.WARNING)
    axes[1].set(title="Mean shortfall, May 2021 - Apr 2024 (% of met+unmet at peak)", xlabel="%")
    return _save(fig, "16_shortfall")


def fig_weekday(nd):
    r = A.weekday_weekend(nd)["by_weekday"]
    fig, ax = plt.subplots(figsize=(6, 3.4))
    names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    v = [r[i] for i in range(7)]
    ax.bar(names, v, color=[C.DEEP_BLUE] * 5 + [C.WARNING] * 2)
    ax.set(ylim=(.95, 1.02), title="National energy met by weekday (ratio to centred 28-day mean)", ylabel="ratio")
    return _save(fig, "17_weekday_effect")


def fig_weather(dw):
    ents = ["Delhi", "Punjab", "Uttar Pradesh", "Tamil Nadu", "Maharashtra", "Jammu and Kashmir"]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6), sharey=False)
    for ax, e in zip(axes.ravel(), ents):
        d = dw[dw.entity == e].dropna(subset=["t2m_mean_c", "energy_detrended"])
        ax.scatter(d.t2m_mean_c, d.energy_detrended, s=3, alpha=.25, color=C.DEEP_BLUE)
        r = d["t2m_mean_c"].corr(d["energy_detrended"], method="spearman")
        ax.set(title=f"{e}  (rho={r:.2f}, n={len(d):,})", xlabel="Mean 2 m temperature (degC)", ylabel="Energy / 365-day mean")
    return _save(fig, "18_weather_scatter")


def fig_weather_corr(dw):
    d = A.add_season(dw)
    sw = A.seasonal_weather_corr(d).pivot(index="entity", columns="season", values="corr")[C.SEASON_ORDER]
    sw["all"] = A.weather_correlations(d, lags=(0,)).set_index("entity")["corr"]
    sw = sw.sort_values("all")
    fig, ax = plt.subplots(figsize=(6.5, 9))
    sns.heatmap(sw, cmap="RdBu_r", center=0, vmin=-.9, vmax=.9, annot=True, fmt=".2f", annot_kws={"size": 7}, ax=ax, cbar_kws={"label": "Spearman rho"})
    ax.set(title="Temperature vs detrended daily energy met, by state and season", xlabel="", ylabel="")
    return _save(fig, "19_weather_corr_heatmap")


def fig_corr_matrix(em, daily):
    s = A.states_only(em)
    s = s[s.year == 2024].groupby("state").agg(gen=("gen_total_gwh", "sum"), ren=("gen_renewables_gwh", "sum"), coal=("gen_coal_gwh", "sum"),
                                              em=("emis_total_ktco2", "sum"), cap=("cap_clean_mw", "mean"), fos=("cap_fossil_mw", "mean")).reset_index()
    s = s[s.gen >= 1000]
    s["Renewables share"], s["Coal share"] = s.ren / s.gen, s.coal / s.gen
    s["CO2 intensity"] = s.em / s.gen
    s["Clean capacity"], s["Fossil capacity"] = s.cap, s.fos
    s = s.rename(columns={"gen": "Generation", "em": "Emissions"})
    cm = s[["Generation", "Emissions", "CO2 intensity", "Renewables share", "Coal share", "Clean capacity", "Fossil capacity"]].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(6.5, 5))
    sns.heatmap(cm, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1, ax=ax, annot_kws={"size": 8})
    ax.set(title=f"Spearman correlation across states, 2024 (n={len(s)})")
    return _save(fig, "20_state_correlation_matrix")


def fig_missingness(daily, em):
    d = A.state_daily(daily)
    d = d[~d.entity.isin(["Andaman and Nicobar Islands", "Lakshadweep"])]
    pv = d.assign(m=d.energy_met_mu_reported.isna()).groupby(["entity", "year"])["m"].mean().unstack() * 100
    fig, axes = plt.subplots(1, 2, figsize=(12, 7), gridspec_kw={"width_ratios": [1.1, 1]})
    sns.heatmap(pv, cmap="Reds", vmin=0, vmax=100, ax=axes[0], cbar_kws={"label": "% of rows with no value"}, linewidths=.2)
    axes[0].set(title="Demand: missing energy-met values by entity and year", xlabel="", ylabel="")
    t = A.states_only(em)
    cols = {"Generation": "gen_total_gwh", "Coal capacity": "cap_coal_mw", "Solar capacity": "cap_solar_mw", "Other renewables cap.": "cap_other_renewables_mw",
            "Emissions": "emis_total_ktco2", "CO2 intensity (provided)": "emis_co2_intensity_provided_g_per_kwh"}
    pv2 = pd.DataFrame({k: t.groupby("year")[c].apply(lambda s: s.isna().mean() * 100) for k, c in cols.items()}).T
    sns.heatmap(pv2, cmap="Reds", vmin=0, vmax=100, annot=True, fmt=".0f", ax=axes[1], cbar_kws={"label": "% missing"})
    axes[1].set(title="Ember (state rows): missing share by year", xlabel="", ylabel="")
    return _save(fig, "21_missingness")


def fig_state_energy_heatmap(daily):
    d = A.state_daily(daily)
    d = d[d.date < "2024-01-01"]
    pv = d.groupby(["entity", "year"])["energy_met_mu"].mean().unstack()
    pv = pv.dropna(how="all").dropna(axis=0, how="all")
    pv = pv.loc[pv.max(axis=1).sort_values(ascending=False).index]
    fig, ax = plt.subplots(figsize=(8, 10))
    sns.heatmap(np.log10(pv.clip(lower=.1)), cmap="YlGnBu", annot=pv, fmt=".0f", mask=pv.isna(), annot_kws={"size": 6}, ax=ax,
                cbar_kws={"label": "log10 of mean MU/day"}, linewidths=.2)
    ax.set(title="Mean daily energy met by state and year (MU/day; colour is log scale)", xlabel="", ylabel="")
    return _save(fig, "22_state_energy_heatmap")


def fig_cross_source(xn):
    d = xn[xn.month_adequate]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.plot(d.period, d.gen_gwh_per_day, color=C.DEEP_BLUE, lw=2, label="Ember generation (GWh/day)")
    ax.plot(d.period, d.energy_met_mu_per_day, color=C.TEAL, lw=2, label="Demand-file energy met (MU/day)")
    ax.set(title="Cross-source check: India generation vs energy met (1 MU = 1 GWh)", ylabel="per day")
    ax.legend(frameon=False)
    return _save(fig, "23_cross_source_national")


def fig_corrections(daily):
    from . import load_data as L
    raw = L.load_demand_wide("peak_met_mw", True)
    cor = L.load_demand_wide("peak_met_mw")
    ix = cor.index[cor.Date == "2013-04-09"][0]
    sl = slice(max(0, ix - 10), ix + 10)
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.plot(raw["Date"][sl], raw["Gujarat"][sl], "o-", color=C.DANGER, label="Original file")
    ax.plot(cor["Date"][sl], cor["Gujarat"][sl], "o-", color=C.TEAL, label="Corrected file")
    ax.set(yscale="log", title="Example of a correction: Gujarat peak met around 2013-04-09 (log scale)", ylabel="MW")
    plt.setp(ax.get_xticklabels(), rotation=60, ha="right", fontsize=7)
    ax.legend(frameon=False)
    return _save(fig, "24_correction_example")


def make_all() -> list[str]:
    _style()
    em = A.load("ember_monthly")
    nat = A.national(em).sort_values("period")
    daily = A.load("demand_daily")
    nd = A.national_daily(daily)
    dw = A.load("demand_weather_daily")
    xn = A.load("xcheck_national_monthly")
    out = [
        fig_generation_trend(nat), fig_mix_area(nat), fig_mix_shares(nat), fig_renewable_share(nat),
        fig_seasonal_box(nat[nat.year.between(2019, 2024)]), fig_state_bars(em, 2024), fig_state_heatmap(em),
        fig_capacity_trend(nat), fig_capacity_scatter(em, 2024), fig_cf_box(em, 2024), fig_emissions(nat),
        fig_emissions_scatter(em, 2024), fig_demand_series(nd), fig_demand_seasonal(nd), fig_peak_hist(nd, daily),
        fig_shortfall(nd, daily), fig_weekday(nd), fig_weather(dw), fig_weather_corr(dw),
        fig_corr_matrix(em, daily), fig_missingness(daily, em), fig_state_energy_heatmap(daily),
        fig_cross_source(xn), fig_corrections(daily),
    ]
    print(f"{len(out)} figures written to {C.FIGURES_DIR}")
    return out


if __name__ == "__main__":
    make_all()
