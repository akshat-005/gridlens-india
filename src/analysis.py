"""Statistical analysis shared by the pipeline (findings.json, report figures) and the
dashboard (live KPIs and 'Key observations').  All functions are pure DataFrame -> value."""
from __future__ import annotations

import json
from functools import lru_cache

import numpy as np
import pandas as pd

from . import config as C
from .utils import safe_ratio


# ---------------------------------------------------------------------------
# data access
# ---------------------------------------------------------------------------
@lru_cache(maxsize=None)
def _load_cached(name: str) -> pd.DataFrame:
    return pd.read_parquet(C.PROCESSED_DIR / f"{name}.parquet")


def load(name: str) -> pd.DataFrame:
    """Processed table (a copy, so callers may mutate)."""
    return _load_cached(name).copy()


def states_only(df: pd.DataFrame) -> pd.DataFrame:
    return df.loc[df["geo_type"] == "state_ut"]


def national(df: pd.DataFrame) -> pd.DataFrame:
    return df.loc[df["geo_type"] == "national_total"]


# ---------------------------------------------------------------------------
# aggregation primitives
# ---------------------------------------------------------------------------
FUEL_GEN_COLS = [f"gen_{f}_gwh" for f in C.FUELS]


def mix_totals(df: pd.DataFrame) -> pd.Series:
    """Sum generation per fuel (GWh) over whatever rows are passed in."""
    return df[FUEL_GEN_COLS].sum(min_count=1).rename(lambda c: c[4:-4])


def share_sum_over_sum(df: pd.DataFrame, part_cols: list[str] | str, total_col: str = "gen_total_gwh") -> float:
    cols = [part_cols] if isinstance(part_cols, str) else part_cols
    num, den = df[cols].sum(min_count=1).sum(min_count=1), df[total_col].sum(min_count=1)
    return float(num / den * 100) if pd.notna(num) and pd.notna(den) and den != 0 else float("nan")


def co2_intensity(df: pd.DataFrame) -> float:
    """g CO2/kWh for any selection = sum(emissions)/sum(generation) x 1000."""
    e, g = df["emis_total_ktco2"].sum(min_count=1), df["gen_total_gwh"].sum(min_count=1)
    return float(e / g * 1000) if pd.notna(e) and pd.notna(g) and g != 0 else float("nan")


def cagr(first: float, last: float, years: float) -> float:
    if not (first and last and first > 0 and last > 0 and years > 0):
        return float("nan")
    return float(((last / first) ** (1 / years) - 1) * 100)


def pct_change(new: float, old: float) -> float:
    return float((new / old - 1) * 100) if old and pd.notna(old) and pd.notna(new) and old != 0 else float("nan")


def like_for_like(df: pd.DataFrame, col: str, y_new: int, y_old: int, months: list[int] | None = None) -> dict:
    """Compare the same calendar months of two years (both must have all those months)."""
    d = df.dropna(subset=[col])
    new, old = d[d["year"] == y_new], d[d["year"] == y_old]
    months = months or sorted(set(new["month"]) & set(old["month"]))
    new, old = new[new["month"].isin(months)], old[old["month"].isin(months)]
    return {"months": months, "new": float(new[col].sum()), "old": float(old[col].sum()),
            "pct": pct_change(new[col].sum(), old[col].sum()), "y_new": y_new, "y_old": y_old}


# ---------------------------------------------------------------------------
# trend estimation & robustness
# ---------------------------------------------------------------------------
def ols_trend(dates: pd.Series, y: pd.Series, log: bool = False, month_fe: bool = True) -> dict:
    """OLS time trend (per year) with HAC (Newey-West) standard errors.  With month_fe the
    regression includes month-of-year dummies so the slope is not driven by seasonality."""
    import statsmodels.api as sm
    d = pd.DataFrame({"t": (pd.to_datetime(dates) - pd.Timestamp("2019-01-01")).dt.days / 365.25, "y": y.to_numpy(),
                      "m": pd.to_datetime(dates).dt.month.to_numpy()}).dropna()
    if len(d) < 24:
        return {"n": len(d)}
    yy = np.log(d["y"]) if log else d["y"]
    X = pd.concat([d[["t"]], pd.get_dummies(d["m"], prefix="m", drop_first=True, dtype=float)], axis=1) if month_fe else d[["t"]]
    res = sm.OLS(yy, sm.add_constant(X)).fit(cov_type="HAC", cov_kwds={"maxlags": 6})
    ci = res.conf_int().loc["t"]
    slope = float(res.params["t"])
    out = {"n": int(len(d)), "slope_per_year": slope, "ci_low": float(ci[0]), "ci_high": float(ci[1]),
           "p_value": float(res.pvalues["t"]), "r2": float(res.rsquared)}
    if log:
        out["growth_pct_per_year"] = float((np.exp(slope) - 1) * 100)
        out["growth_ci_pct"] = [float((np.exp(ci[0]) - 1) * 100), float((np.exp(ci[1]) - 1) * 100)]
    return out


def theil_sen_trend(dates: pd.Series, y: pd.Series) -> dict:
    """Robust slope (per year) of the de-seasonalised series (month means removed)."""
    from scipy.stats import theilslopes
    d = pd.DataFrame({"t": (pd.to_datetime(dates) - pd.Timestamp("2019-01-01")).dt.days / 365.25, "y": y.to_numpy(),
                      "m": pd.to_datetime(dates).dt.month.to_numpy()}).dropna()
    if len(d) < 24:
        return {"n": len(d)}
    d["y"] = d["y"] - d.groupby("m")["y"].transform("mean")
    s, i, lo, hi = theilslopes(d["y"], d["t"])
    return {"n": int(len(d)), "slope_per_year": float(s), "ci_low": float(lo), "ci_high": float(hi)}


def seasonal_index(monthly: pd.DataFrame, col: str, date_col: str = "period") -> pd.Series:
    """Mean of (value / that year's mean) by calendar month, using complete years only."""
    d = monthly[[date_col, col]].dropna().copy()
    d["year"], d["month"] = d[date_col].dt.year, d[date_col].dt.month
    full = d.groupby("year")["month"].nunique()
    d = d[d["year"].isin(full[full == 12].index)]
    d["rel"] = d[col] / d.groupby("year")[col].transform("mean")
    return d.groupby("month")["rel"].mean()


def robust_z(s: pd.Series) -> pd.Series:
    med = s.median()
    mad = (s - med).abs().median()
    return (s - med) / (1.4826 * mad) if mad else s * np.nan


# ---------------------------------------------------------------------------
# Ember summaries
# ---------------------------------------------------------------------------
def yearly_national(ember_m: pd.DataFrame) -> pd.DataFrame:
    n = national(ember_m)
    g = n.groupby("year").agg(
        months=("period", "count"), gen_gwh=("gen_total_gwh", "sum"),
        coal_gwh=("gen_coal_gwh", "sum"), renewables_gwh=("gen_renewables_gwh", "sum"),
        wind_solar_gwh=("gen_wind_solar_gwh", "sum"), solar_gwh=("gen_solar_gwh", "sum"),
        wind_gwh=("gen_wind_gwh", "sum"), hydro_gwh=("gen_hydro_gwh", "sum"),
        nuclear_gwh=("gen_nuclear_gwh", "sum"), fossil_gwh=("gen_fossil_gwh", "sum"),
        emissions_kt=("emis_total_ktco2", "sum")).reset_index()
    g["renewable_share_pct"] = g["renewables_gwh"] / g["gen_gwh"] * 100
    g["wind_solar_share_pct"] = g["wind_solar_gwh"] / g["gen_gwh"] * 100
    g["coal_share_pct"] = g["coal_gwh"] / g["gen_gwh"] * 100
    g["co2_intensity_g_per_kwh"] = g["emissions_kt"] / g["gen_gwh"] * 1000
    return g


def state_summary(ember_m: pd.DataFrame, year: int) -> pd.DataFrame:
    s = states_only(ember_m)
    s = s[s["year"] == year]
    g = s.groupby("state").agg(
        months=("period", "count"), gen_gwh=("gen_total_gwh", "sum"), renewables_gwh=("gen_renewables_gwh", "sum"),
        wind_solar_gwh=("gen_wind_solar_gwh", "sum"), coal_gwh=("gen_coal_gwh", "sum"),
        emissions_kt=("emis_total_ktco2", "sum"), cap_mw=("cap_clean_mw", "last")).reset_index()
    g["renewable_share_pct"] = safe_ratio(g["renewables_gwh"], g["gen_gwh"]) * 100
    g["coal_share_pct"] = safe_ratio(g["coal_gwh"], g["gen_gwh"]) * 100
    g["co2_intensity"] = safe_ratio(g["emissions_kt"], g["gen_gwh"]) * 1000
    g["share_of_national_pct"] = g["gen_gwh"] / g["gen_gwh"].sum() * 100
    return g


def capacity_factor_table(ember_m: pd.DataFrame, year: int, fuels: list[str] | None = None) -> pd.DataFrame:
    """State x fuel implied capacity factor for a year: sum(GWh) / (mean monthly MW x hours/1000)."""
    fuels = fuels or ["coal", "gas", "hydro", "solar", "wind", "nuclear"]
    s = states_only(ember_m)
    s = s[s["year"] == year]
    hours = float(s.drop_duplicates("period")["days_in_month"].sum() * 24)
    rows = []
    for fuel in fuels:
        g = s.groupby("state").agg(gen=(f"gen_{fuel}_gwh", "sum"), cap=(f"cap_{fuel}_mw", "mean"),
                                   n=(f"cap_{fuel}_mw", "count"))
        g["fuel"] = fuel
        g["cf_pct"] = safe_ratio(g["gen"], g["cap"] * hours / 1000) * 100
        rows.append(g.reset_index())
    return pd.concat(rows, ignore_index=True)


def unusual_capacity_combos(cf: pd.DataFrame, min_cap_mw: float = 300.0, z_cut: float = 2.5) -> pd.DataFrame:
    """State-fuel pairs worth a closer look: implied capacity factor far from the other states'
    for the same fuel (|robust z| > z_cut), capacity above 100 %, or capacity with zero generation."""
    d = cf[cf["cap"] >= min_cap_mw].copy()
    d["robust_z"] = d.groupby("fuel")["cf_pct"].transform(robust_z)
    reason = np.select(
        [d["cf_pct"] > 100, d["gen"] == 0, d["robust_z"].abs() > z_cut],
        ["generation exceeds nameplate x hours", "capacity but zero generation", "far from peer states"], "")
    d["reason"] = reason
    return d[d["reason"] != ""].sort_values("robust_z", key=lambda s: s.abs(), ascending=False)[
        ["state", "fuel", "cap", "gen", "cf_pct", "robust_z", "reason"]].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Demand summaries
# ---------------------------------------------------------------------------
def national_daily(daily: pd.DataFrame) -> pd.DataFrame:
    return daily.loc[daily["entity"] == "Total"].sort_values("date").reset_index(drop=True)


def state_daily(daily: pd.DataFrame) -> pd.DataFrame:
    return daily.loc[daily["entity_type"] == "state_ut"]


def top_days(df: pd.DataFrame, col: str, n: int = 10, entity: bool = False) -> pd.DataFrame:
    cols = ["date", *(["entity"] if entity else []), col]
    return df.dropna(subset=[col]).nlargest(n, col)[cols].reset_index(drop=True)


def weekday_weekend(daily_total: pd.DataFrame) -> dict:
    """Weekend effect on energy met, using energy relative to a centred 28-day mean so the
    growth trend and season do not leak in.  Mann-Whitney U as a distribution-free check."""
    from scipy.stats import mannwhitneyu
    d = daily_total.dropna(subset=["energy_met_mu"]).set_index("date")["energy_met_mu"]
    d = d[~d.index.duplicated()]
    base = d.rolling("28D", center=True, min_periods=20).mean()
    rel = (d / base).dropna()
    wk = rel[rel.index.dayofweek >= 5]
    wd = rel[rel.index.dayofweek < 5]
    stat = mannwhitneyu(wd, wk, alternative="two-sided")
    return {"weekday_rel": float(wd.mean()), "weekend_rel": float(wk.mean()),
            "diff_pct": float((wk.mean() / wd.mean() - 1) * 100), "n_weekday": int(len(wd)), "n_weekend": int(len(wk)),
            "mannwhitney_p": float(stat.pvalue),
            "by_weekday": {int(k): float(v) for k, v in rel.groupby(rel.index.dayofweek).mean().items()}}


def shortfall_by_state(daily: pd.DataFrame, start=None, end=None) -> pd.DataFrame:
    d = state_daily(daily)
    if start is not None:
        d = d[(d["date"] >= start) & (d["date"] <= end)]
    g = d.groupby("entity").agg(
        days=("peak_unmet_mw", "count"), mean_unmet_mw=("peak_unmet_mw", "mean"), max_unmet_mw=("peak_unmet_mw", "max"),
        days_positive=("peak_unmet_mw", lambda s: int((s > 0).sum())),
        mean_met_mw=("peak_met_mw", "mean"), mean_shortfall_pct=("shortfall_pct", "mean")).reset_index()
    g["pct_days_positive"] = safe_ratio(g["days_positive"], g["days"]) * 100
    return g


# ---------------------------------------------------------------------------
# Weather relationships
# ---------------------------------------------------------------------------
def weather_correlations(dw: pd.DataFrame, weather_col: str = "t2m_mean_c", value_col: str = "energy_detrended",
                         lags=(0, 1, 2, 3), method: str = "spearman", min_n: int = 200) -> pd.DataFrame:
    """Per-entity correlation of a daily demand indicator with weather lagged by L days."""
    rows = []
    for ent, g in dw.groupby("entity", sort=False):
        g = g.sort_values("date").set_index("date")
        g = g[~g.index.duplicated()]
        full = g.reindex(pd.date_range(g.index.min(), g.index.max()))
        for lag in lags:
            x = full[weather_col].shift(lag)
            ok = x.notna() & full[value_col].notna()
            n = int(ok.sum())
            r = float(x[ok].corr(full.loc[ok, value_col], method=method)) if n >= min_n else float("nan")
            rows.append({"entity": ent, "lag_days": lag, "n": n, "corr": r})
    return pd.DataFrame(rows)


def seasonal_weather_corr(dw: pd.DataFrame, weather_col="t2m_mean_c", value_col="energy_detrended",
                          method="spearman", min_n=60) -> pd.DataFrame:
    rows = []
    d = dw.dropna(subset=[weather_col, value_col])
    for (ent, season), g in d.groupby(["entity", "season"]):
        if len(g) >= min_n:
            rows.append({"entity": ent, "season": season, "n": len(g),
                         "corr": float(g[weather_col].corr(g[value_col], method=method))})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Dashboard observations (computed live from the filtered frames)
# ---------------------------------------------------------------------------
def _fmt_period(a, b) -> str:
    a, b = pd.Timestamp(a), pd.Timestamp(b)
    return a.strftime("%b %Y") if (a.year, a.month) == (b.year, b.month) else f"{a.strftime('%b %Y')} - {b.strftime('%b %Y')}"


def generation_observations(sel: pd.DataFrame, full_nat: pd.DataFrame | None = None) -> list[dict]:
    """Descriptive observations about a generation selection (any state mix / period)."""
    obs = []
    if sel.empty or sel["gen_total_gwh"].dropna().empty:
        return obs
    per = _fmt_period(sel["period"].min(), sel["period"].max())
    tot = sel["gen_total_gwh"].sum()
    mix = mix_totals(sel)
    top = mix.sort_values(ascending=False)
    obs.append({"metric": "Largest source", "period": per, "kind": "descriptive",
                "text": f"{C.FUEL_LABELS[top.index[0]]} supplied {top.iloc[0] / tot * 100:.1f}% of generation "
                        f"({top.iloc[0] / 1000:,.1f} TWh of {tot / 1000:,.1f} TWh)."})
    rs = share_sum_over_sum(sel, "gen_renewables_gwh")
    ws = share_sum_over_sum(sel, "gen_wind_solar_gwh")
    obs.append({"metric": "Renewable share", "period": per, "kind": "descriptive",
                "text": f"Renewables (incl. hydro) were {rs:.1f}% of generation; wind + solar alone {ws:.1f}%."})
    by_year = sel.groupby("year").agg(g=("gen_total_gwh", "sum"), r=("gen_renewables_gwh", "sum"), n=("period", "nunique"))
    full_years = by_year[by_year["n"] >= 12]
    if len(full_years) >= 2:
        a, b = full_years.index[0], full_years.index[-1]
        sa, sb = full_years.loc[a, "r"] / full_years.loc[a, "g"] * 100, full_years.loc[b, "r"] / full_years.loc[b, "g"] * 100
        obs.append({"metric": "Renewable share change", "period": f"{a} vs {b} (full years)", "kind": "descriptive",
                    "text": f"Renewable share moved from {sa:.1f}% to {sb:.1f}% ({sb - sa:+.1f} percentage points)."})
        ga, gb = full_years.loc[a, "g"], full_years.loc[b, "g"]
        obs.append({"metric": "Generation growth", "period": f"{a} vs {b} (full years)", "kind": "descriptive",
                    "text": f"Total generation changed by {pct_change(gb, ga):+.1f}% ({cagr(ga, gb, b - a):.1f}% a year compounded)."})
    cm = sel.groupby("month")["gen_total_gwh"].mean()
    if len(cm) == 12:
        obs.append({"metric": "Seasonality", "period": per, "kind": "descriptive",
                    "text": f"Average generation is highest in {pd.Timestamp(2000, int(cm.idxmax()), 1):%B} and lowest in "
                            f"{pd.Timestamp(2000, int(cm.idxmin()), 1):%B} ({(cm.max() / cm.min() - 1) * 100:.0f}% apart)."})
    return obs


def demand_observations(sel: pd.DataFrame, entity_label: str) -> list[dict]:
    obs = []
    if sel.empty:
        return obs
    per = _fmt_period(sel["date"].min(), sel["date"].max())
    pk = sel.dropna(subset=["peak_met_mw"])
    if not pk.empty:
        r = pk.loc[pk["peak_met_mw"].idxmax()]
        suffix = " (reported national total, a sum of state peaks)" if entity_label == "All India" else ""
        obs.append({"metric": "Highest peak met", "period": per, "kind": "descriptive",
                    "text": f"{entity_label}: the highest daily peak power met was {r['peak_met_mw']:,.0f} MW on {r['date']:%d %b %Y}{suffix}."})
    sf = sel.dropna(subset=["peak_unmet_mw"])
    if not sf.empty:
        r = sf.loc[sf["peak_unmet_mw"].idxmax()]
        pos = (sf["peak_unmet_mw"] > 0).mean() * 100
        obs.append({"metric": "Largest reported shortfall", "period": per, "kind": "descriptive",
                    "text": f"Reported unmet peak was positive on {pos:.0f}% of days; the largest was "
                            f"{r['peak_unmet_mw']:,.0f} MW on {r['date']:%d %b %Y}."})
    en = sel.dropna(subset=["energy_met_mu"])
    if not en.empty:
        seas = en.groupby("season")["energy_met_mu"].mean()
        obs.append({"metric": "Seasonal energy", "period": per, "kind": "descriptive",
                    "text": f"Mean daily energy met is highest in the {seas.idxmax()} season ({seas.max():,.0f} MU/day) "
                            f"and lowest in {seas.idxmin()} ({seas.min():,.0f} MU/day)."})
    return obs


# ---------------------------------------------------------------------------
# findings.json  (used by the report and by the Data Quality / Overview pages)
# ---------------------------------------------------------------------------
def compute_findings() -> dict:
    em, ey = load("ember_monthly"), load("ember_yearly")
    daily, dmon = load("demand_daily"), load("demand_monthly")
    dw, nat_w = load("demand_weather_daily"), load("national_utci_daily")
    xn, xs = load("xcheck_national_monthly"), load("xcheck_state_monthly")
    F: dict = {}

    # coverage -------------------------------------------------------------------------------
    F["coverage"] = {
        "ember_monthly": [str(em["period"].min().date()), str(em["period"].max().date())],
        "demand_daily": [str(daily["date"].min().date()), str(daily["date"].max().date())],
        "weather_daily": [str(dw["date"].min().date()), str(dw["date"].max().date())],
    }

    # national generation ------------------------------------------------------------------
    yn = yearly_national(em)
    F["national_yearly"] = yn.to_dict("records")
    full = yn[yn["months"] == 12]
    a, b = full.iloc[0], full.iloc[-1]
    n_years = int(b["year"] - a["year"])
    F["generation_growth"] = {
        "first_year": int(a["year"]), "last_full_year": int(b["year"]),
        "total_pct": pct_change(b["gen_gwh"], a["gen_gwh"]), "cagr_pct": cagr(a["gen_gwh"], b["gen_gwh"], n_years),
        "covid_2020_yoy_pct": pct_change(full.loc[full.year == 2020, "gen_gwh"].iloc[0], a["gen_gwh"]),
        "yoy_pct": {int(r.year): pct_change(r.gen_gwh, full.loc[full.year == r.year - 1, "gen_gwh"].iloc[0])
                    for r in full.itertuples() if (full.year == r.year - 1).any()},
    }
    nat = national(em)
    F["jan_nov_2025_vs_2024"] = {k: like_for_like(nat, c, 2025, 2024, list(range(1, 12))) for k, c in {
        "total": "gen_total_gwh", "coal": "gen_coal_gwh", "solar": "gen_solar_gwh", "wind": "gen_wind_gwh", "wind_solar": "gen_wind_solar_gwh",
        "renewables": "gen_renewables_gwh", "hydro": "gen_hydro_gwh", "emissions": "emis_total_ktco2"}.items()}

    # fuel mix --------------------------------------------------------------------------------
    mix = {}
    for yr in (int(a["year"]), int(b["year"])):
        sub = nat[nat["year"] == yr]
        mix[yr] = (mix_totals(sub) / sub["gen_total_gwh"].sum() * 100).round(3).to_dict()
    F["fuel_mix_pct"] = mix
    F["mix_shift_pp"] = {f: mix[int(b["year"])][f] - mix[int(a["year"])][f] for f in C.FUELS}
    cap_n = nat.set_index("period")
    first_cap = cap_n["cap_solar_mw"].dropna()
    F["solar_capacity"] = {"first_period": str(first_cap.index[0].date()), "first_mw": float(first_cap.iloc[0]),
                           "last_period": str(first_cap.index[-1].date()), "last_mw": float(first_cap.iloc[-1]),
                           "multiple": float(first_cap.iloc[-1] / first_cap.iloc[0])}
    F["capacity_gw_last"] = {f: float(cap_n[f"cap_{f}_mw"].dropna().iloc[-1] / 1000) for f in
                             ["coal", "gas", "nuclear", "hydro", "solar", "wind", "bioenergy"]}

    # trends & robustness -------------------------------------------------------------------
    nat_m = nat.sort_values("period")
    t_all = ols_trend(nat_m["period"], nat_m["gen_total_gwh"], log=True)
    no20 = nat_m[nat_m["year"] != 2020]
    F["trend_generation"] = {
        "ols_log_month_fe": t_all, "ols_excluding_2020": ols_trend(no20["period"], no20["gen_total_gwh"], log=True),
        "theil_sen_gwh_per_year": theil_sen_trend(nat_m["period"], nat_m["gen_total_gwh"]),
        "ols_gwh_per_year": ols_trend(nat_m["period"], nat_m["gen_total_gwh"], log=False),
    }
    sol = nat_m.dropna(subset=["gen_solar_gwh"])
    F["trend_solar_share"] = ols_trend(sol["period"], sol["gen_solar_gwh"] / sol["gen_total_gwh"] * 100, log=False)

    # anomalies in monthly national generation (residual from trend + month effects) -------------
    d = nat_m[["period", "gen_total_gwh"]].dropna().copy()
    d["ly"] = np.log(d["gen_total_gwh"])
    d["t"] = np.arange(len(d)) / 12
    X = pd.concat([d[["t"]], pd.get_dummies(d["period"].dt.month, drop_first=True, dtype=float)], axis=1)
    beta = np.linalg.lstsq(np.column_stack([np.ones(len(d)), X.to_numpy()]), d["ly"].to_numpy(), rcond=None)[0]
    d["resid"] = d["ly"] - np.column_stack([np.ones(len(d)), X.to_numpy()]) @ beta
    d["z"] = robust_z(d["resid"])
    an = d.loc[d["z"].abs() > 3.5, ["period", "gen_total_gwh", "z"]]
    F["generation_anomalies"] = [{"period": str(r.period.date()), "gen_gwh": r.gen_total_gwh, "robust_z": r.z} for r in an.itertuples()]

    # seasonality ----------------------------------------------------------------------------
    si = seasonal_index(nat_m, "gen_total_gwh")
    F["seasonal_index_generation"] = {int(k): float(v) for k, v in si.items()}
    nat_m = nat_m.assign(ren_share=nat_m["gen_renewables_gwh"] / nat_m["gen_total_gwh"] * 100,
                         solar_share=nat_m["gen_solar_gwh"] / nat_m["gen_total_gwh"] * 100,
                         wind_share=nat_m["gen_wind_gwh"] / nat_m["gen_total_gwh"] * 100)
    cm = nat_m[nat_m["year"].between(2019, 2024)].groupby("month")[["ren_share", "solar_share", "wind_share"]].mean()
    F["seasonal_renewable_share_pct"] = {k: {int(m): float(v) for m, v in cm[k].items()} for k in cm.columns}

    # states ------------------------------------------------------------------------------------
    ss = state_summary(em, int(b["year"])).sort_values("gen_gwh", ascending=False)
    F["states_last_full_year"] = ss.round(3).to_dict("records")
    big = ss[ss["gen_gwh"] >= 5000]
    F["state_rankings"] = {
        "top5_generation": ss.head(5)[["state", "gen_gwh", "share_of_national_pct"]].to_dict("records"),
        "top5_renewable_share_big": big.nlargest(5, "renewable_share_pct")[["state", "renewable_share_pct", "gen_gwh"]].to_dict("records"),
        "lowest5_renewable_share_big": big.nsmallest(5, "renewable_share_pct")[["state", "renewable_share_pct", "gen_gwh"]].to_dict("records"),
        "highest5_coal_share_big": big.nlargest(5, "coal_share_pct")[["state", "coal_share_pct"]].to_dict("records"),
        "n_states_generation_ge_5twh": int(len(big)),
        "top5_share_of_national_pct": float(ss.head(5)["share_of_national_pct"].sum()),
    }
    first_y = int(a["year"])
    sa, sb = state_summary(em, first_y).set_index("state"), ss.set_index("state")
    chg = (sb["renewable_share_pct"] - sa["renewable_share_pct"]).dropna()
    chg = chg[sb["gen_gwh"].reindex(chg.index) >= 5000]
    F["state_renewable_share_change_pp"] = {"largest_gain": chg.nlargest(5).round(2).to_dict(),
                                            "largest_loss": chg.nsmallest(5).round(2).to_dict()}
    gg = ((sb["gen_gwh"] / sa["gen_gwh"]) ** (1 / n_years) - 1).dropna() * 100
    gg = gg[sb["gen_gwh"].reindex(gg.index) >= 5000]
    F["state_generation_cagr_pct"] = {"fastest": gg.nlargest(5).round(2).to_dict(), "slowest": gg.nsmallest(5).round(2).to_dict()}

    # capacity vs generation ----------------------------------------------------------------------
    cf = capacity_factor_table(em, int(b["year"]))
    natcf = {}
    nat_last = nat[nat["year"] == int(b["year"])]
    hours = float(nat_last["days_in_month"].sum() * 24)
    for f_ in ["coal", "gas", "nuclear", "hydro", "solar", "wind"]:
        natcf[f_] = float(nat_last[f"gen_{f_}_gwh"].sum() / (nat_last[f"cap_{f_}_mw"].mean() * hours / 1000) * 100)
    F["implied_capacity_factor_pct_national"] = natcf
    unusual = unusual_capacity_combos(cf)
    F["capacity_factor_gt_100_cases"] = int((cf["cf_pct"] > 100).sum())
    F["capacity_factor_unusual"] = unusual.head(10).round(2).to_dict("records")
    # correlation of state installed capacity vs generation (log-log), last full year
    cap_tot = states_only(em)[states_only(em)["year"] == int(b["year"])].groupby("state").agg(
        cap=("cap_fossil_mw", "mean"), clean=("cap_clean_mw", "mean"), gen=("gen_total_gwh", "sum")).reset_index()
    cap_tot["cap_all"] = cap_tot["cap"].fillna(0) + cap_tot["clean"].fillna(0)
    ok = cap_tot[(cap_tot["cap_all"] > 0) & (cap_tot["gen"] > 0)]
    F["capacity_vs_generation"] = {
        "n_states": int(len(ok)), "log_pearson": float(np.corrcoef(np.log(ok["cap_all"]), np.log(ok["gen"]))[0, 1]),
        "spearman": float(ok["cap_all"].corr(ok["gen"], method="spearman"))}

    # emissions ---------------------------------------------------------------------------------
    F["emissions_national"] = {
        "yearly_mt": {int(r.year): float(r.emissions_kt / 1000) for r in yn.itertuples() if r.months == 12},
        "intensity_yearly": {int(r.year): float(r.co2_intensity_g_per_kwh) for r in yn.itertuples() if r.months == 12},
    }
    F["intensity_trend_per_year"] = ols_trend(nat_m["period"], nat_m["emis_total_ktco2"] / nat_m["gen_total_gwh"] * 1000)
    chk = nat[["emis_total_ktco2", "gen_total_gwh", "emis_co2_intensity_provided_g_per_kwh"]].dropna()
    F["intensity_recompute_max_abs_diff"] = float(((chk["emis_total_ktco2"] / chk["gen_total_gwh"] * 1000) -
                                                  chk["emis_co2_intensity_provided_g_per_kwh"]).abs().max())
    s_last = states_only(em)[states_only(em)["year"] == int(b["year"])].groupby("state").agg(
        e=("emis_total_ktco2", "sum"), g=("gen_total_gwh", "sum"), coal=("gen_coal_gwh", "sum")).reset_index()
    s_last = s_last[s_last["g"] >= 5000]
    s_last["intensity"] = s_last["e"] / s_last["g"] * 1000
    s_last["coal_share"] = s_last["coal"] / s_last["g"] * 100
    F["emissions_states"] = {
        "n": int(len(s_last)),
        "corr_coal_share_vs_intensity_pearson": float(s_last["coal_share"].corr(s_last["intensity"])),
        "corr_coal_share_vs_intensity_spearman": float(s_last["coal_share"].corr(s_last["intensity"], method="spearman")),
        "corr_generation_vs_emissions_spearman": float(s_last["g"].corr(s_last["e"], method="spearman")),
        "top5_emitters_kt": states_only(em)[states_only(em)["year"] == int(b["year"])].groupby("state")["emis_total_ktco2"].sum()
        .nlargest(5).round(0).to_dict(),
        "highest_intensity": s_last.nlargest(5, "intensity")[["state", "intensity"]].round(1).to_dict("records"),
        "lowest_intensity": s_last.nsmallest(5, "intensity")[["state", "intensity"]].round(1).to_dict("records"),
    }

    # demand -------------------------------------------------------------------------------------
    nd = national_daily(daily)
    nm = dmon[(dmon["entity"] == "Total")].sort_values("month_start")
    nm_ok = nm[nm["month_adequate"]].copy()
    nm_ok["year"] = nm_ok["month_start"].dt.year
    F["demand_coverage"] = {
        "national_months_total": int(len(nm)), "national_months_adequate": int(len(nm_ok)),
        "excluded_months": [str(x.date())[:7] for x in nm.loc[~nm["month_adequate"], "month_start"]],
        "calendar_days_missing": int(len(pd.date_range(nd["date"].min(), nd["date"].max())) - nd["date"].nunique()),
    }
    ann = nm_ok.groupby("year").agg(mean_mu_per_day=("energy_mu_per_day", "mean"), n=("energy_mu_per_day", "count"),
                                    max_peak_mw=("peak_met_mw_max", "max"))
    F["demand_yearly"] = {int(k): {"mean_mu_per_day": float(v.mean_mu_per_day), "months": int(v.n),
                                   "max_peak_met_mw": float(v.max_peak_mw)} for k, v in ann.iterrows()}
    F["demand_trend"] = ols_trend(nm_ok["month_start"], nm_ok["energy_mu_per_day"], log=True)
    nm_no20 = nm_ok[~nm_ok["year"].isin([2020])]
    F["demand_trend_excl_2020"] = ols_trend(nm_no20["month_start"], nm_no20["energy_mu_per_day"], log=True)
    F["demand_theil_sen"] = theil_sen_trend(nm_ok["month_start"], nm_ok["energy_mu_per_day"])
    F["peak_top10"] = top_days(nd, "peak_met_mw", 10).assign(date=lambda x: x["date"].astype(str)).to_dict("records")
    F["energy_top5"] = top_days(nd, "energy_met_mu", 5).assign(date=lambda x: x["date"].astype(str)).to_dict("records")
    F["unmet_top10_national_sum"] = top_days(nd, "peak_unmet_mw", 10).assign(date=lambda x: x["date"].astype(str)).to_dict("records")
    mon_peak = nd.groupby("month")["peak_met_mw"].agg(["mean", "max"])
    F["peak_by_month"] = {int(m): {"mean": float(r["mean"]), "max": float(r["max"])} for m, r in mon_peak.iterrows()}
    F["energy_by_season"] = nd.groupby("season")["energy_met_mu"].mean().round(1).to_dict()
    F["weekday_weekend_energy"] = weekday_weekend(nd)
    F["load_factor"] = {"median_pct": float(nd["load_factor_pct"].median()), "p05": float(nd["load_factor_pct"].quantile(.05)),
                        "p95": float(nd["load_factor_pct"].quantile(.95))}
    yr_short = nd.groupby("year")["shortfall_pct"].agg(["mean", "median"])
    F["shortfall_by_year_pct"] = {int(k): {"mean": float(v["mean"]), "median": float(v["median"])} for k, v in yr_short.iterrows()}
    F["shortfall_days_positive_pct"] = float((nd["peak_unmet_mw"] > 0).mean() * 100)
    sh_all = shortfall_by_state(daily)
    sh_recent = shortfall_by_state(daily, pd.Timestamp("2021-05-01"), pd.Timestamp("2024-04-28"))
    F["shortfall_states_all"] = sh_all.nlargest(8, "mean_shortfall_pct")[["entity", "mean_shortfall_pct", "mean_unmet_mw", "pct_days_positive"]].round(3).to_dict("records")
    F["shortfall_states_recent3y"] = sh_recent.nlargest(8, "mean_shortfall_pct")[["entity", "mean_shortfall_pct", "mean_unmet_mw", "pct_days_positive"]].round(3).to_dict("records")
    sdf = state_daily(daily)
    F["state_energy_rank_last_year"] = (sdf[sdf["date"] >= "2023-05-01"].groupby("entity")["energy_met_mu"].mean()
                                        .nlargest(8).round(1).to_dict())
    F["anomaly_counts"] = {c: int(daily[c].sum()) for c in [
        "energy_spike", "energy_magnitude_typo", "peak_met_spike", "peak_met_magnitude_typo", "peak_unmet_spike",
        "energy_invalid_negative", "peak_unmet_invalid_negative", "load_factor_inconsistent"]}
    spk = daily.loc[daily["energy_spike"] & (daily["entity_type"] != "national_total"), ["date", "entity", "energy_met_mu"]].dropna()
    rows = []
    for r in spk.itertuples():
        near = daily[(daily["entity"] == r.entity) & (daily["date"].between(r.date - pd.Timedelta(days=15), r.date + pd.Timedelta(days=15))) & (daily["date"] != r.date)]
        med = near["energy_met_mu"].median()
        rows.append({"date": str(r.date.date()), "entity": r.entity, "energy_met_mu": float(r.energy_met_mu), "local_median_mu": float(med),
                     "ratio_to_local_median": float(r.energy_met_mu / med) if med else None})
    rows.sort(key=lambda x: abs(np.log(x["ratio_to_local_median"])) if x["ratio_to_local_median"] else 0, reverse=True)
    F["largest_energy_spikes"] = rows[:8]

    # cross-source ---------------------------------------------------------------------------------
    adq = xn[xn["month_adequate"]]
    F["energy_met_vs_generation_national"] = {
        "months": int(len(adq)), "mean_ratio": float(adq["energy_met_to_generation"].mean()),
        "min_ratio": float(adq["energy_met_to_generation"].min()), "max_ratio": float(adq["energy_met_to_generation"].max()),
        "corr": float(adq["energy_met_mu_per_day"].corr(adq["gen_gwh_per_day"])),
    }

    # weather ----------------------------------------------------------------------------------------
    d = add_season(dw)
    wc = weather_correlations(d)
    wraw = weather_correlations(d, value_col="energy_met_mu", lags=(0,))
    lag0 = wc[wc["lag_days"] == 0].set_index("entity")
    lagbest = wc.loc[wc.dropna(subset=["corr"]).groupby("entity")["corr"].apply(lambda s: s.abs().idxmax())].set_index("entity")
    F["weather"] = {
        "n_entities": int(lag0["corr"].notna().sum()), "n_rows": int(d.dropna(subset=["t2m_mean_c", "energy_detrended"]).shape[0]),
        "lag0_detrended_spearman_median": float(lag0["corr"].median()),
        "lag0_detrended_spearman_min": float(lag0["corr"].min()), "lag0_detrended_spearman_max": float(lag0["corr"].max()),
        "raw_energy_spearman_median": float(wraw["corr"].median()),
        "top_positive": lag0["corr"].nlargest(5).round(3).to_dict(), "top_negative": lag0["corr"].nsmallest(5).round(3).to_dict(),
        "best_lag_by_entity_counts": lagbest["lag_days"].value_counts().sort_index().to_dict(),
        "median_corr_by_lag": wc.groupby("lag_days")["corr"].median().round(3).to_dict(),
    }
    sw = seasonal_weather_corr(d)
    F["weather"]["median_corr_by_season"] = sw.groupby("season")["corr"].median().round(3).to_dict()
    nw = nat_w.dropna(subset=["utci_c", "energy_detrended"])
    F["weather"]["national_utci_vs_energy_detrended_spearman"] = float(nw["utci_c"].corr(nw["energy_detrended"], method="spearman"))
    F["weather"]["national_utci_n"] = int(len(nw))
    F["weather"]["national_utci_range"] = [str(nw["date"].min().date()), str(nw["date"].max().date())]
    return json.loads(json.dumps(F, default=_json_default))


def add_season(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    if "season" not in d:
        d["season"] = d["date"].dt.month.map(C.SEASONS)
    return d


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, (pd.Timestamp,)):
        return str(o)
    return str(o)
