"""Application shell: CSS, sidebar navigation, page header, KPI cards and sticky filters."""
from __future__ import annotations

import html
from datetime import date

import pandas as pd
import streamlit as st

from . import charts
from . import config as C
from . import store

# ---------------------------------------------------------------------------
# page registry (used by app.py and the sidebar)
# ---------------------------------------------------------------------------
PAGES = [
    ("pages/1_Overview.py", "Overview", ":material/dashboard:", "overview"),
    ("pages/2_Generation_Explorer.py", "Generation Explorer", ":material/bolt:", "generation"),
    ("pages/3_Renewable_Energy.py", "Renewable Energy", ":material/eco:", "renewables"),
    ("pages/4_Demand_and_Peak_Power.py", "Demand and Peak Power", ":material/speed:", "demand"),
    ("pages/5_Emissions.py", "Emissions and Carbon Intensity", ":material/co2:", "emissions"),
    ("pages/6_State_Comparison.py", "State Comparison", ":material/compare_arrows:", "states"),
    ("pages/7_Capacity_Analysis.py", "Capacity Analysis", ":material/factory:", "capacity"),
    ("pages/8_Weather_Relationships.py", "Weather and Relationships", ":material/thermostat:", "weather"),
    ("pages/9_Data_Quality.py", "Data Quality and Methodology", ":material/fact_check:", "quality"),
]

CSS = f"""
<style>
:root {{
  --gl-navy:{C.NAVY}; --gl-blue:{C.DEEP_BLUE}; --gl-teal:{C.TEAL}; --gl-teal-text:{C.TEAL_TEXT}; --gl-bg:{C.BG}; --gl-card:{C.CARD};
  --gl-text:{C.TEXT}; --gl-text2:{C.TEXT_2}; --gl-border:{C.BORDER}; --gl-warn:{C.WARNING}; --gl-danger:{C.DANGER};
}}
[data-testid="stMainBlockContainer"] {{ max-width: 1360px; padding: 1.6rem 2rem 3rem 2rem; }}
footer {{ visibility: hidden; }}
h1, h2, h3 {{ letter-spacing: -0.01em; }}

/* ---- page header ---- */
.gl-header {{ margin: 0 0 1rem 0; }}
.gl-title {{ font-size: 1.65rem; line-height: 1.2; font-weight: 700; color: var(--gl-text); margin: 0; padding: 0; text-wrap: balance; }}
.gl-desc {{ font-size: .95rem; color: var(--gl-text2); margin: .3rem 0 .6rem 0; max-width: 62rem; text-wrap: pretty; }}
.gl-chips {{ display: flex; flex-wrap: wrap; gap: .4rem; }}
.gl-chip {{ display: inline-flex; gap: .35rem; align-items: center; font-size: .78rem; padding: .2rem .65rem; border-radius: 999px;
  background: #fff; border: 1px solid var(--gl-border); color: var(--gl-text2); }}
.gl-chip b {{ color: var(--gl-text); font-weight: 600; }}
.gl-chip.warn {{ background: #FFF6E5; border-color: #F3D9A4; color: #7A4E08; }}

/* ---- KPI cards ---- */
.gl-kpis {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: .9rem; margin: .25rem 0 1.1rem 0; }}
@media (max-width: 1100px) {{ .gl-kpis {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}
.gl-kpi {{ background: var(--gl-card); border: 1px solid var(--gl-border); border-radius: 10px; padding: .85rem 1rem .8rem 1rem;
  box-shadow: 0 1px 2px rgba(20,36,58,.04); border-top: 3px solid var(--gl-blue); }}
.gl-kpi.teal {{ border-top-color: var(--gl-teal); }} .gl-kpi.warn {{ border-top-color: var(--gl-warn); }} .gl-kpi.grey {{ border-top-color: #94A3B8; }}
.gl-kpi-label {{ font-size: .75rem; text-transform: uppercase; letter-spacing: .06em; color: var(--gl-text2); font-weight: 600; }}
.gl-kpi-value {{ font-size: 1.75rem; font-weight: 700; color: var(--gl-text); font-variant-numeric: tabular-nums; line-height: 1.25; margin-top: .15rem; }}
.gl-kpi-value .u {{ font-size: .85rem; font-weight: 500; color: var(--gl-text2); margin-left: .2rem; }}
.gl-kpi-sub {{ font-size: .8rem; color: var(--gl-text2); margin-top: .1rem; min-height: 1.1rem; }}
.gl-delta {{ display: inline-block; font-size: .78rem; font-weight: 600; margin-top: .4rem; padding: .22rem .6rem; border-radius: 6px; font-variant-numeric: tabular-nums; }}
.gl-delta.pos {{ background: #E6F6F1; color: var(--gl-teal-text); }} .gl-delta.neg {{ background: #FBEAEA; color: #A93532; }}
.gl-delta.neutral {{ background: #EEF2F7; color: var(--gl-text2); }}

/* ---- sections, notes, observations ---- */
h2.gl-section {{ font-size: 1.1rem; font-weight: 650; line-height: 1.3; color: var(--gl-text); margin: 1.5rem 0 .2rem 0; padding: 0; }}
div[data-testid="stCaptionContainer"], div[data-testid="stCaptionContainer"] p {{ color: var(--gl-text2); opacity: 1; }}  /* Streamlit fades captions to ~4.2:1; this restores 5:1 */
.gl-caption {{ font-size: .85rem; color: var(--gl-text2); margin: 0 0 .6rem 0; }}
.gl-note {{ font-size: .85rem; color: #3b4a5f; background: #fff; border: 1px solid var(--gl-border); border-radius: 8px;
  padding: .6rem .85rem; margin: .4rem 0 .8rem 0; max-width: 78ch; text-wrap: pretty; }}
.gl-note.warn {{ background: #FFF8EA; border-color: #F3D9A4; }} .gl-note.teal {{ background: #EAF6F2; border-color: #BFE3D8; }}
.gl-obs-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: .8rem; }}
.gl-obs {{ background: var(--gl-card); border: 1px solid var(--gl-border); border-radius: 10px; padding: .75rem .9rem; }}
.gl-obs .m {{ font-size: .78rem; text-transform: uppercase; letter-spacing: .06em; color: var(--gl-teal-text); font-weight: 700; }}
.gl-obs .t {{ font-size: .92rem; color: var(--gl-text); margin: .25rem 0; }}
.gl-obs .p {{ font-size: .8rem; color: var(--gl-text2); }}

/* ---- containers (keyed => stable selectors) ---- */
.st-key-filters {{ background: #fff; border: 1px solid var(--gl-border); border-radius: 10px; padding: .55rem .9rem .35rem .9rem; margin-bottom: .9rem; }}
.st-key-filters [data-testid="stWidgetLabel"] p {{ font-size: .78rem; font-weight: 600; color: var(--gl-text2); text-transform: uppercase; letter-spacing: .04em; }}
[data-testid="stPlotlyChart"] {{ background: #fff; border: 1px solid var(--gl-border); border-radius: 10px; padding: .25rem .4rem; }}
[role="tablist"] {{ gap: .25rem; }}
[role="tab"] {{ font-weight: 600; }}

/* ---- sidebar ---- */
.gl-brand {{ padding: .4rem .2rem .6rem .2rem; }}
.gl-brand .w {{ font-size: 1.35rem; font-weight: 800; color: #fff; letter-spacing: -.02em; }}
.gl-brand .w span {{ color: #3DD6B5; }}
.gl-brand .d {{ font-size: .78rem; color: #9FB3C8; text-transform: uppercase; letter-spacing: .09em; margin-top: .1rem; }}
.st-key-nav a[data-testid="stPageLink-NavLink"] {{ padding: .42rem .65rem; border-radius: 8px; border-left: 3px solid transparent; }}
.st-key-nav a[data-testid="stPageLink-NavLink"] p {{ font-size: .9rem; font-weight: 500; }}
.st-key-nav a[data-testid="stPageLink-NavLink"][aria-current="page"] {{ background: rgba(61,214,181,.14); border-left-color: #3DD6B5; }}
.st-key-nav a[data-testid="stPageLink-NavLink"][aria-current="page"] p {{ color: #fff; font-weight: 650; }}
.st-key-methodology a[data-testid="stPageLink-NavLink"] p {{ font-size: .85rem; }}
.st-key-nav a:focus-visible, .st-key-methodology a:focus-visible {{ outline: 2px solid #3DD6B5; outline-offset: 2px; }}
.gl-cov {{ font-size: .8rem; color: #9FB3C8; line-height: 1.5; border-top: 1px solid #27405F; padding-top: .7rem; margin-top: .8rem; }}
.gl-cov b {{ color: #E6EDF5; font-weight: 600; }}

/* ---- phones and touch ---- */
@media (max-width: 640px) {{
  [data-testid="stMainBlockContainer"] {{ padding: 1rem 1rem 2.5rem 1rem; }}
  .gl-kpis {{ gap: .6rem; }}
  .gl-kpi {{ padding: .65rem .75rem; }}
  .gl-kpi-value {{ font-size: 1.4rem; }}
  .gl-kpi-label {{ font-size: .72rem; letter-spacing: .04em; }}
  [role="tablist"] {{ -webkit-mask-image: linear-gradient(to right, #000 calc(100% - 28px), transparent); mask-image: linear-gradient(to right, #000 calc(100% - 28px), transparent); }}
}}
@media (pointer: coarse) {{
  [data-testid="stRadio"] label {{ min-height: 44px; align-items: center; }}
  [role="tab"] {{ min-height: 44px; }}
}}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# sidebar
# ---------------------------------------------------------------------------
def render_sidebar(pages: dict[str, "st.Page"]) -> None:
    with st.sidebar:
        st.markdown('<div class="gl-brand"><div class="w">Grid<span>Lens</span> India</div>'
                    '<div class="d">India Power Analytics</div></div>', unsafe_allow_html=True)
        with st.container(key="nav"):
            for _, title, icon, slug in PAGES[:-1]:
                st.page_link(pages[slug], label=title, icon=icon)
        try:
            ember = store.table("ember_monthly")
            dd = store.table("demand_daily")
            e0, e1 = ember["period"].min(), ember["period"].max()
            d0, d1 = dd["date"].min(), dd["date"].max()
            st.markdown(
                f'<div class="gl-cov"><b>Data coverage</b><br>Generation (Ember): {e0:%b %Y} - {e1:%b %Y}<br>'
                f'Demand (daily): {d0:%b %Y} - {d1:%b %Y}<br>CEA snapshot: 26 Oct 2026<br>'
                f'<i>Static files - not a live feed.</i></div>', unsafe_allow_html=True)
        except Exception:  # processed data missing: the page itself explains how to build it
            pass
        with st.container(key="methodology"):
            st.page_link(pages["quality"], label="Data Quality and Methodology", icon=":material/fact_check:")


# ---------------------------------------------------------------------------
# header, sections, cards
# ---------------------------------------------------------------------------
def esc(x) -> str:
    return html.escape(str(x))


def page_header(title: str, description: str, chips: list[tuple[str, str]] | None = None) -> None:
    chips_html = "".join(
        f'<span class="gl-chip{" warn" if k.startswith("!") else ""}"><b>{esc(k.lstrip("!"))}</b> {esc(v)}</span>' for k, v in (chips or []))
    st.markdown(f'<div class="gl-header"><h1 class="gl-title">{esc(title)}</h1>'
                f'<p class="gl-desc">{esc(description)}</p><div class="gl-chips">{chips_html}</div></div>', unsafe_allow_html=True)


def section(title: str, caption: str | None = None) -> None:
    st.markdown(f'<h2 class="gl-section">{esc(title)}</h2>' + (f'<div class="gl-caption">{esc(caption)}</div>' if caption else ""),
                unsafe_allow_html=True)


def note(text: str, kind: str = "") -> None:
    st.markdown(f'<div class="gl-note {kind}">{esc(text)}</div>', unsafe_allow_html=True)


def kpi_cards(cards: list[dict]) -> None:
    """cards: label, value (str), unit, sub (period/definition), delta (str|None), delta_kind pos|neg|neutral, tone"""
    out = ['<div class="gl-kpis">']
    for c in cards:
        delta = ""
        if c.get("delta"):
            delta = f'<div><span class="gl-delta {c.get("delta_kind", "neutral")}">{esc(c["delta"])}</span></div>'
        unit = f'<span class="u">{esc(c["unit"])}</span>' if c.get("unit") else ""
        name = f'{c["label"]}: {c["value"]} {c.get("unit", "")}'.strip()
        out.append(f'<div class="gl-kpi {c.get("tone", "")}" role="group" aria-label="{esc(name)}"><div class="gl-kpi-label">{esc(c["label"])}</div>'
                   f'<div class="gl-kpi-value">{esc(c["value"])}{unit}</div><div class="gl-kpi-sub">{esc(c.get("sub", ""))}</div>{delta}</div>')
    out.append("</div>")
    st.markdown("".join(out), unsafe_allow_html=True)


def observations(items: list[dict]) -> None:
    if not items:
        note("Not enough data in the current selection to compute observations.", "warn")
        return
    cards = "".join(
        f'<div class="gl-obs"><div class="m">{esc(o["metric"])}</div>'
        f'<div class="t">{esc(o["text"])}</div><div class="p">Period: {esc(o["period"])}</div></div>' for o in items)
    st.markdown(f'<div class="gl-obs-grid">{cards}</div>', unsafe_allow_html=True)
    st.caption("Descriptive only: computed from the filtered data, they say what happened, not why.")


def chart_alt(fig) -> str:
    """Text alternative for a Plotly figure: kind, title, series and axis titles."""
    import re
    clean = lambda t: re.sub(r"<[^>]+>", " ", t or "").replace("  ", " ").strip()
    title = clean(getattr(fig.layout.title, "text", ""))
    kinds = sorted({t.type for t in fig.data}) or ["chart"]
    names = [t.name for t in fig.data if getattr(t, "name", None) and getattr(t, "showlegend", True) is not False][:6]
    xt, yt = clean(getattr(fig.layout.xaxis.title, "text", "")), clean(getattr(fig.layout.yaxis.title, "text", ""))
    parts = [f"{'/'.join(kinds)} chart: {title}" if title else f"{'/'.join(kinds)} chart"]
    if names:
        parts.append("Series: " + ", ".join(names))
    if xt or yt:
        parts.append("Axes: " + " by ".join(x for x in (yt, xt) if x))
    return ". ".join(parts)[:480]


def show(fig, key: str | None = None) -> None:
    st.plotly_chart(fig, width="stretch", config=charts.PLOT_CONFIG, key=key, alt=chart_alt(fig))


def download(label: str, df: pd.DataFrame, filename: str, key: str) -> None:
    st.download_button(label, df.to_csv(index=False).encode("utf-8"), file_name=filename, mime="text/csv",
                       key=key, icon=":material/download:", help=f"{len(df):,} rows exactly as filtered on this page")


def no_data(msg: str = "No data for the current selection. Widen the period or pick at least one state.") -> None:
    st.info(msg, icon=":material/filter_alt_off:")


def require_data() -> None:
    if not store.data_ready():
        st.error("Processed data not found. Run `python -m src.pipeline` once to build it (see README).")
        st.stop()


# ---------------------------------------------------------------------------
# number formatting
# ---------------------------------------------------------------------------
def fnum(x: float, dec: int = 1) -> str:
    return "n/a" if x is None or pd.isna(x) else f"{x:,.{dec}f}"


def period_label(a, b) -> str:
    a, b = pd.Timestamp(a), pd.Timestamp(b)
    if (a.year, a.month) == (b.year, b.month):
        return f"{a:%b %Y}"
    return f"{a:%b %Y} - {b:%b %Y}"


def delta_chip(new: float, old: float, ref_label: str, kind: str = "pct", higher_is_good: bool | None = None) -> tuple[str | None, str]:
    """('+5.8% vs Jan-Dec 2023', 'pos') or (None, 'neutral') when no valid comparison."""
    if old is None or new is None or pd.isna(old) or pd.isna(new) or (kind == "pct" and old == 0):
        return None, "neutral"
    d = (new / old - 1) * 100 if kind == "pct" else new - old
    sign = "+" if d > 0 else ""
    txt = f"{sign}{d:.1f}{'%' if kind == 'pct' else ' pp'} vs {ref_label}"
    if abs(d) < 0.05 or higher_is_good is None:
        cls = "neutral"
    else:
        cls = "pos" if (d > 0) == higher_is_good else "neg"
    return txt, cls


def comparison_window(start: pd.Timestamp, end: pd.Timestamp, data_start: pd.Timestamp) -> tuple[pd.Timestamp, pd.Timestamp] | None:
    """Valid comparison period for a monthly selection, or None.
    < 12 months: the same months one year earlier.  Multiple of 12 months: the preceding equal period."""
    n = (end.year - start.year) * 12 + end.month - start.month + 1
    if n < 12:
        a, b = start - pd.DateOffset(years=1), end - pd.DateOffset(years=1)
    elif n % 12 == 0:
        a, b = start - pd.DateOffset(months=n), start - pd.DateOffset(months=1)
    else:
        return None
    return (a, b) if a >= data_start else None


# ---------------------------------------------------------------------------
# sticky filters (survive page navigation)
# ---------------------------------------------------------------------------
def _g(key: str, default):
    return st.session_state.get(f"g_{key}", default)


def wk(name: str) -> str:
    """Widget key for a filter or page-local option.  The key carries a reset epoch: Reset bumps it, so
    every widget remounts with its own default.  Deleting a widget's session key is not enough in the
    browser, which keeps showing the old value while the data already uses the default."""
    epoch = st.session_state.get("reset_epoch", 0)
    return f"w_{name}" if not epoch else f"w_{name}__{epoch}"


def _sync(key: str, wkey: str) -> None:
    st.session_state[f"g_{key}"] = st.session_state[wkey]


def reset_filters() -> None:
    for k in [k for k in st.session_state if k.startswith(("g_", "w_"))]:
        del st.session_state[k]
    st.session_state["reset_epoch"] = st.session_state.get("reset_epoch", 0) + 1


def _as_ts(v):
    try:
        return pd.Timestamp(v)
    except (TypeError, ValueError):
        return None


def f_months(key: str, months: list[pd.Timestamp], default: tuple | None = None, label: str = "Period"):
    default = default or (months[0], months[-1])
    cur = _g(key, default)
    cur = tuple(_as_ts(v) for v in cur) if isinstance(cur, (tuple, list)) and len(cur) == 2 else None
    if not (cur and cur[0] in months and cur[1] in months):
        cur = default
    val = st.select_slider(label, options=months, value=cur, format_func=lambda d: f"{d:%b %Y}", key=wk(key),
                           on_change=_sync, args=(key, wk(key)))
    st.session_state[f"g_{key}"] = val
    return val


def f_dates(key: str, lo: date, hi: date, default: tuple | None = None, label: str = "Date range"):
    default = default or (lo, hi)
    cur = _g(key, default)
    try:  # a stale value of another type (e.g. Timestamps from a different page) falls back to the default
        cur = tuple(_as_ts(v).date() for v in cur)
        ok = len(cur) == 2 and lo <= cur[0] <= hi and lo <= cur[1] <= hi
    except (TypeError, ValueError, AttributeError):
        ok = False
    if not ok:
        cur = default
    val = st.slider(label, min_value=lo, max_value=hi, value=cur, format="DD MMM YYYY", key=wk(key), on_change=_sync, args=(key, wk(key)))
    st.session_state[f"g_{key}"] = val
    return val


def f_select(key: str, label: str, options: list, default=None, format_func=str, **kw):
    cur = _g(key, default if default is not None else options[0])
    if cur not in options:
        cur = default if default in options else options[0]
    val = st.selectbox(label, options, index=options.index(cur), format_func=format_func, key=wk(key),
                       on_change=_sync, args=(key, wk(key)), **kw)
    st.session_state[f"g_{key}"] = val
    return val


def f_radio(key: str, label: str, options: list, default=None, format_func=str, horizontal: bool = True):
    cur = _g(key, default if default is not None else options[0])
    if cur not in options:
        cur = options[0]
    val = st.radio(label, options, index=options.index(cur), format_func=format_func, horizontal=horizontal,
                   key=wk(key), on_change=_sync, args=(key, wk(key)))
    st.session_state[f"g_{key}"] = val
    return val


def f_multi(key: str, label: str, options: list, default: list | None = None, max_selections: int | None = None, format_func=str):
    cur = [v for v in _g(key, default if default is not None else options) if v in options]
    val = st.multiselect(label, options, default=cur, key=wk(key), on_change=_sync, args=(key, wk(key)),
                         max_selections=max_selections, format_func=format_func)
    st.session_state[f"g_{key}"] = val
    return val


SCOPE_LABELS = ("All India", "Selected states")


def f_geo(key: str = "scope", labels=SCOPE_LABELS) -> str:
    """Shared geography radio.  Follow with f_states() on its own row inside the filter container."""
    return f_radio(key, "Geography", list(labels), default=labels[0])


def f_states(scope: str, all_states: list[str], top_default: list[str], labels=SCOPE_LABELS) -> tuple[list[str], bool]:
    """'All India' returns every state/UT; otherwise a multi-select (default: the largest generators)."""
    if scope == labels[0]:
        return all_states, True
    chosen = f_multi("states", "States / UTs", all_states, default=[s for s in top_default if s in all_states])
    return chosen, False


def reset_button(key: str) -> None:
    st.button("Reset", key=f"reset_{key}", on_click=reset_filters, icon=":material/restart_alt:", width="stretch",
              help="Restore the default period, geography and options on every page")
