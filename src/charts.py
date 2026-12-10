"""Plotly figure builders with one shared theme.  Every builder takes data frames (already
filtered by the page) and returns a go.Figure with a title, axis labels with units and
hover tooltips that include units."""
from __future__ import annotations

import textwrap

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import plotly.express as px

from . import config as C

FONT = "Inter, -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"

_template = go.layout.Template()
_template.layout = go.Layout(
    font=dict(family=FONT, size=12, color=C.TEXT),
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    colorway=C.CATEGORICAL,
    title=dict(font=dict(size=15, color=C.TEXT, family=FONT), x=0, xanchor="left", y=.97, yanchor="top", pad=dict(t=8, l=6)),
    margin=dict(l=8, r=8, t=56, b=8),
    xaxis=dict(gridcolor="#EDF1F6", linecolor=C.BORDER, zeroline=False, ticks="outside", tickcolor=C.BORDER,
               title=dict(font=dict(size=11, color=C.TEXT_2)), tickfont=dict(size=12, color=C.TEXT_2), automargin=True),
    yaxis=dict(gridcolor="#EDF1F6", linecolor="rgba(0,0,0,0)", zeroline=False, automargin=True,
               title=dict(font=dict(size=12, color=C.TEXT_2)), tickfont=dict(size=12, color=C.TEXT_2)),
    legend=dict(orientation="h", yanchor="top", y=-0.12, xanchor="left", x=0, font=dict(size=12), bgcolor="rgba(0,0,0,0)", title=dict(text="")),
    hoverlabel=dict(bgcolor="white", bordercolor=C.BORDER, font=dict(family=FONT, size=12, color=C.TEXT)),
    hovermode="x unified",
)
pio.templates["gridlens"] = _template
pio.templates.default = "gridlens"

PLOT_CONFIG = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"],
               "toImageButtonOptions": {"format": "png", "scale": 2}}


def wrap_title(title: str, width: int = 44) -> str:
    """Plotly never wraps titles, so a long one is clipped by narrow charts and phones.  Wrap the main
    line (not an explicit <br> subtitle) at `width` characters."""
    head, *rest = title.split("<br>")
    head = "<br>".join(textwrap.wrap(head, width=width, break_long_words=False)) or head
    return "<br>".join([head, *rest])


def finish(fig: go.Figure, title: str, xtitle: str | None = None, ytitle: str | None = None,
           height: int = 360, legend: bool = True, hovermode: str | None = None) -> go.Figure:
    title = wrap_title(title)
    top = 36 + 22 * (title.count("<br>") + 1)
    fig.update_layout(title_text=title, height=height, showlegend=legend, margin=dict(l=8, r=12, t=top, b=78 if legend else 34))
    if xtitle is not None:
        fig.update_xaxes(title_text=xtitle)
    if ytitle is not None:
        fig.update_yaxes(title_text=ytitle)
    if hovermode:
        fig.update_layout(hovermode=hovermode)
    return fig


def _ordered(df: pd.DataFrame, x: str) -> pd.DataFrame:
    """Sort by x only when x has a natural order (numbers, dates).  Labels such as month names keep the
    caller's order; sorting them would put April before January."""
    if pd.api.types.is_numeric_dtype(df[x]) or pd.api.types.is_datetime64_any_dtype(df[x]):
        return df.sort_values(x)
    return df


def empty_figure(message: str = "No data for the current selection", height: int = 300) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(text=message, showarrow=False, font=dict(size=14, color=C.TEXT_2), xref="paper", yref="paper", x=.5, y=.5)
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    fig.update_layout(height=height)
    return fig


def _hover(unit: str, fmt: str = ",.1f", name: bool = True) -> str:
    return ("%{fullData.name}: " if name else "") + "%{y:" + fmt + "} " + unit + "<extra></extra>"


# ---------------------------------------------------------------------------
# time series
# ---------------------------------------------------------------------------
def line_chart(df: pd.DataFrame, x: str, series: dict[str, str], title: str, ytitle: str, unit: str,
               colors: dict[str, str] | None = None, rolling: int | None = None, fmt: str = ",.1f",
               height: int = 360, rolling_label: str = "rolling mean", mode: str = "lines",
               gaps: bool = True, dashes: dict[str, str] | None = None) -> go.Figure:
    """series = {legend label: column}. Optional rolling mean overlay (min_periods = window)."""
    fig = go.Figure()
    if df.empty or not any(c in df and df[c].notna().any() for c in series.values()):
        return empty_figure(height=height)
    d = _ordered(df, x)
    for i, (label, col) in enumerate(series.items()):
        colr = (colors or {}).get(label, C.CATEGORICAL[i % len(C.CATEGORICAL)])
        dash = (dashes or {}).get(label, "solid")
        fig.add_scatter(x=d[x], y=d[col], name=label, mode=mode, line=dict(color=colr, width=1.0 if rolling else 2.2, dash=dash),
                        opacity=.45 if rolling else 1, hovertemplate=_hover(unit, fmt), connectgaps=not gaps,
                        showlegend=not rolling, legendgroup=label)
        if rolling:
            r = d[col].rolling(rolling, min_periods=rolling).mean()
            # legend shows the plain series name (the subtitle says bold = rolling mean); the hover still says which line it is
            fig.add_scatter(x=d[x], y=r, name=label, mode="lines", legendgroup=label, line=dict(color=colr, width=2.6, dash=dash),
                            hovertemplate="%{fullData.name} (" + f"{rolling}-{rolling_label}" + "): %{y:" + fmt + "} " + unit + "<extra></extra>")
    if not (pd.api.types.is_numeric_dtype(d[x]) or pd.api.types.is_datetime64_any_dtype(d[x])):
        fig.update_xaxes(type="category", categoryorder="array", categoryarray=list(d[x].drop_duplicates()))
    if rolling:
        title += f"<br><span style='font-size:12px;font-weight:400;color:{C.TEXT_2}'>thin line = raw values, bold line = {rolling}-{rolling_label}</span>"
    return finish(fig, title, "", ytitle, height)


def multi_line(df: pd.DataFrame, x: str, y: str, group: str, title: str, ytitle: str, unit: str,
               colors: dict[str, str] | None = None, fmt: str = ",.1f", height: int = 380) -> go.Figure:
    if df.empty or df[y].dropna().empty:
        return empty_figure(height=height)
    fig = go.Figure()
    for i, (g, d) in enumerate(df.sort_values(x).groupby(group, sort=False)):
        fig.add_scatter(x=d[x], y=d[y], name=str(g), mode="lines", connectgaps=False,
                        line=dict(color=(colors or {}).get(g, C.CATEGORICAL[i % len(C.CATEGORICAL)]), width=2),
                        hovertemplate=_hover(unit, fmt))
    return finish(fig, title, "", ytitle, height)


def stacked_area(df: pd.DataFrame, x: str, cols: list[str], labels: dict[str, str], colors: dict[str, str], title: str,
                 ytitle: str, unit: str, share: bool = False, height: int = 380, fmt: str = ",.0f") -> go.Figure:
    if df.empty:
        return empty_figure(height=height)
    d = df.sort_values(x)
    fig = go.Figure()
    for c in cols:
        if c not in d or d[c].dropna().empty:
            continue
        fig.add_scatter(x=d[x], y=d[c], name=labels.get(c, c), mode="lines", stackgroup="one",
                        groupnorm="percent" if share else None, line=dict(width=.6, color="white"),
                        fillcolor=colors.get(c), hovertemplate=_hover("%" if share else unit, ".1f" if share else fmt))
    return finish(fig, title, "", "Share (%)" if share else ytitle, height)


def stacked_bar(df: pd.DataFrame, x: str, cols: list[str], labels: dict[str, str], colors: dict[str, str], title: str,
                ytitle: str, unit: str, share: bool = False, height: int = 360, fmt: str = ",.0f") -> go.Figure:
    if df.empty:
        return empty_figure(height=height)
    d = df.copy()
    if share:
        tot = d[cols].sum(axis=1)
        d[cols] = d[cols].div(tot.where(tot != 0), axis=0) * 100
    fig = go.Figure()
    for c in cols:
        fig.add_bar(x=d[x].astype(str), y=d[c], name=labels.get(c, c), marker_color=colors.get(c),
                    hovertemplate=_hover("%" if share else unit, ".1f" if share else fmt))
    fig.update_layout(barmode="stack")
    return finish(fig, title, "", "Share (%)" if share else ytitle, height)


# ---------------------------------------------------------------------------
# rankings & comparisons
# ---------------------------------------------------------------------------
def _ramp(colorscale, value: float, lo: float, hi: float) -> str:
    """Hex colour on a 2-stop [[0, c0], [1, c1]] ramp for value in [lo, hi]; grey when missing."""
    if value is None or pd.isna(value) or hi == lo:
        return C.NEUTRAL
    t = min(1.0, max(0.0, (value - lo) / (hi - lo)))
    (_, c0), (_, c1) = colorscale[0], colorscale[-1]
    a, b = [int(c0.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4)], [int(c1.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4)]
    return "#" + "".join(f"{round(x + (y - x) * t):02X}" for x, y in zip(a, b))


def rank_bar(df: pd.DataFrame, cat: str, val: str, title: str, xtitle: str, unit: str, top: int = 15,
             color: str | None = None, color_col: str | None = None, colorscale: str | list | None = None,
             color_title: str = "", fmt: str = ",.1f", height: int | None = None, ascending: bool = False,
             hover_extra: dict[str, str] | None = None) -> go.Figure:
    d = df.dropna(subset=[val])
    if d.empty:
        return empty_figure(height=height or 300)
    d = d.sort_values(val, ascending=ascending).head(top).sort_values(val, ascending=True)
    marker = dict(color=color or C.DEEP_BLUE)
    if color_col and color_col in d:
        # explicit per-bar colours from the ramp: Plotly.js logs "Invalid color specifier" warnings for a numeric
        # colour array on bars, and the value is already in the hover, so a colour bar adds nothing
        marker = dict(color=[_ramp(colorscale, v, 0, 100 if "pct" in color_col or "share" in color_col else d[color_col].max()) for v in d[color_col]])
        if color_title:
            title += f"<br><span style='font-size:12px;font-weight:400;color:{C.TEXT_2}'>{color_title}</span>"
    custom = [d[c] for c in (hover_extra or {})]
    extra = "".join(f"<br>{lab}: %{{customdata[{i}]:,.1f}}" for i, lab in enumerate((hover_extra or {}).values()))
    fig = go.Figure(go.Bar(y=d[cat], x=d[val], orientation="h", marker=marker,
                           customdata=np.column_stack(custom).tolist() if custom else None,
                           hovertemplate="%{y}: %{x:" + fmt + "} " + unit + extra + "<extra></extra>"))
    fig.update_layout(hovermode="closest")
    fig.update_yaxes(tickfont=dict(size=11, color=C.TEXT), gridcolor="rgba(0,0,0,0)")
    return finish(fig, title, xtitle, "", height or max(260, 26 * len(d) + 90), legend=False, hovermode="closest")


def grouped_bar(df: pd.DataFrame, x: str, series: dict[str, str], title: str, ytitle: str, unit: str,
                colors: dict[str, str] | None = None, fmt: str = ",.1f", height: int = 340, signed: bool = False) -> go.Figure:
    if df.empty:
        return empty_figure(height=height)
    fig = go.Figure()
    for i, (lab, col) in enumerate(series.items()):
        y = df[col]
        marker = dict(color=(colors or {}).get(lab, C.CATEGORICAL[i % 8]))
        if signed:
            marker = dict(color=[C.TEAL if v >= 0 else C.DANGER for v in y.fillna(0)])
        fig.add_bar(x=df[x].astype(str), y=y, name=lab, marker=marker, hovertemplate=_hover(unit, fmt))
    fig.update_layout(barmode="group")
    return finish(fig, title, "", ytitle, height, legend=len(series) > 1)


def heatmap(pv: pd.DataFrame, title: str, ctitle: str, unit: str, colorscale=C.SEQ_NAVY, fmt: str = ",.1f", height: int | None = None,
            zmin=None, zmax=None, zmid=None, text: bool = True) -> go.Figure:
    if pv.empty or pv.dropna(how="all").empty:
        return empty_figure(height=height or 300)
    z = pv.to_numpy(dtype=float)
    fig = go.Figure(go.Heatmap(
        z=z, x=[str(c) for c in pv.columns], y=list(pv.index), colorscale=colorscale, zmin=zmin, zmax=zmax, zmid=zmid,
        colorbar=dict(title=dict(text=ctitle, font=dict(size=11)), thickness=10), xgap=1, ygap=1,
        text=np.where(np.isnan(z), "", np.char.mod("%" + fmt.replace(",", "").replace("f", "") + "f", np.nan_to_num(z))) if text else None,
        texttemplate="%{text}" if text else None, textfont=dict(size=10),
        hovertemplate="%{y} - %{x}<br>%{z:" + fmt + "} " + unit + "<extra></extra>"))
    fig.update_yaxes(autorange="reversed", tickfont=dict(size=11, color=C.TEXT))
    fig.update_xaxes(type="category")
    fig.update_layout(hovermode="closest")
    return finish(fig, title, "", "", height or max(300, 22 * len(pv) + 110), legend=False, hovermode="closest")


def scatter(df: pd.DataFrame, x: str, y: str, title: str, xtitle: str, ytitle: str, label: str | None = None,
            size: str | None = None, color: str | None = None, color_map: dict[str, str] | None = None,
            logx: bool = False, logy: bool = False, trend: bool = False, height: int = 400,
            hover: dict[str, str] | None = None, opacity: float = .8, size_max: int = 28) -> go.Figure:
    d = df.dropna(subset=[x, y])
    if d.empty:
        return empty_figure(height=height)
    hover = hover or {}
    kw = dict(x=x, y=y, color=color, color_discrete_map=color_map, size=size, size_max=size_max, opacity=opacity,
              hover_name=label, hover_data={c: ":,.2f" for c in hover} | {x: ":,.2f", y: ":,.2f"} if hover else None,
              labels={x: xtitle, y: ytitle, **hover})
    fig = px.scatter(d, **{k: v for k, v in kw.items() if v is not None})
    fig.update_traces(marker=dict(line=dict(width=.5, color="white")))
    fig.update_layout(legend_title_text="")
    if trend and len(d) > 3:
        xs, ys = (np.log10(d[x]) if logx else d[x]), (np.log10(d[y]) if logy else d[y])
        ok = np.isfinite(xs) & np.isfinite(ys)
        if ok.sum() > 3:
            b, a = np.polyfit(xs[ok], ys[ok], 1)
            xx = np.linspace(xs[ok].min(), xs[ok].max(), 50)
            yy = a + b * xx
            fig.add_scatter(x=10 ** xx if logx else xx, y=10 ** yy if logy else yy, mode="lines", name="Linear fit",
                            line=dict(color=C.DANGER, width=1.6, dash="dash"), hoverinfo="skip")
    if logx:
        fig.update_xaxes(type="log")
    if logy:
        fig.update_yaxes(type="log")
    fig.update_layout(hovermode="closest")
    return finish(fig, title, xtitle, ytitle, height, legend=color is not None or trend, hovermode="closest")


def box(df: pd.DataFrame, x: str, y: str, title: str, xtitle: str, ytitle: str, unit: str, color: str = C.DEEP_BLUE,
        height: int = 340, order: list | None = None) -> go.Figure:
    d = df.dropna(subset=[y])
    if d.empty:
        return empty_figure(height=height)
    fig = px.box(d, x=x, y=y, color_discrete_sequence=[color], category_orders={x: order} if order else None, points="outliers")
    fig.update_traces(hovertemplate="%{x}<br>%{y:,.1f} " + unit + "<extra></extra>", marker=dict(size=3, opacity=.5), line=dict(width=1.2))
    fig.update_layout(hovermode="closest")
    return finish(fig, title, xtitle, ytitle, height, legend=False, hovermode="closest")


def histogram(df: pd.DataFrame, x: str, title: str, xtitle: str, unit: str, color: str = C.DEMAND, nbins: int = 50,
              height: int = 320, logx: bool = False) -> go.Figure:
    d = df.dropna(subset=[x])
    if d.empty:
        return empty_figure(height=height)
    fig = go.Figure(go.Histogram(x=d[x], nbinsx=nbins, marker=dict(color=color, line=dict(width=.4, color="white")),
                                 hovertemplate="%{x} " + unit + ": %{y} days<extra></extra>"))
    if logx:
        fig.update_xaxes(type="log")
    fig.update_layout(hovermode="closest")
    return finish(fig, title, xtitle, "Number of observations", height, legend=False, hovermode="closest")


def small_multiples(df: pd.DataFrame, x: str, y: str, facet: str, title: str, ytitle: str, unit: str, cols: int = 4,
                    color: str = C.DEEP_BLUE, fmt: str = ",.1f", height_per_row: int = 190) -> go.Figure:
    d = df.dropna(subset=[y])
    if d.empty:
        return empty_figure()
    n = d[facet].nunique()
    rows = int(np.ceil(n / cols))
    fig = px.line(d.sort_values(x), x=x, y=y, facet_col=facet, facet_col_wrap=cols, facet_row_spacing=.12, facet_col_spacing=.05,
                  color_discrete_sequence=[color])
    fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1], font=dict(size=11, color=C.TEXT)))
    fig.update_traces(hovertemplate="%{x|%b %Y}: %{y:" + fmt + "} " + unit + "<extra></extra>", line=dict(width=1.8))
    fig.update_yaxes(matches=None, showticklabels=True, title_text="", tickfont=dict(size=9))
    fig.update_xaxes(title_text="", tickfont=dict(size=9))
    fig.update_layout(hovermode="closest")
    return finish(fig, title, None, None, max(300, rows * height_per_row + 70), legend=False, hovermode="closest")


def dual_axis(df: pd.DataFrame, x: str, left: tuple[str, str, str], right: tuple[str, str, str], title: str,
              height: int = 360, rolling: int | None = None) -> go.Figure:
    """left/right = (column, axis title, colour)."""
    if df.empty:
        return empty_figure(height=height)
    d = df.sort_values(x)
    fig = go.Figure()
    for (col, name, colr), axis in ((left, "y"), (right, "y2")):
        y = d[col].rolling(rolling, min_periods=max(2, rolling // 2)).mean() if rolling else d[col]
        fig.add_scatter(x=d[x], y=y, name=name + (f" ({rolling}-day mean)" if rolling else ""), yaxis=axis,
                        line=dict(color=colr, width=1.8), connectgaps=False,
                        hovertemplate="%{fullData.name}: %{y:,.1f}<extra></extra>")
    fig.update_layout(yaxis=dict(title=dict(text=left[1])), yaxis2=dict(title=dict(text=right[1]), overlaying="y", side="right", automargin=True,
                                                                       showgrid=False, tickfont=dict(size=11, color=C.TEXT_2)))
    return finish(fig, title, "", None, height)


def timeline(df: pd.DataFrame, label: str, start: str, end: str, color: str, title: str, height: int = 320) -> go.Figure:
    fig = px.timeline(df, x_start=start, x_end=end, y=label, color=color, labels={color: ""},
                      color_discrete_map={"Primary": C.DEEP_BLUE, "Supplementary": C.TEAL, "Snapshot": C.WARNING, "Comparison only": C.NEUTRAL})
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(hovermode="closest")
    return finish(fig, title, "", "", height, legend=True, hovermode="closest")


def add_vline(fig: go.Figure, x, text: str, color: str = C.WARNING) -> go.Figure:
    fig.add_shape(type="line", x0=x, x1=x, y0=0, y1=1, yref="paper", line=dict(color=color, width=1.3, dash="dot"))
    fig.add_annotation(x=x, y=1, yref="paper", text=text, showarrow=False, yanchor="bottom", font=dict(size=10, color=color))
    return fig
