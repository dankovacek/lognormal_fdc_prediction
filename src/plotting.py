"""Bokeh visualisation helpers for performance analysis."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from bokeh.io import export_png
from bokeh.models import (
    BasicTicker,
    ColorBar,
    ColumnDataSource,
    CustomJSTickFormatter,
    Label,
    LinearColorMapper,
    Plot,
    Range1d,
)
from bokeh.palettes import Viridis256
from bokeh.plotting import figure
from bokeh.transform import transform as bk_transform
from scipy.stats import kendalltau

REPO_ROOT = Path(__file__).resolve().parents[1]

# Academic serif font stack used for all exported figures
ACADEMIC_FONT = "EB Garamond, Palatino Linotype, Palatino, Georgia, serif"


# ---------------------------------------------------------------------------
# Style and export helpers
# ---------------------------------------------------------------------------

def apply_tufte_style(
    fig: Plot,
    font: str = ACADEMIC_FONT,
    major_label_font_size: str = '13pt',
    axis_label_font_size: str = '13pt',
    title_font_size: str = '16pt',
) -> None:
    """Apply Tufte-inspired minimal style and academic serif font to a Bokeh figure."""
    fig.background_fill_color = None
    fig.border_fill_color = None
    fig.outline_line_color = None

    fig.grid.grid_line_color = '#DDDDDD'
    fig.grid.grid_line_alpha = 0.6
    fig.grid.grid_line_width = 0.5

    fig.axis.axis_line_color = '#333333'
    fig.axis.minor_tick_line_color = None
    fig.axis.major_tick_line_color = '#333333'
    fig.axis.major_tick_out = 4
    fig.axis.major_tick_in = 0
    fig.axis.axis_label_text_font_size = axis_label_font_size
    fig.axis.major_label_text_font_size = major_label_font_size
    fig.title.text_font_size = title_font_size
    fig.axis.axis_label_text_font = font
    fig.axis.axis_label_text_font_style = 'normal'
    fig.axis.major_label_text_font = font
    fig.title.text_font = font
    fig.title.text_font_style = 'normal'


def save_figure(layout, figure_name: str, tufte: bool = True) -> Path:
    """Save a Bokeh layout as PNG to docs/images/<figure_name>.png."""
    if tufte:
        for obj in layout.references():
            if isinstance(obj, Plot):
                apply_tufte_style(obj)
    out_path = REPO_ROOT / 'docs' / 'images' / f'{figure_name}.png'
    out_path.parent.mkdir(parents=True, exist_ok=True)
    export_png(layout, filename=out_path)
    print(f'Saved: {out_path}')
    return out_path




def metric_cdf_panel(
    df: pd.DataFrame,
    region: str,
    metric: str,
    x_label: str,
    method_styles: dict,
    method_labels: dict,
    x_log: bool = False,
    x_range: tuple[float, float] | None = None,
    show_legend: bool = True,
    show_y: bool = True,
    show_x: bool = True,
) -> figure:
    """CDF panel for one metric and region, coloured by method.

    Draws a grey band spanning MLE (best) to null model (worst) as context,
    then overlays CDF lines and median markers for each non-null method.
    """
    if metric == 'nse':
        x_label = ' (1 - NSE)'
    n_stns = len(set(df['gauge_id']))
    p = figure(
        frame_width=280, height=270,
        x_axis_type='log' if x_log else 'linear',
        title='',
        x_axis_label=x_label,
        y_axis_label=f'{region.upper()}: (N={n_stns}) \n Cumulative probability',
        x_range=x_range,
    )

    null_key = 'null_global' if df['region'].nunique() > 1 else 'null'
    mle_raw  = df.loc[df['method'] == 'mle',      metric].dropna()
    null_raw = df.loc[df['method'] == null_key,   metric].dropna()
    if not mle_raw.empty and not null_raw.empty:
        mv = (1 - mle_raw  if metric == 'nse' else mle_raw).sort_values().values
        nv = (1 - null_raw if metric == 'nse' else null_raw).sort_values().values
        mc = np.arange(1, len(mv) + 1) / len(mv)
        nc = np.arange(1, len(nv) + 1) / len(nv)
        pos = np.concatenate([mv[mv > 0], nv[nv > 0]])
        if pos.size > 0:
            xlo, xhi = float(pos.min()), float(pos.max())
            xg = (np.logspace(np.log10(xlo), np.log10(xhi), 500) if x_log
                  else np.linspace(xlo, xhi, 500))
            ym = np.interp(xg, mv, mc, left=0.0, right=1.0)
            yn = np.interp(xg, nv, nc, left=0.0, right=1.0)
            p.varea(x=xg, y1=yn, y2=ym, fill_color='#B3B3B3', alpha=0.7,
                    legend_label='MLE-NAIVE range')

    if metric == 'nse':
        p.varea(x=[1, 10], y1=0, y2=1, fill_color='#F5B7B1', alpha=0.4,
                legend_label='NSE <= 0')

    for method, style in method_styles.items():
        if method in {'mle'} | NULL_METHODS:
            continue
        vals = df.loc[df['method'] == method, metric].dropna()
        if vals.empty:
            continue
        vals = 1 - vals if metric == 'nse' else vals
        vals = vals.sort_values()
        cdf    = np.arange(1, len(vals) + 1) / len(vals)
        median = vals.median()
        lbl    = f'{method_labels[method]} (med={median:.2f})'
        p.line(vals.values, cdf, color=style['color'], line_dash=style['line_dash'],
               line_width=style['line_width'], legend_label=lbl)
        p.line([median, median], [0, 1], color=style['color'], line_dash='dashed',
               line_width=2.5, legend_label=lbl)

    p.legend.location = 'top_left'
    p.legend.click_policy = 'hide'
    p.legend.background_fill_alpha = 0.2
    if not show_y:
        p.yaxis.visible = False
        p.legend.visible = False
    if not show_x:
        p.xaxis.visible = False
    if not show_legend:
        p.legend.visible = False
    return p


# ---------------------------------------------------------------------------
# Headroom hexbin scatter
# ---------------------------------------------------------------------------

def headroom_hexbin_panel(
    gap_df: pd.DataFrame,
    metric: str,
    mle_bounds: tuple[float, float],
    ratio_bounds: tuple[float, float],
    title: str = '',
    x_label: str = '',
    y_label: str = '',
) -> figure:
    """Hexbin density (log10 space): MLE score (x) vs baseline/MLE ratio (y).

    White trend line shows binned median ratio, revealing whether harder
    stations have more or less headroom above the baseline.
    """
    xlo, xhi = mle_bounds
    ylo, yhi = ratio_bounds
    sub = gap_df[[f'{metric}_mle', f'{metric}_ratio']].dropna()
    sub = sub[(sub[f'{metric}_mle'] > 0) & (sub[f'{metric}_ratio'] > 0)]

    lx = np.log10(sub[f'{metric}_mle'].values)
    ly = np.log10(sub[f'{metric}_ratio'].values)
    lxlo, lxhi = np.log10(xlo), np.log10(xhi)
    lylo, lyhi = np.log10(ylo), np.log10(yhi)

    fmt = CustomJSTickFormatter(code="""
        var v = Math.pow(10, tick);
        if (v >= 10) return v.toFixed(0);
        if (v >= 1)  return v.toPrecision(2);
        return v.toExponential(0);
    """)

    p = figure(
        frame_width=210, height=210,
        title=title,
        x_axis_label=x_label,
        y_axis_label=y_label,
        x_range=Range1d(lxlo, lxhi),
        y_range=Range1d(lylo, lyhi),
        toolbar_location=None,
    )
    p.xaxis.formatter = fmt
    p.yaxis.formatter = fmt
    p.line([lxlo, lxhi], [0, 0], color='#cc3333', line_dash='dashed', line_width=1.5, alpha=0.85)
    p.hexbin(lx, ly, size=0.12, palette=Viridis256[::-1], line_color=None)

    edges = np.linspace(lxlo, lxhi, 21)
    bx, by = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (lx >= lo) & (lx < hi)
        if mask.sum() >= 8:
            bx.append(0.5 * (lo + hi))
            by.append(float(np.median(ly[mask])))
    if len(bx) > 2:
        p.line(bx, by, color='white', line_width=2.0, alpha=0.85)
    return p


# ---------------------------------------------------------------------------
# Skill score CDF panel
# ---------------------------------------------------------------------------

def skill_cdf_panel(
    skill_df: pd.DataFrame,
    n_hyd: pd.Series,
    baseline_name: str,
    title: str,
    region_colors: dict[str, str],
    regions: list[str],
    skill_clip: tuple[float, float] = (-1.9, 2.2),
    show_y: bool = True,
    cdf_envelope: pd.DataFrame | None = None,
    boot_ci_pos: float | None = None,
    boot_ci_half: float | None = None,
) -> figure:
    """CDF of skill scores with Path A CI annotations and optional Path B bootstrap envelope.

    Prints Path A (complete-year block count) CI statistics to stdout.
    skill_df must have columns 'skill' and 'region', indexed by gauge_id.
    cdf_envelope (optional): DataFrame with columns x, ci_lo, ci_hi on the P(S <= x) scale.
    boot_ci_pos / boot_ci_half: Path B bootstrap std of replicate percentages (optional).
    """
    sk_ny    = skill_df.join(n_hyd.rename('n_hyd_years'), how='left')
    n_eff    = sk_ny['n_hyd_years'].sum()
    pct_pos  = 100 * ((skill_df['skill'] > 0)   & (skill_df['skill'] <= 1)).mean()
    pct_half = 100 * ((skill_df['skill'] >= 0.5) & (skill_df['skill'] <= 1)).mean()
    z        = 1.96
    ci_pos_a  = z * np.sqrt((pct_pos  / 100) * (1 - pct_pos  / 100) / n_eff) * 100
    ci_half_a = z * np.sqrt((pct_half / 100) * (1 - pct_half / 100) / n_eff) * 100
    print(f'N_eff={n_eff:.0f}  0<S<=1: {pct_pos:.1f}% (Path A \u00b1{ci_pos_a:.1f}pp'
          + (f', Path B \u00b1{boot_ci_pos:.1f}pp' if boot_ci_pos is not None else ')')
          + f'  0.5<=S<=1: {pct_half:.1f}%')

    path_b_pos  = f'  B:\u00b1{boot_ci_pos:.1f}'  if boot_ci_pos  is not None else ''
    path_b_half = f'  B:\u00b1{boot_ci_half:.1f}' if boot_ci_half is not None else ''
    x_label       = f'S = ({baseline_name} \u2212 PARAM) / ({baseline_name} \u2212 MLE)'
    x_label_right = skill_clip[1] - 0.05

    p = figure(
        frame_width=320, height=300,
        title=title,
        x_axis_label=x_label,
        y_axis_label='P(S \u2265 s)' if show_y else '',
        x_range=Range1d(*skill_clip),
        toolbar_location=None,
    )
    p.line([0, 0], [0, 1], color='#666666', line_dash='dashed', line_width=1.2, alpha=0.8)
    p.line([1, 1], [0, 1], color='#666666', line_dash='dashed', line_width=1.2, alpha=0.8)

    for region in regions:
        vals = skill_df.loc[skill_df['region'] == region, 'skill'].sort_values().values
        if len(vals) < 5:
            continue
        cdf = np.arange(1, len(vals) + 1) / len(vals)
        p.line(vals, cdf, color=region_colors[region], line_width=2, alpha=0.85,
               legend_label=region)

    # Path B: bootstrap CDF envelope drawn before pooled line so line sits on top.
    # Envelope is stored as P(S <= x); chart shows P(S >= x), so we flip the band.
    if cdf_envelope is not None:
        env     = cdf_envelope.sort_values('x')
        surv_lo = 1 - env['ci_hi'].values
        surv_hi = 1 - env['ci_lo'].values
        p.varea(x=env['x'].values, y1=surv_lo, y2=surv_hi,
                fill_color='black', alpha=0.10, legend_label='boot 95% CI')

    pool     = skill_df['skill'].sort_values().values
    pool_cdf = np.arange(1, len(pool) + 1) / len(pool)
    p.line(pool, pool_cdf, color='black', line_dash='dashed', line_width=2.5, alpha=0.9,
           legend_label='pooled')

    if not show_y:
        p.yaxis.visible = False
    p.legend.location = 'top_left'
    p.legend.background_fill_alpha = 0.15
    p.legend.label_text_font_size = '8pt'

    null_colour = '#B9B9B9'
    p.varea(x=[skill_clip[0], 0], y1=0, y2=1, fill_color=null_colour, alpha=0.4)
    p.varea(x=[1, skill_clip[1]], y1=0, y2=1, fill_color=null_colour, alpha=0.4)

    p.add_layout(Label(
        x=x_label_right, y=0.13,
        text=f'0<S\u22641: {pct_pos:.0f}%  [A:\u00b1{ci_pos_a:.1f}{path_b_pos} pp]',
        text_align='right', text_baseline='middle',
        text_font_size='11px', text_color='#333333',
    ))
    p.add_layout(Label(
        x=x_label_right, y=0.05,
        text=f'0.5\u2264S\u22641: {pct_half:.0f}%  [A:\u00b1{ci_half_a:.1f}{path_b_half} pp]',
        text_align='right', text_baseline='middle',
        text_font_size='11px', text_color='#333333',
    ))
    return p


# ---------------------------------------------------------------------------
# Method vs naive scatter
# ---------------------------------------------------------------------------

def method_vs_naive_scatter(
    df: pd.DataFrame,
    metric: str,
    method: str,
    bounds: tuple[float, float],
    region_colors: dict[str, str],
    title: str = '',
    x_label: str = '',
    y_label: str = '',
    show_legend: bool = False,
) -> figure:
    """Scatter of method metric (y) vs naive metric (x), coloured by region."""
    lo, hi = bounds
    p = figure(
        frame_width=180, height=200,
        x_axis_type='log',
        y_axis_type='log',
        x_range=Range1d(lo, hi),
        y_range=Range1d(lo, hi),
        title=title,
        x_axis_label=x_label,
        y_axis_label=y_label,
    )
    p.line([lo, hi], [lo, hi], color='#555555', line_dash='dashed', line_width=1, alpha=0.6)
    for region, color in region_colors.items():
        sub = df[df['region'] == region]
        if sub.empty:
            continue
        p.scatter(sub[f'{metric}_naive'].values, sub[metric].values,
                  color=color, alpha=0.35, size=4, legend_label=region)
    p.legend.visible = show_legend
    if show_legend:
        p.legend.location = 'top_left'
        p.legend.background_fill_alpha = 0.6
        p.legend.label_text_font_size = '8pt'
    return p


# ---------------------------------------------------------------------------
# Kendall tau heatmap
# ---------------------------------------------------------------------------

N_TAU_PAL  = 256
TAU_PALETTE = [
    f'#{r:02x}00{b:02x}'
    for r, b in zip(
        np.linspace(27, 255, N_TAU_PAL).astype(int),
        np.linspace(69, 255, N_TAU_PAL).astype(int),
    )
]


def pairwise_kendall_tau(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Lower-triangular pairwise Kendall tau matrix; diagonal = 1."""
    n   = len(cols)
    mat = np.ones((n, n))
    for i in range(n):
        for j in range(i):
            x = df[cols[i]].dropna()
            y = df[cols[j]].reindex(x.index).dropna()
            x = x.reindex(y.index)
            if len(x) < 4:
                mat[i, j] = mat[j, i] = np.nan
                continue
            tau, _ = kendalltau(x.values, y.values)
            mat[i, j] = mat[j, i] = float(tau)
    return pd.DataFrame(mat, index=cols, columns=cols)


def tau_heatmap(
    tau_df: pd.DataFrame,
    labels: list[str],
    title: str = '',
    frame_size: int = 150,
    show_colorbar: bool = False,
) -> figure:
    """Lower-triangular Kendall tau heatmap with adaptive text colour."""
    mapper = LinearColorMapper(palette=TAU_PALETTE, low=0.0, high=1.0, nan_color='#eeeeee')

    xs, ys, vals, txts, txt_colors = [], [], [], [], []
    for i, rl in enumerate(labels):
        for j, cl in enumerate(labels):
            if j >= i:
                continue
            v = float(tau_df.loc[rl, cl])
            xs.append(cl)
            ys.append(rl)
            vals.append(v)
            txts.append(f'{v:.2f}' if np.isfinite(v) else '')
            txt_colors.append('#1a1a1a' if np.isfinite(v) and v > 0.6 else '#f0f0f0')

    src = ColumnDataSource({'x': xs, 'y': ys, 'tau': vals, 'text': txts, 'txt_color': txt_colors})
    p = figure(
        frame_width=frame_size, frame_height=frame_size,
        x_range=labels,
        y_range=list(reversed(labels)),
        title=title,
        toolbar_location=None,
    )
    p.rect(x='x', y='y', width=1, height=1, source=src,
           fill_color=bk_transform('tau', mapper), line_color='white', line_width=0.5)
    p.text(x='x', y='y', text='text', source=src,
           text_align='center', text_baseline='middle',
           text_font_size='8px', text_color='txt_color')
    p.axis.major_label_text_font_size = '8px'
    p.axis.major_tick_line_color      = None
    p.axis.minor_tick_line_color      = None
    p.grid.grid_line_color            = None
    p.outline_line_color              = '#cccccc'
    if show_colorbar:
        cb = ColorBar(
            color_mapper=mapper, ticker=BasicTicker(desired_num_ticks=6),
            label_standoff=6, border_line_color=None, location=(0, 0),
            width=10, title='Kendall \u03c4',
        )
        p.add_layout(cb, 'right')
    return p
