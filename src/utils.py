from pathlib import Path

from bokeh.io import export_png
from bokeh.models import Plot
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]

# CSS font stack: Latin Modern Roman (TeX default) with serif fallbacks
_ACADEMIC_FONT = "Latin Modern Roman, Palatino Linotype, Palatino, Georgia, serif"
_ACADEMIC_FONT = "EB Garamond, Palatino Linotype, Palatino, Georgia, serif"


def apply_tufte_style(fig: Plot, font: str = _ACADEMIC_FONT) -> None:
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
    # increase axis label font size
    fig.axis.axis_label_text_font_size = '13pt'
    # increase axis tick label font size
    fig.axis.major_label_text_font_size = '13pt'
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
    # hide the toolbar
    export_png(layout, filename=out_path)
    print(f'Saved: {out_path}')
    return out_path


def D_bits_Q_to_Qlam(Q, lam):
    """Exact D_bits(Q || Q_lam) for Q_lam = (1-lam)Q + lam U."""
    Q = np.asarray(Q, dtype=float)
    Q = np.clip(Q / Q.sum(), 1e-300, 1.0)
    N = Q.size
    U = 1.0 / N
    Qlam = (1.0 - lam) * Q + lam * U
    return np.sum(Q * (np.log2(Q) - np.log2(Qlam)))


def compute_optimal_delta_limited_lambda(Q, delta, maxit=100, tol=1e-6):
    """
    Largest λ ∈ [0,1] such that D_bits(Q || Q_λ) ≤ δ (exact, monotone bisection).
    """
    lo, hi = 0.0, 1.0
    if D_bits_Q_to_Qlam(Q, hi) <= delta:
        return hi
    for _ in range(maxit):
        mid = 0.5 * (lo + hi)
        if D_bits_Q_to_Qlam(Q, mid) <= delta:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return lo


def mix_with_uniform(Q: np.ndarray, lam: float) -> np.ndarray:
    """Shrink Q toward uniform with weight λ.  
    Applies a Dirichlet (uniform) prior to the distribution.
    lam = lambda = strength of belief in the prior
    """
    U = np.ones_like(Q) / len(Q)
    return (1.0 - lam) * Q + lam * U


def _compute_adjusted_distribution_with_mixed_uniform(pmf, delta=0.1):
    """
    Compute a mixture Q_mixed = (1 - alpha) * Q_kde + alpha * Q_uniform
    The mixture is limited by delta, the maximum allowed perturbation between
    Q_mixture and the original Q.
    Given delta, we can compute the largest allowable lambda,
    which represents the most noise added without overly influencing Q.
    """
    lam_exact = compute_optimal_delta_limited_lambda(pmf, delta=delta)
    pmf_mixed = mix_with_uniform(pmf, lam_exact)
    # pdf_mixed = pmf_mixed / self.log_w
    assert np.isclose(np.sum(pmf_mixed), 1.0), f'Mixed PMF does not sum to 1: {np.sum(pmf_mixed)}'
    pmf_mixed /= pmf_mixed.sum()

    # pdf_check = np.trapezoid(pdf_mixed, x=self.log_x)
    # pdf_mixed /= pdf_check

    return pmf_mixed