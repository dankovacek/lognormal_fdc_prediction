import re

import numpy as np



def D_bits_Q_to_Qlam(Q, lam):
    """Exact D_bits(Q || Q_lam) for Q_lam = (1-lam)Q + lam U."""
    Q = np.asarray(Q, dtype=float)
    Q = np.clip(Q / Q.sum(), 1e-300, 1.0)
    N = Q.size
    U = 1.0 / N
    Qlam = (1.0 - lam) * Q + lam * U
    return np.sum(Q * (np.log2(Q) - np.log2(Qlam)))


def compute_optimal_delta_limited_lambda(Q, delta, maxit=100, tol=1e-6):
    """Largest lam in [0, 1] such that D_bits(Q || Q_lam) <= delta, via monotone bisection."""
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
    """Shrink Q toward uniform with mixture weight lam."""
    U = np.ones_like(Q) / len(Q)
    return (1.0 - lam) * Q + lam * U


def adjust_pmf_mixture(pmf, delta=0.1):
    """Mix pmf with uniform noise up to the KL budget delta (bits).

    Computes Q_mixed = (1 - lam) * pmf + lam * Uniform, where lam is the
    largest value that keeps D_KL(pmf || Q_mixed) <= delta.
    """
    lam_exact = compute_optimal_delta_limited_lambda(pmf, delta=delta)
    pmf_mixed = mix_with_uniform(pmf, lam_exact)
    assert np.isclose(np.sum(pmf_mixed), 1.0), f'Mixed PMF does not sum to 1: {np.sum(pmf_mixed)}'
    pmf_mixed /= pmf_mixed.sum()
    return pmf_mixed


def shade_latex_columns(
    latex: str,
    n_index: int,
    start: int,
    stride: int,
    count: int,
    color: str = 'gray!15',
) -> str:
    """Inject columncolor into selected columns of a LaTeX tabular spec.

    Parameters
    ----------
    n_index : number of index (row-label) columns
    start   : first data column to shade (0-based from first data column)
    stride  : shade every Nth data column
    count   : total number of data columns
    """
    match = re.search(r'\\begin\{tabular\}\{([^}]+)\}', latex)
    if not match:
        return latex
    cols  = list(match.group(1))
    shade = f'>{{\\columncolor{{{color}}}}}'
    for i in range(start, count, stride):
        pos = n_index + i
        if pos < len(cols):
            cols[pos] = shade + cols[pos]
    new_spec = ''.join(cols)
    return latex.replace(match.group(0), f'\\begin{{tabular}}{{{new_spec}}}')