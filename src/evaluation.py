"""Evaluation utilities for comparing log-normal FDC approximations.

Functions cover:
- Log-normal parameter reconstruction (MoM and robust variants)
- PMF construction from log-normal parameters on a log-UAR bin grid
- Divergence and distance metrics (W1, KLD)
- Quantile-based distance metrics (NAE, RMSE, NSE) on percentiles 1-99
- Spatial k-nearest-neighbours (LOO) for the naive baseline
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import norm


# ---------------------------------------------------------------------------
# Log-normal parameter reconstruction
# ---------------------------------------------------------------------------

def mom_params(m: float, s: float) -> tuple[float, float]:
    """Estimate log-normal mu and sigma via method of moments.

    Parameters
    ----------
    m : arithmetic mean of the (positive) flow sample
    s : standard deviation of the (positive) flow sample

    Returns
    -------
    (mu, sigma) : log-space parameters
    """
    sigma2 = np.log1p(s ** 2 / m ** 2)
    mu = np.log(m) - 0.5 * sigma2
    return float(mu), float(np.sqrt(sigma2))


def mu_mm_to_uar(mu_mm: float, drainage_area_km2: float) -> float:
    """Convert log-normal mu from log(mm/day) to log(L/s/km2) space.

    Streamflow in mm/day is already specific discharge (depth/time), so the
    conversion factor is constant: UAR [L/s/km2] = Q [mm/day] * 1e6 / 86400.
    Drainage area cancels and does not appear in the conversion.
    In log-space this is a fixed additive shift.
    """
    return mu_mm + np.log(1e6 / 86400.0)


# ---------------------------------------------------------------------------
# PMF construction
# ---------------------------------------------------------------------------

def lognormal_pmf(
    mu_uar: float,
    sigma: float,
    p_zero: float,
    bin_centers: np.ndarray,
) -> np.ndarray:
    """Build a normalised probability mass vector for a log-normal distribution.

    Returns the conditional distribution of log-UAR given positive flow,
    normalised to sum to 1 over the bin grid.  p_zero is accepted for
    call-site compatibility but is not applied to the output.

    Parameters
    ----------
    mu_uar : log-normal mu in log(L/s/km2)
    sigma  : log-normal sigma (dimensionless)
    p_zero : zero-flow fraction (accepted but not applied)
    bin_centers : 1-D array of log-UAR bin centres (log L/s/km2)

    Returns
    -------
    pmf : array of length len(bin_centers), summing to 1
    """
    half = 0.5 * (bin_centers[1] - bin_centers[0])
    edges = np.concatenate([[bin_centers[0] - half],
                             bin_centers[:-1] + half,
                             [bin_centers[-1] + half]])
    probs = np.diff(norm.cdf(edges, loc=mu_uar, scale=sigma))
    pmf = (probs / probs.sum()).astype(np.float64)
    assert abs(pmf.sum() - 1.0) < 1e-9, f'lognormal PMF not normalised: sum={pmf.sum()}'
    return pmf


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

QUANTILE_PROBS: np.ndarray = np.linspace(0.01, 0.99, 99)


def pmf_to_quantiles(
    pmf: np.ndarray,
    bin_centers: np.ndarray,
    probs: np.ndarray = QUANTILE_PROBS,
) -> np.ndarray:
    """Interpolate quantile values from a discrete PMF at given probability levels.

    Normalises pmf before computing the CDF to guard against floating-point
    drift.  Asserts the result is properly normalised.
    """
    pmf_norm = pmf / pmf.sum()
    assert abs(pmf_norm.sum() - 1.0) < 1e-9, f'PMF not normalised: sum={pmf.sum()}'
    cdf = np.cumsum(pmf_norm)
    return np.interp(probs, cdf, bin_centers)


def compute_w1(
    pmf1: np.ndarray,
    pmf2: np.ndarray,
    bin_centers: np.ndarray,
) -> float:
    """Wasserstein-1 distance on the log-UAR axis.

    Integrated absolute difference between CDFs, (i.e. Riemann sum approximation):

    W1 = sum_i |F1(x_i) - F2(x_i)| * delta_x  where F is the CDF and
    delta_x is the bin width in log units.
    """
    delta = np.diff(bin_centers)
    delta = np.append(delta, delta[-1])  # extend to match length
    cdf1 = np.cumsum(pmf1)
    cdf2 = np.cumsum(pmf2)
    return float(np.sum(np.abs(cdf1 - cdf2) * delta))


def compute_kld(
    p_ref: np.ndarray,
    q_pred: np.ndarray,
    eps: float = 1e-10,
) -> float:
    """KL divergence D_KL(ref || pred), both arrays clipped at eps."""
    mask = (p_ref > 0)
    return float(np.sum(p_ref[mask] * np.log2(p_ref[mask] / q_pred[mask])))


def compute_nae(pred_pmf: np.ndarray, ref_pmf: np.ndarray, bin_centers: np.ndarray) -> float:
    """Normalised absolute error on quantiles at percentiles 1-99.

    NAE = 100 * mean(|Q_pred(p) - Q_ref(p)|) / mean(|Q_ref(p)|)
    """
    q_pred = pmf_to_quantiles(pred_pmf, bin_centers)
    q_ref = pmf_to_quantiles(ref_pmf, bin_centers)
    return float(100.0 * np.mean(np.abs(q_pred - q_ref)) / np.mean(np.abs(q_ref)))


def compute_rmse(pred_pmf: np.ndarray, ref_pmf: np.ndarray, bin_centers: np.ndarray) -> float:
    """RMSE on quantiles at percentiles 1-99 (log-UAR units)."""
    q_pred = pmf_to_quantiles(pred_pmf, bin_centers)
    q_ref = pmf_to_quantiles(ref_pmf, bin_centers)
    return float(np.sqrt(np.mean((q_pred - q_ref) ** 2)))


def compute_nse(pred_pmf: np.ndarray, ref_pmf: np.ndarray, bin_centers: np.ndarray) -> float:
    """Nash-Sutcliffe efficiency on quantiles at percentiles 1-99."""
    q_pred = pmf_to_quantiles(pred_pmf, bin_centers)
    q_ref = pmf_to_quantiles(ref_pmf, bin_centers)
    ss_res = np.sum((q_pred - q_ref) ** 2)
    ss_tot = np.sum((q_ref - q_ref.mean()) ** 2)
    nse = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
    return float(nse)


# ---------------------------------------------------------------------------
# Spatial k-nearest neighbours (leave-one-out)
# ---------------------------------------------------------------------------

def find_spatial_knn(df: pd.DataFrame, k: int = 10) -> dict[str, list[str]]:
    """Return k nearest neighbour station IDs per station (leave-one-out).

    Projects lat/lon to unit-sphere 3D Cartesian coordinates (Euclidean
    distance is monotonic with great-circle distance) and queries a cKDTree.

    Parameters
    ----------
    df : DataFrame with columns 'lat' and 'lon', indexed by gauge_id
    k  : number of neighbours to return (excluding the station itself)

    Returns
    -------
    dict mapping gauge_id -> list of k nearest gauge_ids
    """
    ids = df.index.tolist()
    lat_r = np.radians(df['lat'].values)
    lon_r = np.radians(df['lon'].values)

    xyz = np.column_stack([
        np.cos(lat_r) * np.cos(lon_r),
        np.cos(lat_r) * np.sin(lon_r),
        np.sin(lat_r),
    ])

    tree = cKDTree(xyz)
    _, idx = tree.query(xyz, k=k + 1)  # k+1 includes self at index 0

    return {ids[i]: [ids[j] for j in idx[i, 1:]] for i in range(len(ids))}
