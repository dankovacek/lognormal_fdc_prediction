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


# ---------------------------------------------------------------------------
# LN PMF reconstruction (all methods)
# ---------------------------------------------------------------------------

def get_ln_pmf(
    row: pd.Series,
    method: str,
    bin_centers: np.ndarray,
    naive_map: dict[str, list[str]],
    null_regional_params: dict[str, tuple[float, float]],
    null_global_params: tuple[float, float],
    common: pd.DataFrame,
) -> np.ndarray | None:
    """Build a log-normal PMF on the log-UAR bin grid for one station and method.

    Returns None when required columns are absent or parameters are invalid.
    """
    da     = row['drainage_area_km2']
    p_zero = row['zero_flow_frac']

    if method == 'mle':
        mu_mm, sigma = row['log_q_mean'], row['log_q_std']
    elif method == 'direct':
        if 'log_q_mean_pred' not in row.index:
            return None
        mu_mm, sigma = row['log_q_mean_pred'], row['log_q_std_pred']
    elif method == 'mom':
        if 'q_mean_pred' not in row.index:
            return None
        mu_mm, sigma = mom_params(row['q_mean_pred'], row['q_std_pred'])
    elif method == 'naive':
        stn_id     = row.name
        neighbours = naive_map.get(stn_id, [])
        if not neighbours:
            return None
        nn_rows = common.loc[[n for n in neighbours if n in common.index]]
        if nn_rows.empty:
            return None
        mu_mm, sigma = mom_params(nn_rows['q_mean'].mean(), nn_rows['q_std'].mean())
    elif method == 'null':
        region = row['region']
        if region not in null_regional_params:
            return None
        mu_mm, sigma = null_regional_params[region]
    elif method == 'null_global':
        mu_mm, sigma = null_global_params
    else:
        return None

    if not (np.isfinite(mu_mm) and np.isfinite(sigma) and sigma > 0):
        return None

    mu_uar = mu_mm_to_uar(mu_mm, da)
    return lognormal_pmf(mu_uar, sigma, p_zero, bin_centers)


# ---------------------------------------------------------------------------
# Headroom tables
# ---------------------------------------------------------------------------

def build_headroom_tables(
    metrics_df: pd.DataFrame,
    metrics: list[str],
    baselines: list[tuple[str, str]],
) -> dict[str, pd.DataFrame]:
    """Build per-baseline headroom tables from a long-format metrics DataFrame.

    For each baseline, computes log2(baseline / MLE) and raw ratio per station.

    Returns dict mapping baseline key to DataFrame with columns:
      region, {m}_log2ratio, {m}_ratio, {m}_mle  for each metric m.
    """
    mle_scores = (
        metrics_df[metrics_df['method'] == 'mle']
        .set_index('gauge_id')[metrics + ['region']]
    )
    tables: dict[str, pd.DataFrame] = {}
    for bkey, _blabel in baselines:
        base = (
            metrics_df[metrics_df['method'] == bkey]
            .set_index('gauge_id')[metrics]
        )
        jn = mle_scores.join(base, rsuffix='_base').dropna()
        d: dict = {'region': jn['region']}
        for m in metrics:
            ratio        = jn[f'{m}_base'] / jn[m]
            d[f'{m}_log2ratio'] = np.log2(ratio.clip(lower=1e-9))
            d[f'{m}_ratio']     = ratio
            d[f'{m}_mle']       = jn[m]
        tables[bkey] = pd.DataFrame(d)
    return tables


# ---------------------------------------------------------------------------
# Performance metric computation
# ---------------------------------------------------------------------------

def compute_performance_metrics(
    kde_pmf: dict[str, pd.DataFrame],
    common: pd.DataFrame,
    get_ln_pmf_fn,
    bin_centers: np.ndarray,
    methods: list[str],
    mixture_delta: float,
) -> pd.DataFrame:
    """Compute W1, KLD, NAE, RMSE, NSE for every station, region, and method.

    Parameters
    ----------
    kde_pmf       : region -> DataFrame of reference KDE PMFs (bins x stations)
    common        : station-indexed DataFrame with model features and predictions
    get_ln_pmf_fn : callable(row, method) -> ndarray | None
    bin_centers   : 1-D log-UAR bin centres
    methods       : list of method keys to evaluate
    mixture_delta : KL budget passed to adjust_pmf_mixture

    Returns
    -------
    DataFrame with columns: gauge_id, region, method, w1, kld, nae, rmse, nse
    """
    from src.utils import adjust_pmf_mixture

    records: list[dict] = []
    n_matched = 0
    n_dropped = 0

    for region, kde_df in kde_pmf.items():
        region_stations = common[common['region'] == region]
        matched = region_stations.index.intersection(kde_df.columns.astype(str))
        dropped = len(region_stations) - len(matched)
        n_matched += len(matched)
        n_dropped += dropped
        if dropped:
            print(f'[{region}] {dropped} stations not in KDE PMF (dropped)')
        print(f'    [{region}] {len(matched)} stations matched')

        for gauge_id in matched:
            ref_pmf = kde_df[gauge_id].values.astype(float)
            row = region_stations.loc[gauge_id]

            for method in methods:
                ln_pmf = get_ln_pmf_fn(row, method)
                if ln_pmf is not None:
                    ln_pmf = adjust_pmf_mixture(ln_pmf, delta=mixture_delta)
                if ln_pmf is None:
                    continue
                records.append({
                    'gauge_id': gauge_id,
                    'region':   region,
                    'method':   method,
                    'w1':       compute_w1(ln_pmf, ref_pmf, bin_centers),
                    'kld':      compute_kld(ref_pmf, ln_pmf),
                    'nae':      compute_nae(ln_pmf, ref_pmf, bin_centers),
                    'rmse':     compute_rmse(ln_pmf, ref_pmf, bin_centers),
                    'nse':      compute_nse(ln_pmf, ref_pmf, bin_centers),
                })

    print(f'\nMatched: {n_matched}, dropped: {n_dropped}, metric rows: {len(records)}')
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Headroom scatter-plot bounds
# ---------------------------------------------------------------------------

def prepare_headroom_scatter_bounds(
    gap_tables: dict[str, pd.DataFrame],
    metrics: list[str],
    percentile_lo: float = 0.01,
    percentile_hi: float = 0.99,
    log_padding: float = 0.07,
) -> tuple[dict, dict, tuple]:
    """Compute axis bounds for headroom scatter panels from pre-built gap tables.

    Parameters
    ----------
    gap_tables    : output of build_headroom_tables
    metrics       : list of metric keys (e.g. ['w1', 'kld', 'rmse'])
    percentile_lo : lower clip percentile for axis bound
    percentile_hi : upper clip percentile for axis bound
    log_padding   : fractional log10 padding added to each side

    Returns
    -------
    mle_scatter_bounds   : dict metric -> (lo, hi) for the MLE score axis
    ratio_scatter_bounds : dict metric -> (lo, hi) for the ratio axis
    gap_cdf_xrange       : (lo, hi) for the CDF x-axis (2nd-98th pct of log2 ratios)
    """
    all_log2_ratios = np.concatenate([
        gap_tables[k][[f'{m}_log2ratio' for m in metrics]].values.ravel()
        for k in gap_tables
    ])
    all_log2_ratios = all_log2_ratios[np.isfinite(all_log2_ratios)]
    gap_cdf_xrange = (float(np.percentile(all_log2_ratios, 2)),
                      float(np.percentile(all_log2_ratios, 98)))

    mle_scatter_bounds:   dict[str, tuple] = {}
    ratio_scatter_bounds: dict[str, tuple] = {}

    for m in metrics:
        mv = pd.concat([gap_tables[k][f'{m}_mle']   for k in gap_tables]).dropna()
        rv = pd.concat([gap_tables[k][f'{m}_ratio'] for k in gap_tables]).dropna()
        mv, rv = mv[mv > 0], rv[rv > 0]
        mle_scatter_bounds[m] = (
            10 ** (np.log10(float(mv.quantile(percentile_lo))) - log_padding),
            10 ** (np.log10(float(mv.quantile(percentile_hi))) + log_padding),
        )
        ratio_scatter_bounds[m] = (
            10 ** (np.log10(float(rv.quantile(percentile_lo))) - log_padding),
            10 ** (np.log10(float(rv.quantile(percentile_hi))) + log_padding),
        )

    return mle_scatter_bounds, ratio_scatter_bounds, gap_cdf_xrange


# ---------------------------------------------------------------------------
# Win-rate / fail-rate table
# ---------------------------------------------------------------------------

def compute_win_rate_table(
    scatter_dfs: dict[str, pd.DataFrame],
    baseline_suffix: str,
    methods: list[str],
    metrics: list[str],
    regions: list[str],
    threshold: float = 0.01,
) -> pd.DataFrame:
    """Fraction of stations where method score exceeds baseline by > threshold.

    Lower metric values are better, so a 'failure' means the method score is
    more than (1 + threshold) times the baseline score.

    Parameters
    ----------
    scatter_dfs      : dict method -> DataFrame with method cols and baseline cols
    baseline_suffix  : column suffix for the baseline (e.g. '_naive' or '_null')
    methods          : method keys to include as rows
    metrics          : metric keys to evaluate
    regions          : region list; 'total' row spans all regions
    threshold        : fractional exceedance defining a failure

    Returns
    -------
    DataFrame indexed by (region, method) with one column per metric.
    """
    records: list[dict] = []
    for region in list(regions) + ['total']:
        for method in methods:
            df = scatter_dfs[method]
            subset = df if region == 'total' else df[df['region'] == region]
            if subset.empty:
                continue
            rec: dict = {'region': region, 'method': method}
            for metric in metrics:
                baseline_col = f'{metric}{baseline_suffix}'
                rec[metric] = (
                    subset[metric] > subset[baseline_col] * (1 + threshold)
                ).sum() / len(subset)
            records.append(rec)
    return pd.DataFrame(records).set_index(['region', 'method']).round(2)
