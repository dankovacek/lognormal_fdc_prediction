"""Annual block bootstrap for skill score uncertainty quantification.

Resamples complete hydrological years (with replacement) within each station
to quantify MLE estimation uncertainty due to finite record length.  This is
Path B uncertainty: how much does the skill score CDF shift if we had drawn
a different set of years for each station?

Entry point: run_skill_bootstrap
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

LOG_MM_TO_UAR = np.log(1e6 / 86400.0)
QUANTILE_PROBS = np.linspace(0.01, 0.99, 99)
BASELINES = [('naive', '_naive'), ('null', '_null')]


# ---------------------------------------------------------------------------
# Grid helpers
# ---------------------------------------------------------------------------

def build_pmf_grid(bin_centers: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (edges, delta_bc) for a uniform log-UAR bin grid.

    edges    : (n_bins + 1,) bin edge positions
    delta_bc : (n_bins,) bin widths
    """
    half = 0.5 * (bin_centers[1] - bin_centers[0])
    edges = np.concatenate([
        [bin_centers[0] - half],
        0.5 * (bin_centers[:-1] + bin_centers[1:]),
        [bin_centers[-1] + half],
    ])
    delta_bc = np.append(np.diff(bin_centers), bin_centers[-1] - bin_centers[-2])
    return edges, delta_bc


# ---------------------------------------------------------------------------
# Vectorised per-station bootstrap
# ---------------------------------------------------------------------------

def bootstrap_replicate_pmfs(
    sdata: np.ndarray,
    B: int,
    rng: np.random.Generator,
    edges: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Resample years and build B lognormal PMFs for one station.

    sdata : (n_yrs, 3) array of [n_pos, sum_logq, sum_logq2] per year
    B     : number of bootstrap replicates

    Returns
    -------
    pmf_b    : (B, n_bins) normalised PMFs
    cdf_boot : (B, n_bins) CDFs
    valid    : (B,) boolean mask — False where n_pos <= 1
    """
    n_yrs = len(sdata)
    idx = rng.integers(0, n_yrs, size=(B, n_yrs))

    n_pos = sdata[idx, 0].sum(axis=1)
    slq   = sdata[idx, 1].sum(axis=1)
    slq2  = sdata[idx, 2].sum(axis=1)

    valid  = n_pos > 1
    mu_b   = np.where(valid, slq  / np.where(valid, n_pos, 1), np.nan)
    var_b  = np.where(valid, slq2 / np.where(valid, n_pos, 1) - mu_b ** 2, np.nan)
    sig_b  = np.sqrt(np.maximum(var_b, 0.0))
    mu_uar = mu_b + LOG_MM_TO_UAR

    cdf_b  = norm.cdf(
        edges[np.newaxis, :],
        loc=mu_uar[:, np.newaxis],
        scale=np.maximum(sig_b[:, np.newaxis], 1e-6),
    )
    probs  = np.diff(cdf_b, axis=1)
    pmf_b  = probs / probs.sum(axis=1, keepdims=True)
    cdf_boot = np.cumsum(pmf_b, axis=1)
    return pmf_b, cdf_boot, valid


def batch_w1(cdf_boot: np.ndarray, cdf_ref: np.ndarray, delta_bc: np.ndarray) -> np.ndarray:
    """Wasserstein-1 distance between each bootstrap CDF and the reference. Returns (B,)."""
    return np.sum(np.abs(cdf_boot - cdf_ref) * delta_bc, axis=1)


def batch_kld(pmf_b: np.ndarray, kde_v: np.ndarray) -> np.ndarray:
    """KL divergence D_KL(ref || boot) for each replicate. Returns (B,)."""
    mask = kde_v > 0
    return np.sum(
        kde_v[mask] * np.log2(kde_v[mask][np.newaxis, :] / np.maximum(pmf_b[:, mask], 1e-30)),
        axis=1,
    )


def batch_rmse(
    cdf_boot: np.ndarray,
    q_ref: np.ndarray,
    bin_centers: np.ndarray,
    chunk: int = 50,
) -> np.ndarray:
    """RMSE on quantile values between each bootstrap CDF and the reference. Returns (B,)."""
    B = len(cdf_boot)
    rmse = np.empty(B)
    for b0 in range(0, B, chunk):
        b1  = min(b0 + chunk, B)
        cb  = cdf_boot[b0:b1]
        ge  = cb[:, np.newaxis, :] >= QUANTILE_PROBS[np.newaxis, :, np.newaxis]
        nc  = ~ge.any(axis=2)
        idx = np.argmax(ge, axis=2)
        idx[nc] = len(bin_centers) - 1
        qb  = bin_centers[idx]
        rmse[b0:b1] = np.sqrt(np.mean((qb - q_ref) ** 2, axis=1))
    return rmse


def station_boot_metric_matrix(
    sdata: np.ndarray,
    kde_v: np.ndarray,
    bin_centers: np.ndarray,
    edges: np.ndarray,
    delta_bc: np.ndarray,
    B: int,
    rng: np.random.Generator,
    min_valid_frac: float = 0.5,
) -> np.ndarray | None:
    """Compute (B, 3) matrix of [w1, kld, rmse] for one station.

    Returns None if fewer than min_valid_frac * B replicates are valid.
    """
    pmf_b, cdf_boot, valid = bootstrap_replicate_pmfs(sdata, B, rng, edges)
    if valid.sum() < B * min_valid_frac:
        return None

    cdf_ref = np.cumsum(kde_v)
    q_ref   = np.interp(QUANTILE_PROBS, cdf_ref, bin_centers)

    w1   = batch_w1(cdf_boot, cdf_ref, delta_bc)
    kld  = batch_kld(pmf_b, kde_v)
    rmse = batch_rmse(cdf_boot, q_ref, bin_centers)
    return np.column_stack([w1, kld, rmse])


def station_skill_scores(
    metric_matrix: np.ndarray,
    baseline_vals: np.ndarray,
    param_vals: np.ndarray,
    skill_eps: float,
    skill_clip: tuple[float, float],
) -> np.ndarray:
    """Mean skill score across metrics for each bootstrap replicate. Returns (B,).

    skill_eps    : minimum headroom threshold (relative to M)
    skill_clip   : (lo, hi) clip range for raw skill values
    """
    headroom = baseline_vals - metric_matrix                          # (B, 3)
    valid    = headroom > metric_matrix * skill_eps
    # Guard the denominator to avoid division by zero in the invalid branch.
    # np.where evaluates both branches, so a near-zero headroom would produce inf
    # even for rows that will be masked out.
    safe_denom = np.where(valid, headroom, 1.0)
    raw = np.where(valid, (baseline_vals - param_vals) / safe_denom, np.nan)
    clipped = np.where(valid, np.clip(raw, *skill_clip), np.nan)

    # Compute nanmean only on rows that have at least one valid metric to avoid
    # the "Mean of empty slice" RuntimeWarning from all-NaN rows.  Those rows
    # arise when the bootstrap MLE beats the baseline on all three metrics in a
    # single replicate — a real outcome, correctly represented as NaN skill.
    out = np.full(len(metric_matrix), np.nan)
    any_valid = valid.any(axis=1)
    if any_valid.any():
        out[any_valid] = np.nanmean(clipped[any_valid], axis=1)
    return out


# ---------------------------------------------------------------------------
# Full bootstrap run
# ---------------------------------------------------------------------------

def run_bootstrap(
    eligible: list[str],
    suff_by_stn: dict[str, np.ndarray],
    kde_ref: dict[str, np.ndarray],
    sk_base: pd.DataFrame,
    metrics: list[str],
    bin_centers: np.ndarray,
    B: int,
    seed: int,
    skill_eps: float = 0.02,
    skill_clip: tuple[float, float] = (-1.9, 2.2),
) -> tuple[dict[str, list[np.ndarray]], list[str]]:
    """Bootstrap skill scores for all eligible stations.

    Returns
    -------
    rep_skills    : {baseline_key: list of (B,) skill arrays, one per station}
    stations_used : station IDs that contributed a result
    """
    edges, delta_bc = build_pmf_grid(bin_centers)
    rng = np.random.default_rng(seed)
    rep_skills: dict[str, list[np.ndarray]] = {bkey: [] for bkey, _ in BASELINES}
    stations_used: list[str] = []

    for stn_id in eligible:
        if stn_id not in kde_ref:
            continue
        metric_mat = station_boot_metric_matrix(
            suff_by_stn[stn_id], kde_ref[stn_id], bin_centers, edges, delta_bc, B, rng,
        )
        if metric_mat is None:
            continue
        for bkey, bsuffix in BASELINES:
            b_vals = sk_base.loc[stn_id, [f'{m}{bsuffix}' for m in metrics]].values.astype(float)
            p_vals = sk_base.loc[stn_id, [f'{m}_pred'     for m in metrics]].values.astype(float)
            rep_skills[bkey].append(
                station_skill_scores(metric_mat, b_vals, p_vals, skill_eps, skill_clip)
            )
        stations_used.append(stn_id)

    return rep_skills, stations_used


# ---------------------------------------------------------------------------
# CDF envelope and summary tables
# ---------------------------------------------------------------------------

def build_cdf_envelope(
    rep_skills: dict[str, list[np.ndarray]],
    skill_clip: tuple[float, float],
    B: int,
    stations_used: list[str],
    n_grid: int = 400,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build per-replicate summary table, pooled CDF 95% CI envelope, and per-station means.

    Returns
    -------
    skill_boot_df    : columns [baseline, boot_idx, pct_0_to_1, pct_half_to_1]
    cdf_envelope_df  : columns [baseline, x, ci_lo, ci_hi]
    station_skill_df : columns [baseline, station_id, boot_skill_mean]
    """
    xg = np.linspace(*skill_clip, n_grid)
    boot_rows: list[dict] = []
    cdf_rows:  list[dict] = []
    stn_rows:  list[dict] = []

    for bkey in [b for b, _ in BASELINES]:
        mat     = np.stack(rep_skills[bkey], axis=1)   # (B, n_stns)
        cdf_all = np.empty((B, n_grid))

        for b in range(B):
            pool = mat[b, ~np.isnan(mat[b])]
            if len(pool) == 0:
                cdf_all[b] = np.nan
                boot_rows.append({'baseline': bkey, 'boot_idx': b,
                                  'pct_0_to_1': np.nan, 'pct_half_to_1': np.nan})
                continue
            pool_s    = np.sort(pool)
            pool_ecdf = np.arange(1, len(pool_s) + 1) / len(pool_s)
            cdf_all[b] = np.interp(xg, pool_s, pool_ecdf, left=0.0, right=1.0)
            boot_rows.append({
                'baseline':      bkey,
                'boot_idx':      b,
                'pct_0_to_1':    float(((pool > 0) & (pool <= 1)).mean() * 100),
                'pct_half_to_1': float(((pool >= 0.5) & (pool <= 1)).mean() * 100),
            })

        ci_lo = np.nanpercentile(cdf_all, 2.5,  axis=0)
        ci_hi = np.nanpercentile(cdf_all, 97.5, axis=0)
        for xi, x in enumerate(xg):
            cdf_rows.append({'baseline': bkey, 'x': float(x),
                             'ci_lo': float(ci_lo[xi]), 'ci_hi': float(ci_hi[xi])})

        mean_skill = np.nanmean(mat, axis=0)  # (n_stns,)
        for stn_id, sk_mean in zip(stations_used, mean_skill):
            stn_rows.append({
                'baseline':        bkey,
                'station_id':      stn_id,
                'boot_skill_mean': float(sk_mean),
            })

    return pd.DataFrame(boot_rows), pd.DataFrame(cdf_rows), pd.DataFrame(stn_rows)


# ---------------------------------------------------------------------------
# Top-level entry point
# ---------------------------------------------------------------------------

def run_skill_bootstrap(
    sk_base: pd.DataFrame,
    kde_pmf: dict[str, pd.DataFrame],
    bin_centers: np.ndarray,
    metrics: list[str],
    boot_cache: Path,
    cdf_cache: Path,
    station_cache: Path,
    B: int = 500,
    seed: int = 42,
    min_years: int = 10,
    skill_eps: float = 0.02,
    skill_clip: tuple[float, float] = (-1.9, 2.2),
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run or load the annual block bootstrap for skill score uncertainty.

    Loads existing cache if all three output files exist; otherwise runs the full
    bootstrap and writes the results to parquet.

    Parameters
    ----------
    sk_base        : station-indexed DataFrame with MLE, PARAM, and baseline scores
    kde_pmf        : {region: DataFrame} of adaptive-KDE PMFs (bins x stations)
    bin_centers    : log-UAR bin centre grid
    metrics        : list of metric column names, e.g. ['w1', 'kld', 'rmse']
    boot_cache     : output path for per-replicate summary table
    cdf_cache      : output path for CDF envelope table
    station_cache  : output path for per-station bootstrap mean skill table
    B              : number of bootstrap replicates
    seed           : RNG seed
    min_years      : minimum complete years required for a station to be included
    skill_eps      : minimum headroom threshold (relative to MLE score)
    skill_clip     : clip range for raw skill values

    Returns
    -------
    skill_boot_df    : per-replicate pooled percentages
    cdf_envelope_df  : CDF envelope (ci_lo, ci_hi at each grid point)
    station_skill_df : per-station bootstrap mean skill [baseline, station_id, boot_skill_mean]
    """
    from src.annual_flow_cache import build_cache

    if boot_cache.exists() and cdf_cache.exists() and station_cache.exists():
        print(f'Loading bootstrap cache ({B} replicates)')
        return (
            pd.read_parquet(boot_cache),
            pd.read_parquet(cdf_cache),
            pd.read_parquet(station_cache),
        )

    suff_all = build_cache()

    n_yrs_per_stn = suff_all.groupby('station_id').size()
    eligible = sorted(
        set(n_yrs_per_stn[n_yrs_per_stn >= min_years].index) & set(sk_base.index)
    )
    print(f'Eligible stations (n_hyd >= {min_years} and in metrics): {len(eligible)}')

    kde_ref = {stn: df[stn].values.astype(np.float64)
               for df in kde_pmf.values() for stn in df.columns}

    suff_by_stn = {
        stn: grp[['n_pos', 'sum_logq', 'sum_logq2']].values.astype(np.float64)
        for stn, grp in suff_all.groupby('station_id')
    }

    rep_skills, stations_used = run_bootstrap(
        eligible, suff_by_stn, kde_ref, sk_base, metrics,
        bin_centers, B, seed, skill_eps, skill_clip,
    )
    print(f'Bootstrapped {len(stations_used)} stations')

    skill_boot_df, cdf_envelope_df, station_skill_df = build_cdf_envelope(
        rep_skills, skill_clip, B, stations_used,
    )

    boot_cache.parent.mkdir(parents=True, exist_ok=True)
    skill_boot_df.to_parquet(boot_cache,      index=False)
    cdf_envelope_df.to_parquet(cdf_cache,     index=False)
    station_skill_df.to_parquet(station_cache, index=False)
    print(f'Saved: {boot_cache.name}  ({len(skill_boot_df)} rows)')
    print(f'Saved: {cdf_cache.name}  ({len(cdf_envelope_df)} rows)')
    print(f'Saved: {station_cache.name}  ({len(station_skill_df)} rows)')

    return skill_boot_df, cdf_envelope_df, station_skill_df


# ---------------------------------------------------------------------------
# Skill pivot and mean helpers (used by notebook)
# ---------------------------------------------------------------------------

def build_skill_pivot(
    metrics_df: pd.DataFrame,
    metrics: list[str],
) -> pd.DataFrame:
    """Join MLE, PARAM, naive, and null scores into a wide station-indexed table.

    Returns a DataFrame indexed by gauge_id with columns:
      {m} (MLE), {m}_pred (PARAM), {m}_naive, {m}_null, region
    Rows with any missing value are dropped.
    """
    sk_mle   = metrics_df[metrics_df['method'] == 'mle'   ].set_index('gauge_id')[metrics + ['region']]
    sk_pred  = metrics_df[metrics_df['method'] == 'direct' ].set_index('gauge_id')[metrics]
    sk_naive = metrics_df[metrics_df['method'] == 'naive'  ].set_index('gauge_id')[metrics]
    sk_null  = metrics_df[metrics_df['method'] == 'null'   ].set_index('gauge_id')[metrics]
    return (
        sk_mle
        .join(sk_pred.add_suffix('_pred'))
        .join(sk_naive.add_suffix('_naive'))
        .join(sk_null.add_suffix('_null'))
        .dropna()
    )


def compute_skill_means(
    sk_base: pd.DataFrame,
    metrics: list[str],
    skill_eps: float = 0.02,
    skill_clip: tuple[float, float] = (-1.9, 2.2),
) -> dict[str, pd.Series]:
    """Mean skill score across metrics per station for each baseline.

    Skill = (B - P) / (B - M), averaged across metrics after clipping.
    Stations where headroom < M * skill_eps are excluded per metric.

    Returns dict mapping baseline key ('naive', 'null') -> Series indexed by gauge_id.
    """
    result: dict[str, pd.Series] = {}
    for bkey, bsuffix in BASELINES:
        cols = []
        for m in metrics:
            B     = sk_base[f'{m}{bsuffix}']
            M     = sk_base[m]
            P     = sk_base[f'{m}_pred']
            hroom = B - M
            s     = (B - P).div(hroom).where(hroom > M * skill_eps).clip(*skill_clip)
            cols.append(s)
        result[bkey] = pd.concat(cols, axis=1).mean(axis=1)
    return result
