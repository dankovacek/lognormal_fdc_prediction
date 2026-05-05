"""Preprocessing: timeseries loading, year filtering, log-normal parameter estimation.

For each Caravan station the pipeline:
1. Loads the daily streamflow timeseries (CSV, with NetCDF fallback).
2. Filters to complete calendar years (each month has >= MIN_DAYS_PER_MONTH days).
3. Computes log-normal parameters from positive-flow days.

Results are cached as a single parquet file so subsequent notebook runs
skip the per-station I/O loop.
"""

from __future__ import annotations

import concurrent.futures
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Timeseries loading (CSV with NetCDF fallback)
# Adapted from example_scripts/preprocess_baseline_pmfs.py
# ---------------------------------------------------------------------------

def load_timeseries(stn: str, region: str, caravan_root: Path) -> pd.DataFrame | None:
    """Load daily streamflow for one Caravan station.

    Tries the CSV path first; falls back to NetCDF for regions where only
    NetCDF files are available (e.g. camelscl, camelsaus, lamah).

    Returns a DataFrame indexed by date with at least a 'streamflow' column
    (mm/day), or None if the station file cannot be found.
    """
    ts_root = caravan_root / 'timeseries' / 'csv'
    csv_path = ts_root / region / f'{stn}.csv'
    if csv_path.exists():
        try:
            return pd.read_csv(csv_path, parse_dates=['date'], index_col='date')
        except Exception as exc:
            print(f'ERROR reading CSV for {stn}: {exc}', flush=True)
            return None

    # NetCDF fallback
    nc_root = caravan_root.parent / 'Caravan-nc' / 'timeseries' / 'netcdf'
    nc_path = nc_root / region / f'{stn}.nc'
    if nc_path.exists():
        try:
            import xarray as xr
            ds = xr.open_dataset(nc_path)
            df = ds['streamflow'].to_series().to_frame(name='streamflow')
            df.index.name = 'date'
            return df
        except Exception as exc:
            print(f'ERROR reading NetCDF for {stn}: {exc}', flush=True)
            return None

    print(f'WARNING: no timeseries file found for {stn} ({region})', flush=True)
    return None


# ---------------------------------------------------------------------------
# Complete-year filtering
# ---------------------------------------------------------------------------

def filter_complete_years(df: pd.DataFrame, min_days_per_month: int = 20) -> pd.DataFrame:
    """Return rows belonging to complete calendar years only.

    A year is complete when every month has at least min_days_per_month
    valid (non-NaN) streamflow values. Uses calendar years (Jan-Dec)
    to allow consistent treatment across all hemispheres.
    """
    q = df['streamflow']
    monthly_counts = q.resample('MS').count()
    complete_years = (
        monthly_counts.ge(min_days_per_month)
        .groupby(pd.Grouper(freq='YE-DEC'))
        .sum()
        .eq(12)
    )
    good_years = complete_years[complete_years].index.year
    mask = df.index.year.isin(good_years)
    return df.loc[mask].copy()


# ---------------------------------------------------------------------------
# Log-normal parameter estimation
# ---------------------------------------------------------------------------

def compute_lognormal_params(
    stn: str,
    region: str,
    caravan_root: Path,
    zero_threshold_cms: float,
    drainage_area_km2: float,
    min_days_per_month: int = 20,
    min_complete_years: int = 5,
) -> tuple[dict, None] | tuple[None, str]:
    """Compute log-normal parameters for one station.

    The zero-flow threshold (m3/s) is converted per station to mm/day using
    drainage area before filtering.

    Returns (params_dict, None) on success, or (None, reason_string) on exclusion.
    Keys on success: q_mean, q_std, log_q_mean, log_q_std,
    zero_flow_frac, n_years, n_days.
    """
    df = load_timeseries(stn, region, caravan_root)
    if df is None:
        return None, 'no_timeseries_file'

    df = filter_complete_years(df, min_days_per_month)
    n_years = df.index.year.nunique()
    if n_years < min_complete_years:
        return None, f'insufficient_complete_years({n_years})'

    threshold_mm_day = zero_threshold_cms * 86400.0 / (drainage_area_km2 * 1000.0)
    q = df['streamflow'].dropna().values
    positive = q[q >= threshold_mm_day]
    if len(positive) < 2:
        return None, f'insufficient_positive_days({len(positive)})'
    zero_flow_frac = float(len(q) - len(positive)) / len(q)

    log_q = np.log(positive)
    return {
        'q_mean':        float(positive.mean()),
        'q_std':         float(positive.std(ddof=1)),
        'log_q_mean':    float(log_q.mean()),
        'log_q_std':     float(log_q.std(ddof=1)),
        'zero_flow_frac': zero_flow_frac,
        'n_years':       n_years,
        'n_days':        len(positive),
    }, None


# ---------------------------------------------------------------------------
# Cached batch computation
# ---------------------------------------------------------------------------

def _process_station(
    args: tuple,
) -> tuple[str, dict | None, str | None]:
    """Top-level worker for ProcessPoolExecutor (must be picklable)."""
    stn, region, caravan_root, zero_threshold_cms, da_km2, min_days_per_month, min_complete_years = args
    if not (da_km2 > 0):
        return stn, None, 'missing_drainage_area'
    result, reason = compute_lognormal_params(
        stn, region, caravan_root,
        zero_threshold_cms, da_km2, min_days_per_month, min_complete_years,
    )
    return stn, result, reason


def load_or_compute_region_params(
    region: str,
    attr_df: pd.DataFrame,
    caravan_root: Path,
    cache_path: Path,
    zero_threshold_cms: float,
    min_days_per_month: int = 20,
    min_complete_years: int = 5,
) -> pd.DataFrame:
    """Return log-normal parameters for one region, loading from cache if available.

    Results are saved to cache_path as a parquet file with gauge_id as the index.
    Excluded stations are saved to cache_path.parent / 'excluded_stations.csv'.
    """
    if cache_path.exists():
        print(f'[{region}] loading cached parameters', flush=True)
        return pd.read_parquet(cache_path)

    region_col = attr_df['region'] if 'region' in attr_df.columns else None
    if region_col is not None:
        stns = attr_df.index[attr_df['region'] == region].tolist()
    else:
        stns = attr_df.index.tolist()

    print(f'[{region}] computing parameters for {len(stns)} stations...', flush=True)
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    args = [
        (stn, region, caravan_root, zero_threshold_cms,
         attr_df.at[stn, 'drainage_area_km2'] if stn in attr_df.index else float('nan'),
         min_days_per_month, min_complete_years)
        for stn in stns
    ]

    records: list[dict] = []
    excluded: list[dict] = []
    with concurrent.futures.ProcessPoolExecutor() as executor:
        for n_done, (stn, result, reason) in enumerate(executor.map(_process_station, args), 1):
            if result is not None:
                result['gauge_id'] = stn
                result['region'] = region
                records.append(result)
            else:
                excluded.append({'gauge_id': stn, 'region': region, 'reason': reason})
            if n_done % 500 == 0:
                print(f'[{region}] {n_done} / {len(stns)}', flush=True)

    print(f'[{region}] {len(records)} included, {len(excluded)} excluded', flush=True)

    region_df = pd.DataFrame(records).set_index('gauge_id')
    region_df.to_parquet(cache_path)

    excluded_path = cache_path.parent / 'excluded_stations.csv'
    pd.DataFrame(excluded).to_csv(excluded_path, index=False)
    print(f'[{region}] exclusion log saved to {excluded_path}', flush=True)

    return region_df


