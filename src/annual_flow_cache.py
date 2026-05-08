"""Build a per-station, per-year sufficient-statistics cache from raw Caravan CSVs.

For each station and each complete hydrological year (as defined by the
complete_year_stats parquets), compute five sufficient statistics from the
daily streamflow column:

    n_pos     : count of positive-flow days
    sum_q     : sum of positive streamflow values (mm/day)
    sum_q2    : sum of squared positive streamflow values
    sum_logq  : sum of log(q) for positive-flow days
    sum_logq2 : sum of log(q)^2 for positive-flow days

These five values are sufficient to reconstruct q_mean, q_std, log_q_mean, and
log_q_std for any arbitrary subset of years without re-reading the raw CSVs.

Usage
-----
Run once to build the cache:

    python -m src.annual_flow_cache

Output is written to data/cache/annual_suff_stats.parquet.

Dependencies
------------
Requires duckdb (pip install duckdb).  All other dependencies are in the
project venv.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths — these match config.py but we avoid importing config to keep this
# script self-contained and runnable outside the notebook environment.
# ---------------------------------------------------------------------------

CARAVAN_TS_DIR = Path('/home/danbot/Documents/common_data/Caravan-csv/timeseries/csv')
COMPLETE_YEAR_STATS_DIR = Path('/home/danbot/code/fb_vs_ab_KDE/data/complete_year_stats')
OUTPUT_PATH = Path('data/cache/annual_suff_stats.parquet')

REGIONS = [
    'camelsaus',
    'camelsbr',
    'camelscl',
    'camelsgb',
    'hysets',
    'lamah',
]

# Minimum flow value treated as positive (mm/day).  Values at or below this
# threshold are treated as zero and excluded from log-space statistics.
ZERO_FLOW_MM = 1e-6


def _load_complete_years(region: str) -> pd.Series:
    """Return Series mapping station_id -> list[int] of complete hydrological years."""
    path = COMPLETE_YEAR_STATS_DIR / f'{region}_complete_year_stats.parquet'
    if not path.exists():
        logger.warning('complete_year_stats not found for %s, skipping', region)
        return pd.Series(dtype=object)
    df = pd.read_parquet(path, columns=['hyd_years'])
    df.index.name = 'station_id'
    return df['hyd_years']


def _build_region_suff_stats(region: str, complete_years: pd.Series) -> pd.DataFrame:
    """Build per-year sufficient statistics for all stations in one region.

    Uses DuckDB to glob all CSVs in the region directory and project only the
    date and streamflow columns, avoiding parsing the ~39 other Caravan columns.

    Parameters
    ----------
    region : CARAVAN region name (subdirectory of CARAVAN_TS_DIR)
    complete_years : Series mapping station_id -> list[int] of complete years

    Returns
    -------
    DataFrame with columns [station_id, year, n_pos, sum_q, sum_q2, sum_logq, sum_logq2]
    """
    try:
        import duckdb
    except ImportError as exc:
        raise ImportError('duckdb is required: uv add duckdb') from exc

    region_dir = CARAVAN_TS_DIR / region
    if not region_dir.exists():
        logger.warning('timeseries directory not found: %s', region_dir)
        return pd.DataFrame()

    glob_pattern = str(region_dir / '*.csv')

    # Build a lookup table of (station_id, year) pairs that are complete.
    # DuckDB can filter against this via a semi-join.
    records = []
    for stn_id, years in complete_years.items():
        if not isinstance(years, (list, np.ndarray)):
            continue
        for yr in years:
            records.append({'station_id': stn_id, 'year': int(yr)})
    if not records:
        return pd.DataFrame()

    valid_df = pd.DataFrame(records)

    con = duckdb.connect()
    con.register('valid_years', valid_df)

    # Extract station_id from the filename (stem of path, e.g. camelsaus_003303A)
    query = f"""
        WITH raw AS (
            SELECT
                regexp_extract(filename, '([^/\\\\]+)\\.csv$', 1) AS station_id,
                YEAR(CAST(date AS DATE))                           AS year,
                TRY_CAST(streamflow AS DOUBLE)                     AS streamflow
            FROM read_csv(
                '{glob_pattern}',
                filename    = true,
                union_by_name = true,
                ignore_errors = true
            )
        )
        SELECT
            raw.station_id,
            raw.year,
            COUNT(CASE WHEN streamflow > {ZERO_FLOW_MM} THEN 1 END)::INTEGER        AS n_pos,
            SUM(CASE WHEN streamflow > {ZERO_FLOW_MM} THEN streamflow  ELSE 0 END)  AS sum_q,
            SUM(CASE WHEN streamflow > {ZERO_FLOW_MM} THEN streamflow*streamflow
                     ELSE 0 END)                                                    AS sum_q2,
            SUM(CASE WHEN streamflow > {ZERO_FLOW_MM}
                     THEN LN(streamflow) ELSE 0 END)                                AS sum_logq,
            SUM(CASE WHEN streamflow > {ZERO_FLOW_MM}
                     THEN LN(streamflow)*LN(streamflow) ELSE 0 END)                 AS sum_logq2
        FROM raw
        JOIN valid_years USING (station_id, year)
        GROUP BY raw.station_id, raw.year
        ORDER BY raw.station_id, raw.year
    """

    result = con.execute(query).df()
    con.close()
    return result


def build_cache(
    output_path: Path = OUTPUT_PATH,
    regions: list[str] = REGIONS,
    overwrite: bool = False,
) -> pd.DataFrame:
    """Build and cache per-station, per-year sufficient statistics.

    Parameters
    ----------
    output_path : destination parquet file
    regions     : list of CARAVAN region names to process
    overwrite   : if False and output exists, load and return existing cache

    Returns
    -------
    DataFrame with columns [station_id, year, n_pos, sum_q, sum_q2, sum_logq, sum_logq2]
    """
    if not overwrite and output_path.exists():
        logger.info('Cache exists at %s, loading.', output_path)
        return pd.read_parquet(output_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    frames = []

    for region in regions:
        logger.info('Processing %s ...', region)
        complete_years = _load_complete_years(region)
        if complete_years.empty:
            continue
        df = _build_region_suff_stats(region, complete_years)
        if df.empty:
            logger.warning('%s: no rows returned', region)
            continue
        df['region'] = region
        frames.append(df)
        logger.info('  %s: %d station-year rows', region, len(df))

    if not frames:
        raise RuntimeError('No data collected — check paths and region names')

    cache = pd.concat(frames, ignore_index=True)
    cache.to_parquet(output_path, index=False)
    logger.info('Cache saved: %d rows -> %s', len(cache), output_path)
    return cache


def suff_stats_to_params(
    rows: pd.DataFrame,
) -> tuple[float, float, float, float]:
    """Reconstruct (q_mean, q_std, log_q_mean, log_q_std) from pooled sufficient stats.

    Parameters
    ----------
    rows : subset of the cache for one station (any set of years)

    Returns
    -------
    (q_mean, q_std, log_q_mean, log_q_std) all in mm/day / log(mm/day) space
    """
    n    = rows['n_pos'].sum()
    sq   = rows['sum_q'].sum()
    sq2  = rows['sum_q2'].sum()
    slq  = rows['sum_logq'].sum()
    slq2 = rows['sum_logq2'].sum()

    if n < 2:
        return np.nan, np.nan, np.nan, np.nan

    q_mean    = sq / n
    q_var     = sq2 / n - q_mean ** 2
    q_std     = float(np.sqrt(max(q_var, 0.0)))
    log_q_mean = slq / n
    log_q_var  = slq2 / n - log_q_mean ** 2
    log_q_std  = float(np.sqrt(max(log_q_var, 0.0)))

    return float(q_mean), q_std, float(log_q_mean), log_q_std


if __name__ == '__main__':
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s  %(levelname)s  %(message)s',
        datefmt='%H:%M:%S',
    )
    cache = build_cache(overwrite=False)
    print(f'Done. {len(cache)} station-year rows.')
    print(cache.head())
    n_stns = cache['station_id'].nunique()
    n_yrs  = cache.groupby('station_id')['year'].count()
    print(f'Stations: {n_stns}   median years/station: {n_yrs.median():.0f}')
