"""Load and standardize Caravan catchment attributes.

Each Caravan region has three attribute files per region:
- attributes_caravan_{region}.csv   (climate indices from ERA5-Land)
- attributes_other_{region}.csv     (location metadata, drainage area)
- attributes_hydroatlas_{region}.csv (HydroATLAS-derived physical attributes)

These are merged on gauge_id and column names are standardized to a single
internal schema so downstream code is independent of Caravan CSV naming.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Column rename map: raw Caravan CSV name -> standardized internal name
# Source: adapted from example_scripts/attribute_selection.py CARAVAN_COL_MAP
# ---------------------------------------------------------------------------

CARAVAN_COL_MAP: dict[str, str] = {
    # attributes_caravan_{region}.csv
    'p_mean':                   'prcp',
    'high_prec_freq':           'high_prcp_freq',
    'low_prec_freq':            'low_prcp_freq',
    'high_prec_dur':            'high_prcp_dur',
    'low_prec_dur':             'low_prcp_dur',
    # attributes_other_{region}.csv
    'gauge_lat':                'lat',
    'gauge_lon':                'lon',
    'area':                     'drainage_area_km2',
    # attributes_hydroatlas_{region}.csv
    'slp_dg_sav':               'slope_deg',
    'ele_mt_sav':               'elevation_m',
    'for_pc_sse':               'land_use_forest_frac',
    'gla_pc_sse':               'land_use_snow_ice_frac',
    'tmp_dc_syr':               'tmean_raw',   # divided by 10 in standardize step
}


def standardize_attributes(df: pd.DataFrame) -> pd.DataFrame:
    """Rename raw Caravan columns to standardized internal names.

    Applies CARAVAN_COL_MAP, derives tmean (deg C) and log_drainage_area_km2,
    and normalizes land-use fractions from percent to proportion where needed.
    """
    df = df.copy()
    df = df.rename(columns=CARAVAN_COL_MAP)

    if 'tmean_raw' in df.columns:
        df['tmean'] = df['tmean_raw'] / 10.0
        df = df.drop(columns=['tmean_raw'])

    if 'drainage_area_km2' in df.columns:
        df['log_drainage_area_km2'] = np.log10(
            df['drainage_area_km2'].clip(lower=1e-3)
        )

    for col in ('land_use_forest_frac', 'land_use_snow_ice_frac'):
        if col in df.columns and df[col].dropna().max() > 1.5:
            df[col] = df[col] / 100.0
    return df


def load_attributes(region: str, caravan_root: Path) -> pd.DataFrame:
    """Load and standardize all attribute files for one Caravan region.

    Merges the three Caravan attribute CSVs on gauge_id and applies
    standardize_attributes(). Returns a DataFrame indexed by gauge_id.
    """
    attr_dir = caravan_root / 'attributes' / region

    caravan = pd.read_csv(
        attr_dir / f'attributes_caravan_{region}.csv',
        dtype={'gauge_id': str},
    )
    other = pd.read_csv(
        attr_dir / f'attributes_other_{region}.csv',
        dtype={'gauge_id': str},
    )
    hydro = pd.read_csv(
        attr_dir / f'attributes_hydroatlas_{region}.csv',
        dtype={'gauge_id': str},
    )

    df = (
        caravan
        .merge(other, on='gauge_id', how='inner')
        .merge(hydro, on='gauge_id', how='inner')
    )
    df = standardize_attributes(df)
    logger.info('[%s] loaded %d stations', region, len(df))
    return df.set_index('gauge_id')


def load_all_regions(
    regions: list[str],
    caravan_root: Path,
) -> pd.DataFrame:
    """Load and pool attributes for all regions into one DataFrame.

    Adds a 'region' column so stations can be traced back to their source.
    Returns a DataFrame indexed by gauge_id (unique across regions because
    Caravan gauge_ids are prefixed with the region name).
    """
    parts: list[pd.DataFrame] = []
    for region in regions:
        df = load_attributes(region, caravan_root)
        df['region'] = region
        parts.append(df)

    pooled = pd.concat(parts, axis=0)
    logger.info(
        'Pooled %d stations across %d regions', len(pooled), len(regions)
    )
    return pooled


# ---------------------------------------------------------------------------
# OOS prediction loading
# ---------------------------------------------------------------------------

LOSS_TO_EVAL: dict[str, str] = {
    'reg:absoluteerror': 'mae',
    'reg:squarederror':  'rmse',
}


def load_oos_predictions(
    processed_regions: list[str],
    results_dir: Path,
    target_cols: list[str],
    loss_map: dict[str, str],
    group_orderings: list[list[str]],
) -> dict[str, pd.DataFrame]:
    """Load out-of-sample XGBoost predictions for every group ordering.

    For each ordering, reads per-region/target CSV files produced by notebook 02,
    aggregates predictions by median across trials and folds per station, and
    returns a dict mapping ordering key (e.g. 'climate+terrain+...') to a
    DataFrame indexed by gauge_id with one column per target.
    """
    oos_by_ordering: dict[str, pd.DataFrame] = {}

    for ordering in group_orderings:
        set_key = '+'.join(ordering)
        region_frames: list[pd.DataFrame] = []

        for region in processed_regions:
            res_dir = results_dir / region
            target_series: dict[str, pd.Series] = {}

            for target in target_cols:
                eval_key = LOSS_TO_EVAL[loss_map[target]]
                path = res_dir / f'{target}_{set_key}_{eval_key}_all_preds.csv'
                if not path.exists():
                    logger.warning('[%s/%s/%s] OOS file not found: %s', region, target, set_key, path.name)
                    continue
                tmp = pd.read_csv(path, index_col=0)
                tmp.index.name = 'predicted'
                target_series[target] = (
                    tmp.reset_index()
                    .groupby('gauge_id')['predicted']
                    .median()
                )

            if target_series:
                region_frames.append(pd.DataFrame(target_series))

        if region_frames:
            oos_by_ordering[set_key] = pd.concat(region_frames)
            logger.info('[%s] %d stations × %d targets', set_key,
                        len(oos_by_ordering[set_key]), len(oos_by_ordering[set_key].columns))

    return oos_by_ordering
