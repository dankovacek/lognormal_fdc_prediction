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
