"""Project configuration.

Data paths point to a local mirror of the Caravan v1.5 dataset.
Download from https://doi.org/10.5281/zenodo.7540792 and update
CARAVAN_ROOT to match your local path before running any scripts.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Data paths
# ---------------------------------------------------------------------------

# Root of the Caravan-csv dataset (update this path for your system)
CARAVAN_ROOT: Path = Path('/home/danbot/Documents/common_data/Caravan-csv')
# Pre-computed adaptive KDE PMFs from the companion fb_vs_ab_KDE project.
# Each region subdirectory contains {BB}_bits/ folders with pmf_kde_adaptive.csv.
BASELINE_PMF_DIR: Path = Path('/home/danbot/code/fb_vs_ab_KDE/data/baseline_distributions')
BASELINE_PMF_BITRATE: int = 8  # use 08_bits/ subdirectory (256 bins)
# All intermediate and final outputs live under data/
RESULTS_DIR: Path = Path('data/results')
CACHE_DIR: Path = Path('data/cache')
PARAM_RESULTS_DIR: Path = RESULTS_DIR / 'parameter_prediction'

# ---------------------------------------------------------------------------
# Caravan regions
# ---------------------------------------------------------------------------

REGIONS: list[str] = [
    'camelsaus',
    'camelsbr',
    'camelscl',
    'camelsgb',
    'hysets',
    'lamah',
]

# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------

# Minimum number of complete calendar years required to include a station
MIN_COMPLETE_YEARS: int = 10

# Minimum valid days per month to count a month as complete
MIN_DAYS_PER_MONTH: int = 20

# Per-station zero-flow threshold (m³/s). Converted per station to mm/day using drainage
# area: threshold_mm_day = ZERO_FLOW_THRESHOLD_CMS * 86400 / (drainage_area_km2 * 1000)
ZERO_FLOW_THRESHOLD_CMS: float = 1e-4

# ---------------------------------------------------------------------------
# Modelling targets
# ---------------------------------------------------------------------------

TARGET_COLS: list[str] = ['q_mean', 'q_std', 'log_q_mean', 'log_q_std']

# Loss function per target: linear targets are skewed so use absoluteerror;
# log targets are approximately symmetric so use squarederror
LOSS_MAP: dict[str, str] = {
    'q_mean': 'reg:absoluteerror',
    'q_std': 'reg:absoluteerror',
    'log_q_mean': 'reg:squarederror',
    'log_q_std': 'reg:squarederror',
}

# ---------------------------------------------------------------------------
# XGBoost hyperparameters
# ---------------------------------------------------------------------------

N_FOLDS: int = 5
N_BOOST_ROUNDS_LIN: int = 800   # boosting rounds for q_mean and q_std
N_BOOST_ROUNDS_LOG: int = 1200   # boosting rounds for log_q_mean and log_q_std
N_OPT_ROUNDS: int = 20              # random hyperparameter search trials
RANDOM_SEED: int = 42

# Use CUDA GPU if available; xgb_functions.py falls back to cpu automatically
USE_GPU: bool = True

# ---------------------------------------------------------------------------
# Feature groups
# Column names are the standardized post-CARAVAN_COL_MAP names produced by
# src/data_loading.standardize_attributes().
# ---------------------------------------------------------------------------

FEATURE_GROUPS: dict[str, list[str]] = {
    'climate': [
        'prcp',               # mean annual precipitation (mm/day) - Caravan p_mean
        'pet_mean_FAO_PM',    # mean PET (mm/day) - FAO Penman-Monteith
        'high_prcp_freq',     # high-precip event frequency
        'high_prcp_dur',      # mean high-precip event duration (days)
        'low_prcp_freq',      # low-precip (dry day) frequency
        'low_prcp_dur',       # mean dry spell duration (days)
        'seasonality_ERA5_LAND',  # seasonality of precipitation
        'aet_mm_syr',         # annual AET (mm/yr) - HydroATLAS
        'ari_ix_sav',         # annual aridity index - HydroATLAS (WorldClim/MODIS)
        'tmean',              # mean annual temperature (deg C) - HydroATLAS tmp_dc_syr / 10
        'tmp_dc_smx',         # warmest month mean temperature - HydroATLAS
        'snw_pc_smx',         # max snow cover (%) - HydroATLAS
        'swc_pc_syr',         # mean annual soil water content (%) - HydroATLAS
    ],
    'terrain': [
        'log_drainage_area_km2',  # log10 drainage area (km²)
        'elevation_m',        # mean elevation (m) - mapped from ele_mt_sav
        'slope_deg',          # mean slope (degrees) - mapped from slp_dg_sav
        'sgr_dk_sav',         # mean stream gradient - HydroATLAS
    ],
    'soil': [
        'snd_pc_sav',         # sand fraction (%) - HydroATLAS
        'cly_pc_sav',         # clay fraction (%) - HydroATLAS
        'soc_th_sav',         # soil organic carbon (t/ha) - HydroATLAS
        'ero_kh_sav',         # soil erodibility (K-factor) - HydroATLAS
        'kar_pc_sse',         # karst/carbonate fraction - HydroATLAS
    ],
    'land_cover': [
        'land_use_forest_frac',  # forest cover fraction - HydroATLAS for_pc_sse
        'wet_pc_sg1',         # wetland fraction class 1 - HydroATLAS
        'urb_pc_sse',         # urban/built-up fraction - HydroATLAS
        'ire_pc_sse',         # irrigated area fraction - HydroATLAS
        'pac_pc_sse',         # protected area fraction - HydroATLAS
        # GLC classes: threshold applied per region (mean>=5% or frac_nonzero>=10%
        # in at least one region). None exceeds |r|=0.60 with land_use_forest_frac.
        # Class descriptions follow GlobCover2009 sequential numbering (HydroATLAS).
        'glc_pc_s01',         # GLC 1:  irrigated croplands
        'glc_pc_s02',         # GLC 2:  rainfed croplands
        'glc_pc_s03',         # GLC 3:  mosaic cropland / vegetation  (camelsaus, camelsbr, camelscl)
        'glc_pc_s04',         # GLC 4:  mosaic vegetation / cropland
        'glc_pc_s06',         # GLC 6:  closed broadleaved deciduous forest
        'glc_pc_s09',         # GLC 9:  open needleleaved forest
        'glc_pc_s11',         # GLC 11: mosaic forest or shrubland / grassland
        'glc_pc_s12',         # GLC 12: mosaic grassland / forest or shrubland
        'glc_pc_s13',         # GLC 13: shrubland
        'glc_pc_s14',         # GLC 14: herbaceous vegetation / grassland / savanna
        'glc_pc_s15',         # GLC 15: sparse vegetation
        'glc_pc_s16',         # GLC 16: broadleaved forest, saline / brackish flooding
        'glc_pc_s17',         # GLC 17: broadleaved forest, freshwater flooding  (camelsbr, camelscl)
        'glc_pc_s18',         # GLC 18: artificial surfaces
        'glc_pc_s19',         # GLC 19: bare areas  (camelscl)
        'glc_pc_s20',         # GLC 20: water bodies
        'glc_pc_s21',         # GLC 21: permanent snow and ice  (camelscl, lamah)
        'glc_pc_s22',         # GLC 22: unclassified / no data
    ],
}

# Cumulative feature-group orderings for the XGBoost experiment.
# Each ordering adds groups successively so each step represents
# the marginal skill of the added group.
GROUP_ORDERINGS: list[list[str]] = [
    ['climate', 'terrain', 'land_cover', 'soil'],   # forward
    ['soil', 'land_cover', 'terrain', 'climate'],   # reverse
    ['land_cover', 'terrain', 'soil', 'climate'],   # mixed
]

# ---------------------------------------------------------------------------
# Analysis constants
# ---------------------------------------------------------------------------

# Skill score S = (B - P) / (B - M): clip range and minimum headroom threshold
SKILL_CLIP: tuple[float, float] = (-1.9, 2.2)
SKILL_EPS: float = 0.05

# Fraction by which a method must exceed the baseline to count as a failure
WIN_THRESHOLD: float = 0.01

# Maximum KL perturbation (bits) applied when mixing a PMF with uniform noise
PMF_MIXTURE_DELTA: float = 1e-3

# Log-space padding fraction for scatter-plot axis bounds
LOG_PADDING: float = 0.07

# Default CDF panel axis bounds per metric (log scale)
METRIC_AXIS_BOUNDS: dict[str, tuple] = {
    'w1':   (1e-3, 2e1),
    'kld':  (5e-3, 5e1),
    'rmse': (1e-2, 2e1),
}

# ---------------------------------------------------------------------------
# Display labels
# ---------------------------------------------------------------------------

# Human-readable names for sloo_region keys (used in plots and tables)
REGION_DISPLAY: dict[str, str] = {
    'camelsaus':     'CAMELS-AU',
    'camelsbr':      'CAMELS-BR',
    'camelscl':      'CAMELS-CL',
    'camelsgb':      'CAMELS-GB',
    'hysets_canada': 'HYSETS (Canada)',
    'hysets_mexico': 'HYSETS (Mexico)',
    'hysets_usa':    'HYSETS (USA)',
    'lamah':         'LamaH-CE',
    'all regions':   'All regions',
}

# Axis labels for each target column: (x_observed, x_log_latex)
# TARGET_AXIS_LABEL: plain-text axis label for plots
TARGET_AXIS_LABEL: dict[str, str] = {
    'q_mean':     'Q\u2098 [mm day\u207b\u00b9]',
    'q_std':      '\u03c3\u2080 [mm day\u207b\u00b9]',
    'log_q_mean': '\u03bc [ln(mm day\u207b\u00b9)]',
    'log_q_std':  '\u03c3 [ln(mm day\u207b\u00b9)]',
}

# LaTeX math-mode label for each target column (for tables)
TARGET_LATEX_LABEL: dict[str, str] = {
    'q_mean':     r'$Q_m$',
    'q_std':      r'$\sigma_Q$',
    'log_q_mean': r'$\mu$',
    'log_q_std':  r'$\sigma$',
}

# Human-readable display names for feature columns (for tables and figures).
# Keys are the standardized internal column names; values are short descriptive labels.
FEATURE_DISPLAY: dict[str, str] = {
    # climate
    'prcp':                    'Mean annual precip.',
    'pet_mean_FAO_PM':         'Mean PET (FAO-PM)',
    'high_prcp_freq':          'High-precip frequency',
    'high_prcp_dur':           'High-precip duration',
    'low_prcp_freq':           'Low-precip frequency',
    'low_prcp_dur':            'Dry spell duration',
    'seasonality_ERA5_LAND':   'Precip. seasonality',
    'aet_mm_syr':              'Annual AET',
    'tmean':                   'Mean annual temperature',
    'tmp_dc_smn':              'Coldest month temp.',
    'tmp_dc_smx':              'Warmest month temp.',
    'snw_pc_smx':              'Max snow cover',
    'swc_pc_syr':              'Mean annual soil water content',
    # terrain
    'log_drainage_area_km2':   'Log drainage area',
    'elevation_m':             'Mean elevation',
    'slope_deg':               'Mean slope',
    'sgr_dk_sav':              'Mean stream gradient',
    # soil
    'snd_pc_sav':              'Sand fraction',
    'cly_pc_sav':              'Clay fraction',
    'soc_th_sav':              'Soil organic carbon',
    'ero_kh_sav':              'Soil erodibility',
    'kar_pc_sse':              'Karst fraction',
    # land cover
    'land_use_forest_frac':    'Forest cover fraction',
    'glc_pc_s17':              'Permanent snow/ice fraction',
    'wet_pc_sg1':              'Wetland fraction',
    'urb_pc_sse':              'Urban fraction',
    'ire_pc_sse':              'Irrigated area fraction',
    'pac_pc_sse':              'Protected area fraction',
}
