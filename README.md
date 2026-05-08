# The Cost of Parsimony: Predicting the Flow Duration Curve from Catchment Descriptors

Estimate the flow duration curve (FDC) at ungauged catchments using catchment
descriptors as predictors. This project implements a parametric log-normal model
fit by maximum likelihood. Performance is evaluated against adaptive-KDE reference
distributions (pre-computed in the companion `fb_vs_ab_KDE` project) using
Wasserstein-1 distance, KL divergence, and normalised absolute error. Benchmarks
include the MLE fit to observed data, a method-of-moments variant, and a spatial
10-nearest-neighbour naive model.

The analysis uses the Caravan v1.5 dataset {cite}`caravan2024` and covers six
sub-regions: Australia, Brazil, Chile, Central Europe, Great Britain, and North America.

## Notebooks

| Notebook | Title | Purpose |
|----------|-------|---------|
| [01_background.ipynb](notebooks/01_background.ipynb) | Background and Assumptions | Derives the log-normal FDC model, zero-flow treatment, predictor hypothesis, XGBoost design choices, and attribute selection justification |
| [02_predict_parameters.ipynb](notebooks/02_predict_parameters.ipynb) | Predicting Log-Normal Parameters | Run once per region. Estimates MLE parameters per station, runs XGBoost 5-fold CV, assembles out-of-sample predictions, and evaluates a null model with shuffled attributes |
| [03_regional_analysis.ipynb](notebooks/03_regional_analysis.ipynb) | Spatial Leave-One-Out Analysis | Trains on all-but-one regions, predicts the held-out region; compares with within-region CV |
| [04_performance_analysis.ipynb](notebooks/04_performance_analysis.ipynb) | Performance Analysis | Compares six methods (MLE, direct prediction, MoM, spatial 10-NN, and two null baselines) against KDE reference distributions using W1, KLD, and NAE metrics |
| [05_feature_importance.ipynb](notebooks/05_feature_importance.ipynb) | Feature Importance via SHAP | Computes SHAP values for within-region CV and cross-region SLOO regimes |

## Running the pipeline

Run notebook 02 once for each region listed in `config.REGIONS` (set the `REGION` variable at the top of the notebook). Then run notebooks 03, 04, and 05 in order.

Notebook 03 requires all regions to have been processed by notebook 02.
Notebooks 04 and 05 require notebooks 02 and 03.

## Configuration

All assumptions are set in [config.py](config.py):

| Variable | Description |
|----------|-------------|
| `CARAVAN_ROOT` | Path to local Caravan-csv dataset |
| `BASELINE_PMF_DIR` | Path to pre-computed adaptive-KDE PMFs from `fb_vs_ab_KDE` |
| `BASELINE_PMF_BITRATE` | Bit depth for PMF subdirectory selection (default 8, i.e. 256 bins) |
| `RESULTS_DIR` | Root for all outputs (default `data/results`) |
| `CACHE_DIR` | Root for intermediate caches (default `data/cache`) |
| `MIN_COMPLETE_YEARS` | Minimum complete calendar years to include a station (default 10) |
| `MIN_DAYS_PER_MONTH` | Minimum valid days per month to count a month as complete (default 20) |
| `ZERO_FLOW_THRESHOLD_CMS` | Flow threshold below which days are treated as zero (default 1e-4 m³/s) |
| `TARGET_COLS` | Modelling targets: `q_mean`, `q_std`, `log_q_mean`, `log_q_std` |
| `LOSS_MAP` | Loss function per target (MAE for linear targets, MSE for log targets) |
| `N_FOLDS` | Cross-validation folds (default 5) |
| `N_BOOST_ROUNDS_LIN` / `N_BOOST_ROUNDS_LOG` | Boosting rounds for linear and log targets |
| `N_OPT_ROUNDS` | Random hyperparameter search trials (default 20) |
| `RANDOM_SEED` | Seed for all stochastic operations (default 42) |
| `USE_GPU` | Enable CUDA acceleration (falls back to CPU automatically) |
| `FEATURE_GROUPS` | Attribute groups: climate, terrain, soil, land_cover |

## Outputs

| Path | Contents |
|------|----------|
| `data/cache/<region>/lognormal_params.parquet` | MLE parameters per station |
| `data/cache/<region>/{target}_cv_{ordering}.npy` | XGBoost CV trial results |
| `data/cache/spatial_loo/` | SLOO training results |
| `data/cache/shap/` | SHAP value cache |
| `data/results/parameter_prediction/` | Final out-of-sample prediction tables |
