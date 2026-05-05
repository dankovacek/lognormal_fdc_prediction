# Catchment descriptors as predictors of the flow duration curve: a large sample evaluation of the log-normal assumption

Estimate the flow duration curve (FDC) at ungauged catchments using catchment descriptors as predictors. This notebook implements a parametric log-normal model.  Reference distributions are computed by kernel density estimation(KDE) on a large sample of observed daily streamflow records. Performance is evaluated using multiple metrics chosen for connection to the literature and for variety of loss geometries.  Benchmarks include maximum likelihood estimation of the log-normal parameters, and by a naive mean distribution mixture.

The analysis is computed on a large sample of catchments derived from the Caravan dataset `cite{caravan2024}`.  The analysis is structured in a modular fashion to allow for easy extension to different sub-regions included in Caravan (North America, Brazil, Chile, Central Europe, Australia, Great Britain), and to additional methods, metrics, and sensitivity analyses.

Assumptions are configured in the config.py file, and include:
- `data_dir`: path to Caravan data
- `results_dir`: path to save results
- `metrics`: list of performance metrics to compute (e.g., `['KLD', 'EMD', 'NSE', 'KGE']`)
- `min_record_length`: minimum number of complete years of daily streamflow records for a station to be included in the analysis
- `missing_days_threshold`: maximum allowed missing daily records for a station to be included in the analysis
- `hydrological_year_start_month`: month to define the start of the hydrological year for record completeness checks
- `fdc_quantiles`: quantiles at which to evaluate the FDC for residual quantile metrics (e.g., `np.linspace(0, 1, 100)`)
- `precision_floor_model`: the measurement error model assumed on the streamflow records, used to set a precision floor for adaptive bandwidth kernel density estimation
- `boostrap_iterations`: number of bootstrap iterations for uncertainty estimation
- `xgboost_params`: hyperparameters for the XGBoost regression model (e.g., number of trees, learning rate, max depth)


**Steps**
1. Preprocess all station records and check for completeness.
2. Compute reference distributions by kernel density estimation on observed daily streamflow records for each station
    * consider bootstrapping for uncertainty estimation.
3. Compute the log-normal model parameters for each station by maximum likelihood estimation 
    * consider bootstrapping for uncertainty estimation.
4. Set up the XGBoost regression model to predict log-normal parameters from catchment descriptors, and use cross-validation for model evaluation.  Test on held-out stations to evaluate generalization performance.  
    * Include a test of predictability of the parameters using randomly permuted catchment descriptors as a null model.

**Outputs**
- `data/results/fdc_estimation_results/<region>/`: region-specific parquet files containing predictions and evaluation metrics.
- Diagnostic plots comparing method performance.

**Sensitivity Analysis:** See Notebook 04 (`04_sensitivity_analysis.ipynb`) for comprehensive sensitivity testing of parameters, assumptions, and alternate configurations.
