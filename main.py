"""CLI entry point.

Usage:
    python main.py preprocess    Load timeseries and cache log-normal parameters.
    python main.py train         Run XGBoost CV for all targets and group orderings.
    python main.py all           Run preprocess then train.
"""

import argparse
import sys

import numpy as np

import config
from src.data_loading import load_all_regions
from src.preprocessing import load_or_compute_all_params
from src.xgb_functions import run_xgb_CV_trials


def cmd_preprocess() -> None:
    """Load attributes, compute log-normal parameters, write parquet cache."""
    attr_df = load_all_regions(config.REGIONS, config.CARAVAN_ROOT)
    print(f'Loaded {len(attr_df)} stations from {len(config.REGIONS)} regions.')

    config.CACHE_DIR.mkdir(parents=True, exist_ok=True)

    load_or_compute_all_params(
        regions=config.REGIONS,
        attr_df=attr_df,
        caravan_root=config.CARAVAN_ROOT,
        cache_dir=config.CACHE_DIR,
        zero_threshold=config.ZERO_FLOW_THRESHOLD_MM_DAY,
        min_days_per_month=config.MIN_DAYS_PER_MONTH,
        min_complete_years=config.MIN_COMPLETE_YEARS,
    )
    print(f'Parameters cached in {config.CACHE_DIR}/')


def cmd_train() -> None:
    """Run XGBoost CV for all targets and group orderings; cache results."""
    attr_df = load_all_regions(config.REGIONS, config.CARAVAN_ROOT)
    params_df = load_or_compute_all_params(
        regions=config.REGIONS,
        attr_df=attr_df,
        caravan_root=config.CARAVAN_ROOT,
        cache_dir=config.CACHE_DIR,
        zero_threshold=config.ZERO_FLOW_THRESHOLD_MM_DAY,
        min_days_per_month=config.MIN_DAYS_PER_MONTH,
        min_complete_years=config.MIN_COMPLETE_YEARS,
    )

    df = attr_df.join(params_df[config.TARGET_COLS], how='inner').dropna(
        subset=config.TARGET_COLS
    )

    # Build feature groups (drop columns absent from this dataset)
    feature_groups = {
        gname: [c for c in cols if c in df.columns and df[c].notna().mean() > 0.5]
        for gname, cols in config.FEATURE_GROUPS.items()
    }

    config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    config.PARAM_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    for target_col in config.TARGET_COLS:
        loss = config.LOSS_MAP[target_col]
        n_rounds = (
            config.N_BOOST_ROUNDS_LOG
            if target_col.startswith('log_')
            else config.N_BOOST_ROUNDS_LINEAR
        )

        for ord_idx, ordering in enumerate(config.GROUP_ORDERINGS):
            ordering_str = '_'.join(ordering)
            cache_key = config.CACHE_DIR / f'{target_col}_cv_{ordering_str}.npy'
            if cache_key.exists():
                print(f'[skip] {target_col} ordering {ord_idx + 1} (cached)')
                continue

            print(f'[train] {target_col} ordering {ord_idx + 1}: {ordering}')
            acc_features: list[str] = []
            ord_results: dict = {}

            for gname in ordering:
                acc_features = acc_features + feature_groups[gname]
                set_key = '+'.join(ordering[:ordering.index(gname) + 1])
                available = [c for c in acc_features if c in df.columns]
                input_data = df[available + [target_col]].dropna()

                result_df, oos_df, conv_df = run_xgb_CV_trials(
                    set_name=set_key,
                    features=available,
                    target=target_col,
                    input_data=input_data,
                    n_optimization_rounds=config.N_OPT_ROUNDS,
                    nfolds=config.N_FOLDS,
                    num_boost_rounds=n_rounds,
                    results_folder=config.PARAM_RESULTS_DIR,
                    loss=loss,
                    random_seed=config.RANDOM_SEED,
                    use_gpu=config.USE_GPU,
                )
                ord_results[set_key] = {
                    'all_results': result_df,
                    'oos_predictions': oos_df,
                    'convergence': conv_df,
                }

            np.save(cache_key, ord_results)
            print(f'  Saved cache: {cache_key}')

    print('Training complete.')


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Log-normal FDC parameter prediction pipeline.'
    )
    parser.add_argument(
        'command',
        choices=['preprocess', 'train', 'all'],
        help='Pipeline step to run.',
    )
    args = parser.parse_args()

    if args.command in ('preprocess', 'all'):
        cmd_preprocess()
    if args.command in ('train', 'all'):
        cmd_train()


if __name__ == '__main__':
    main()

