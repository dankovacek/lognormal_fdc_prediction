"""XGBoost cross-validation utilities.

Adapted from distribution_estimation/docs/notebooks/utils/xgb_functions.py.
Changes from original:
- CUDA device falls back to cpu automatically if CUDA is unavailable.
- Results CSV is written to results_folder using the target column name.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import StratifiedKFold


def _compute_target_bins(y: np.ndarray, q: int = 20) -> np.ndarray:
    return pd.qcut(y, q=q, labels=False, duplicates='drop')


def _generate_random_params(
    n_trials: int, seed: int = 42
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    np.random.seed(seed)
    sample_choices = np.arange(0.5, 0.9, 0.02)
    lr_choices = np.arange(0.001, 0.1, 0.0005)
    return (
        np.random.choice(lr_choices, n_trials),
        np.random.choice(sample_choices, n_trials),
        np.random.choice(sample_choices, n_trials),
    )


def _resolve_device(use_gpu: bool) -> str:
    if not use_gpu:
        return 'cpu'
    try:
        import subprocess
        subprocess.run(
            ['nvidia-smi'], check=True, capture_output=True
        )
        return 'cuda'
    except Exception:
        return 'cpu'


def _train_single_fold(
    x_train: np.ndarray,
    x_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    params: dict,
    loss: str,
    num_boost_rounds: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    if loss == 'reg:quantileerror':
        params['quantile_alpha'] = np.array([0.05, 0.5, 0.95])
        dtrain = xgb.QuantileDMatrix(x_train, label=y_train)
        dtest = xgb.QuantileDMatrix(x_test, label=y_test)
    else:
        dtrain = xgb.DMatrix(x_train, label=y_train)
        dtest = xgb.DMatrix(x_test, label=y_test)

    evals_result: dict = {}
    model = xgb.train(
        params,
        dtrain,
        num_boost_round=num_boost_rounds,
        evals=[(dtrain, 'train'), (dtest, 'eval')],
        evals_result=evals_result,
        verbose_eval=0,
    )
    eval_key = list(evals_result['train'].keys())[0]
    train_perf = np.array(evals_result['train'][eval_key])
    test_perf = np.array(evals_result['eval'][eval_key])
    predictions = model.predict(dtest)
    return predictions, train_perf, test_perf, eval_key


def run_xgb_CV_trials(
    set_name: str,
    features: list[str],
    target: str,
    input_data: pd.DataFrame,
    n_optimization_rounds: int,
    nfolds: int,
    num_boost_rounds: int,
    results_folder: Path,
    loss: str = 'reg:squarederror',
    random_seed: int = 42,
    use_gpu: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run stratified k-fold cross-validation with random hyperparameter search.

    Stratified folds preserve the target distribution across splits.
    Random search samples learning rate, subsample, and colsample_bytree.

    Returns (trial_results_df, all_predictions_df, all_convergence_df).
    """
    Path(results_folder).mkdir(parents=True, exist_ok=True)

    x_input = input_data[features].values
    y_input = input_data[target].values
    y_binned = _compute_target_bins(y_input)

    skf = StratifiedKFold(n_splits=nfolds, shuffle=True, random_state=random_seed)
    lrs, subs, cols = _generate_random_params(n_optimization_rounds, random_seed)
    device = _resolve_device(use_gpu)

    all_trial_results: list[dict] = []
    all_predictions: list[pd.DataFrame] = []
    all_convergence: list[pd.DataFrame] = []

    for trial in range(n_optimization_rounds):
        lr, ss, cs = lrs[trial], subs[trial], cols[trial]
        params = {
            'objective': loss,
            'eta': lr,
            'max_depth': 6,
            'subsample': ss,
            'colsample_bytree': cs,
            'seed': random_seed,
            'device': device,
            'sampling_method': 'gradient_based' if device == 'cuda' else 'uniform',
            'tree_method': 'hist',
            'validate_parameters': True,
        }

        fold_perfs: list[float] = []
        fold_dfs: list[pd.DataFrame] = []
        convergence_parts: list[pd.DataFrame] = []
        eval_key = 'rmse'  # updated inside the fold loop

        for fold_no, (train_idx, test_idx) in enumerate(
            skf.split(x_input, y_binned)
        ):
            x_train, x_test = x_input[train_idx], x_input[test_idx]
            y_train, y_test = y_input[train_idx], y_input[test_idx]
            test_ids = input_data.index[test_idx].tolist()

            preds, train_perf, test_perf, eval_key = _train_single_fold(
                x_train, x_test, y_train, y_test,
                params.copy(), loss, num_boost_rounds,
            )

            best_round = int(np.argmin(test_perf))
            fold_perfs.append(float(test_perf[best_round]))

            fold_dfs.append(pd.DataFrame({
                'predicted': preds,
                'actual': y_test,
                'gauge_id': test_ids,
                'trial': trial,
                'fold': fold_no,
            }))
            convergence_parts.append(pd.DataFrame({
                'train': train_perf,
                'test': test_perf,
                'round': np.arange(len(train_perf)),
                'fold': fold_no,
                'trial': trial,
            }))

        mean_perf = float(np.mean(fold_perfs))
        std_perf = float(np.std(fold_perfs))
        all_trial_results.append({
            'trial': trial,
            f'test_{eval_key}_mean': mean_perf,
            f'test_{eval_key}_stdev': std_perf,
            **{k: v for k, v in params.items() if k != 'quantile_alpha'},
        })
        all_predictions.extend(fold_dfs)
        all_convergence.extend(convergence_parts)

        if trial > 0 and trial % 10 == 0:
            print(f'  {trial}/{n_optimization_rounds} trials complete')

    result_df = pd.DataFrame(all_trial_results)
    all_predictions_df = pd.concat(all_predictions, ignore_index=True)
    all_convergence_df = pd.concat(all_convergence, ignore_index=True)

    preds_fname = f'{target}_{set_name}_{eval_key}_all_preds.csv'
    all_predictions_df.to_csv(Path(results_folder) / preds_fname, index=False)

    overall_mean = result_df[f'test_{eval_key}_mean'].mean()
    overall_std = result_df[f'test_{eval_key}_mean'].std()
    print(
        f'[{set_name}] {target}: '
        f'{overall_mean:.4f} +/- {overall_std:.4f} ({eval_key})'
    )

    return result_df, all_predictions_df, all_convergence_df


def run_xgb_holdout_trials(
    set_name: str,
    features: list[str],
    target: str,
    train_data: pd.DataFrame,
    test_data: pd.DataFrame,
    n_optimization_rounds: int,
    num_boost_rounds: int,
    results_folder: Path,
    loss: str = 'reg:squarederror',
    random_seed: int = 42,
    use_gpu: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Train on train_data and predict test_data for each hyperparameter trial.

    Analogous to run_xgb_CV_trials but uses a fixed train/test split instead of
    k-fold cross-validation. Designed for spatial leave-one-out experiments where
    the test set is an entire held-out region.

    oos_df and convergence_df use fold=0 throughout so they are compatible with
    the same diagnostic helpers used for CV results.

    Returns (trial_results_df, oos_predictions_df, convergence_df).
    """
    Path(results_folder).mkdir(parents=True, exist_ok=True)

    x_train = train_data[features].values
    y_train = train_data[target].values
    x_test = test_data[features].values
    y_test = test_data[target].values
    test_ids = test_data.index.tolist()

    lrs, subs, cols = _generate_random_params(n_optimization_rounds, random_seed)
    device = _resolve_device(use_gpu)

    all_trial_results: list[dict] = []
    all_predictions: list[pd.DataFrame] = []
    all_convergence: list[pd.DataFrame] = []
    eval_key = 'rmse'

    for trial in range(n_optimization_rounds):
        lr, ss, cs = lrs[trial], subs[trial], cols[trial]
        params = {
            'objective': loss,
            'eta': lr,
            'max_depth': 6,
            'subsample': ss,
            'colsample_bytree': cs,
            'seed': random_seed,
            'device': device,
            'sampling_method': 'gradient_based' if device == 'cuda' else 'uniform',
            'tree_method': 'hist',
            'validate_parameters': True,
        }

        preds, train_perf, test_perf, eval_key = _train_single_fold(
            x_train, x_test, y_train, y_test,
            params.copy(), loss, num_boost_rounds,
        )

        best_round = int(np.argmin(test_perf))
        best_perf = float(test_perf[best_round])

        all_trial_results.append({
            'trial': trial,
            f'test_{eval_key}_mean': best_perf,
            f'test_{eval_key}_stdev': 0.0,
            **{k: v for k, v in params.items() if k != 'quantile_alpha'},
        })
        all_predictions.append(pd.DataFrame({
            'predicted': preds,
            'actual': y_test,
            'gauge_id': test_ids,
            'trial': trial,
            'fold': 0,
        }))
        all_convergence.append(pd.DataFrame({
            'train': train_perf,
            'test': test_perf,
            'round': np.arange(len(train_perf)),
            'fold': 0,
            'trial': trial,
        }))

        if trial > 0 and trial % 10 == 0:
            print(f'  {trial}/{n_optimization_rounds} trials complete')

    result_df = pd.DataFrame(all_trial_results)
    all_predictions_df = pd.concat(all_predictions, ignore_index=True)
    all_convergence_df = pd.concat(all_convergence, ignore_index=True)

    preds_fname = f'{target}_{set_name}_{eval_key}_all_preds.csv'
    all_predictions_df.to_csv(Path(results_folder) / preds_fname, index=False)

    overall_mean = result_df[f'test_{eval_key}_mean'].mean()
    overall_std = result_df[f'test_{eval_key}_mean'].std()
    print(
        f'[{set_name}] {target}: '
        f'{overall_mean:.4f} +/- {overall_std:.4f} ({eval_key})'
    )

    return result_df, all_predictions_df, all_convergence_df


def compute_feature_importance(
    features: list[str],
    target: str,
    data: pd.DataFrame,
    params: dict,
    num_boost_rounds: int,
    loss: str,
) -> pd.DataFrame:
    """Train a full-data XGBoost model and return feature importance scores.

    Trains on the entire dataset (no CV) using the supplied hyperparameters.
    Returns a DataFrame with columns [feature, gain, weight, cover].
    Features absent from all split points receive a score of 0.
    """
    params = dict(params)
    x = data[features].values
    y = data[target].values

    if loss == 'reg:quantileerror':
        params['quantile_alpha'] = np.array([0.05, 0.5, 0.95])
        dtrain = xgb.QuantileDMatrix(x, label=y, feature_names=features)
    else:
        dtrain = xgb.DMatrix(x, label=y, feature_names=features)

    model = xgb.train(params, dtrain, num_boost_round=num_boost_rounds, verbose_eval=0)

    gain = model.get_score(importance_type='gain')
    weight = model.get_score(importance_type='weight')
    cover = model.get_score(importance_type='cover')

    rows = [
        {
            'feature': f,
            'gain': gain.get(f, 0.0),
            'weight': weight.get(f, 0.0),
            'cover': cover.get(f, 0.0),
        }
        for f in features
    ]
    return pd.DataFrame(rows)


def retrain_median_trial(
    features: list[str],
    target: str,
    train_data: pd.DataFrame,
    entry: dict,
    use_gpu: bool = True,
) -> tuple[xgb.Booster, int]:
    """Re-train XGBoost using the median-trial hyperparameters from a cached entry.

    The median trial is identified by sorting trials on their final-round test
    error and taking the middle index, matching the diagnostic convention used
    throughout this project.

    The number of boosting rounds is the round at which test loss was minimised,
    averaged across folds for the selected trial.

    Returns (booster, median_trial_index).
    """
    result_df = entry['all_results']
    conv_df = entry['convergence']
    loss = result_df['objective'].iloc[0]

    # Identify median trial by final-round test error
    ec = [c for c in result_df.columns if c.endswith('_mean') and 'test' in c][0]
    sorted_trials = result_df.sort_values(ec)
    median_trial_idx = int(sorted_trials.iloc[len(sorted_trials) // 2]['trial'])

    # Early-stop round: mean of per-fold argmin for the median trial
    trial_conv = conv_df[conv_df['trial'] == median_trial_idx]
    best_round = int(
        trial_conv.groupby('fold')['test']
        .apply(lambda s: int(s.idxmin()) - s.index[0])
        .mean()
        .round()
    ) + 1  # xgb num_boost_round is exclusive upper bound

    # Reconstruct hyperparameters from cached row
    row = result_df[result_df['trial'] == median_trial_idx].iloc[0]
    device = _resolve_device(use_gpu)
    params = {
        'objective': loss,
        'eta': float(row['eta']),
        'max_depth': int(row['max_depth']),
        'subsample': float(row['subsample']),
        'colsample_bytree': float(row['colsample_bytree']),
        'seed': int(row['seed']),
        'device': device,
        'sampling_method': 'gradient_based' if device == 'cuda' else 'uniform',
        'tree_method': 'hist',
        'validate_parameters': True,
    }

    x = train_data[features].fillna(0).values
    y = train_data[target].values

    if loss == 'reg:quantileerror':
        params['quantile_alpha'] = np.array([0.05, 0.5, 0.95])
        dtrain = xgb.QuantileDMatrix(x, label=y, feature_names=features)
    else:
        dtrain = xgb.DMatrix(x, label=y, feature_names=features)

    booster = xgb.train(params, dtrain, num_boost_round=best_round, verbose_eval=0)
    return booster, median_trial_idx
