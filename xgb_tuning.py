"""
XGBoost Hyperparameter Tuning Script.

This script manages Optuna studies for tuning XGBoost parameters on galaxy catalogue data.
It defines objective functions, pruning callbacks, and custom metrics for both 
regression and classification tasks.
"""

import sys
import os
import pickle
import logging
import argparse
import xgboost as xgb
import optuna
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

# Try to import user utility
try:
    from data_utils import load_data
except ImportError:
    print("Warning: data_utils.load_data not found.")

# Constants
STUDY_PATH = '/home/z/Zekang.Zhang/optuna_study'
DEFAULT_DATA_PATH = '/project/ls-gruen/users/zekang.zhang/proj1_sims/smf50/'


class PruningCallback(xgb.callback.TrainingCallback):
    """Callback to prune unnecessary trials using Optuna."""
    
    def __init__(self, trial):
        self.trial = trial
    
    def after_iteration(self, model, epoch, evals_log) -> bool:
        """Report metric to Optuna and check for pruning condition."""
        # Assuming validation metric is stored in evals_log['test']['error']
        # Note: This dependence on specific metric key structure is fragile.
        try:
            # We need to know the metric name used in eval
            # usually it is the last item in the log
            metrics = list(evals_log['test'].keys())
            if not metrics:
                return False
            metric_name = metrics[0] 
            score = evals_log['test'][metric_name][epoch][0] # Adjust index if needed
            
            self.trial.report(score, epoch)
            
            if self.trial.should_prune():
                raise optuna.TrialPruned()
        except KeyError:
            pass
            
        return False


def regulation_obj(eval_loss, train_loss, direction, alpha):
    """Calculate regularized objective to penalize overfitting."""
    if direction == 'maximize':
        alpha *= -1.
    objective_value = eval_loss + alpha * np.abs(train_loss - eval_loss)
    return objective_value


def objective(trial, objective_param, metric_name, direction, train_data, test_data, custom_metric=None, alpha=0.6):
    """Optuna objective function."""
    
    if direction not in ['maximize', 'minimize']:
        raise ValueError("'direction' should be either 'maximize' or 'minimize'.")
    
    DMtrain, DMtest = train_data, test_data
    
    # Hyperparameters search space
    param = {
        "n_jobs": -1,
        "device": 'cuda',
        "booster": 'gbtree',
        "verbosity": 0,
        "objective": objective_param,
        "subsample": trial.suggest_float("subsample", 0., 1.),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0., 1.),
        "learning_rate": trial.suggest_float("learning_rate", 1e-4, 0.2, log=True),
        "max_depth": trial.suggest_int("max_depth", 2, 30),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 200),
    }
    
    if custom_metric:
        param['disable_default_eval_metric'] = 1
    
    evals_result = {}
    
    # Training
    bst = xgb.train(
        param, 
        DMtrain, 
        evals=[(DMtrain, "train"), (DMtest, "eval")], 
        evals_result=evals_result,
        num_boost_round=1000, 
        early_stopping_rounds=20, 
        verbose_eval=False, # Reduce verbosity
        custom_metric=custom_metric,
        maximize=(direction == 'maximize')
    )
    
    # Calculate Objective
    # Note: validation metric key depends on metric_name
    eval_loss = evals_result['eval'][metric_name][-1]
    train_loss = evals_result['train'][metric_name][-1]
    
    return regulation_obj(eval_loss, train_loss, direction, alpha=alpha)


def main():
    parser = argparse.ArgumentParser(description="XGBoost Tuning Script")
    parser.add_argument('--task', type=str, default='regression', choices=['regression', 'classification'], help='Task type')
    parser.add_argument('--path', type=str, default=DEFAULT_DATA_PATH, help='Data Path')
    parser.add_argument('--study_name', type=str, default=None, help='Override study name')
    parser.add_argument('--n_trials', type=int, default=200, help='Number of trials')
    
    args = parser.parse_args()
    
    task = args.task
    path = args.path
    
    # Task Configuration
    if task == 'classification':
        suffix = "study-smf50-rescaled-neighbor" # or whatever user wants default
        study_direction = 'minimize'
        
        data_file = os.path.join(path, 'detection_catalogue_train.feather')
        features = ['Re_input_p_scaled', 'Re_input_s_scaled',
                    'r_input_p_scaled', 'r_input_s_scaled',
                    'sersic_n_input_p', 'sersic_n_input_s',
                    'distance_scaled']
        target_name = 'detected'
        
        # Load Data
        x, y = load_data(
            data_file, target_name, 
            normalized=False, rescaled=True, shear=None,
            select_cuts=[[18, 26], [18, 26], [0.1, 1.5], [0.1, 1.5], [0, 5]]
        )
        
        objective_param = 'binary:logistic'
        metric_name = "logloss"
        custom_metric = None
        
    elif task == 'regression':
        suffix = "study-smf50-rescaled-normalized-test"
        study_direction = 'maximize'
        
        data_file = os.path.join(path, 'response_catalogue_train_ratiocut.feather')
        features = ['Re_input_p_scaled', 'Re_input_s_scaled',
                    'r_input_p_scaled', 'r_input_s_scaled',
                    'sersic_n_input_p', 'sersic_n_input_s',
                    'distance_scaled']
        target_name = 'delta_et1'
        
        # Load Data
        x, y = load_data(
            data_file, target_name, 
            normalized=True, rescaled=True, shear=0.1,
            select_cuts=[[18, 26], [18, 26], [0.1, 1.5], [0.1, 1.5], [0, 7]]
        )
        
        objective_param = 'reg:squarederror'
        metric_name = "r2"
        custom_metric = lambda predt, dtrain: (metric_name, r2_score(dtrain.get_label(), predt))
        
    else:
        print("Unknown task")
        return

    alpha = 0.6
    
    # Split Data
    x_train, x_test, y_train, y_test = train_test_split(x[features], y, test_size=0.2, random_state=123)
    DMtrain = xgb.DMatrix(x_train, y_train)
    DMtest = xgb.DMatrix(x_test, y_test)
    del x, y, x_train, y_train, x_test, y_test
    
    # Optuna Setup
    if args.study_name:
        study_name = args.study_name
    else:
        study_name = f"{task}-{suffix}"
        
    storage_name = f"sqlite:///{STUDY_PATH}/{study_name}.db"
    os.makedirs(STUDY_PATH, exist_ok=True)
    
    resume = False # Configurable?
    picker_path = os.path.join(STUDY_PATH, f"{task}-sampler-{suffix}.pkl")
    
    if os.path.exists(picker_path) and resume:
        with open(picker_path, 'rb') as f:
            sampler = pickle.load(f)
    else:
        sampler = optuna.samplers.TPESampler(multivariate=True, group=True, n_startup_trials=20)
    
    study = optuna.create_study(
        study_name=study_name, storage=storage_name, load_if_exists=resume,
        direction=study_direction, sampler=sampler
    )
    
    print(f"Starting {args.n_trials} trials for study {study_name}...")
    
    # Optimization
    study.optimize(
        lambda trial: objective(
            trial, objective_param, metric_name, study_direction, 
            DMtrain, DMtest, custom_metric=custom_metric, alpha=alpha
        ), 
        n_trials=args.n_trials, n_jobs=1, show_progress_bar=True, gc_after_trial=True
    )
    
    # Save Sampler
    with open(picker_path, "wb") as fout:
        pickle.dump(study.sampler, fout)
    print("Study completed.")

if __name__ == "__main__":
    main()