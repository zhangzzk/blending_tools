import xgboost as xgb

from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score#, balanced_accuracy_score

import optuna
import logging, sys, os

import pickle
import pandas as pd
import numpy as np

from data_utils import load_data




class PruningCallback(xgb.callback.TrainingCallback):
    '''Prune unnecessary trials that don't look good.'''
    
    def __init__(self, trial):
        
        self.trial = trial
    
    def after_iteration(
        self, model, epoch, evals_log
    ) -> bool:
        """Report and check if pruning"""
        # print(epoch,evals_log['test']['error'][epoch][0])
        self.trial.report(evals_log['test']['error'][epoch][0], epoch)
        
        if self.trial.should_prune():
            # print('Trial Pruned')
            raise optuna.TrialPruned()
            return True
        
        return False
    

def objective(trial, objective_param, metric_name, direction, custom_metric=None):
    '''The objective function for Optuna to evaluate hyper parameters.'''

    if direction not in ['maximize','minimize']:
        raise ValueError("'direction' should be either 'maximize' or 'minimize'.")
    
    # hyper paramaters
    param = {"n_jobs": -1, 'device': 'cuda',
         "booster": 'gbtree', "verbosity": 0, 'objective': objective_param,
         # "gamma": trial.suggest_int("gamma", 0, 30),
         "subsample":trial.suggest_float("subsample", 0., 1.), "colsample_bytree": trial.suggest_float("colsample_bytree", 0., 1.),
         "learning_rate": trial.suggest_float("learning_rate", 1e-4, 0.2,  log=True), 
         "max_depth": trial.suggest_int("max_depth", 2, 30),  
         "min_child_weight": trial.suggest_int("min_child_weight", 1, 200),}
    
    # Custom callback function for Optuna pruning
    # pruning = PruningCallback(trial)
    
    # Metric selection
    if custom_metric:
        param['disable_default_eval_metric'] = 1
    
    # if cv takes up too much memery
    evals_result = {}
    bst = xgb.train(param, DMtrain, 
                evals=[(DMtrain, "train"),(DMtest, "eval")], 
                evals_result=evals_result,
                num_boost_round=1000, early_stopping_rounds=20, verbose_eval=50,
                custom_metric=custom_metric,
                maximize=(direction=='maximize'))
    return regulation_obj(evals_result['eval'].get(metric_name)[-1],
                          evals_result['train'].get(metric_name)[-1],
                          direction, alpha=alpha)

def regulation_obj(eval_loss, train_loss, direction, alpha):
    if direction == 'maximize':
        alpha *= -1.
    objective_value = eval_loss + alpha * np.abs(train_loss - eval_loss)
    return objective_value


if __name__ == "__main__":
    
    study_path = '/home/z/Zekang.Zhang/optuna_study'
    path = '/project/ls-gruen/users/zekang.zhang/proj1_sims/smf50/'
    task = 'regression' # classification or regression
    suffix = "study-smf50-rescaled-normalized-test"
    study_direction = 'maximize' # maximize or minimize
    # task = 'classification' # classification or regression
    # suffix = "study-smf50-rescaled-neighbor"
    # study_direction = 'minimize' # maximize or minimize

    if task == 'classification':
        data_path = os.path.join(path, 'detection_catalogue_train.feather')
        
        # input features
        features = ['Re_input_p_scaled','Re_input_s_scaled',
                    'r_input_p_scaled','r_input_s_scaled',
                    'sersic_n_input_p','sersic_n_input_s',
                    'distance_scaled']
        # features = ['Re_input_p_scaled','r_input_p_scaled','sersic_n_input_p']
        target_name = 'detected'
        
        x,y = load_data(data_path, target_name, normalized=False, rescaled=True, shear=None,select_cuts=[[18,26],[18,26],[0.1,1.5],[0.1,1.5],[0,5]])
        objective_param = 'binary:logistic'
        metric_name = "logloss" # any made-up name consistent with your custom_metric or "logloss" as in xgb.metrics
        # custom_metric = lambda predt, dtrain: (metric_name, balanced_accuracy_score(dtrain.get_label(), np.round(predt).astype(int)))
        custom_metric = None
        
    elif task == 'regression':
        data_path = os.path.join(path, 'response_catalogue_train_ratiocut.feather')
        
        # input features for training
        features = ['Re_input_p_scaled','Re_input_s_scaled',
                    'r_input_p_scaled','r_input_s_scaled',
                    'sersic_n_input_p','sersic_n_input_s',
                    'distance_scaled']
        target_name = 'delta_et1'
        
        x,y = load_data(data_path, target_name, normalized=True, rescaled=True, shear=0.1,select_cuts=[[18,26],[18,26],[0.1,1.5],[0.1,1.5],[0,7]])
        objective_param = 'reg:squarederror' # will be disbled anyway if using custom_metric
        metric_name = "r2" # any made-up name consistent with your custom_metric or "rmse" as in xgb.metrics
        custom_metric = lambda predt, dtrain: (metric_name, r2_score(dtrain.get_label(), predt))
        # custom_metric = None
        
    else:
        raise Exception("Wrong task!")
        
    # -------

    alpha = 0.6 # regulation

    x_train, x_test, y_train, y_test = train_test_split(x[features], y, test_size = 0.2, random_state = 123)
    DMtrain = xgb.DMatrix(x_train, y_train)
    DMtest = xgb.DMatrix(x_test, y_test)
    del x,y,x_train,y_train,x_test,y_test
    
    # Add stream handler of stdout to show the messages
    # optuna.logging.get_logger("optuna").addHandler(logging.StreamHandler(sys.stdout))
    # optuna.logging.set_verbosity(optuna.logging.ERROR)
    
    study_name = "%s-%s"%(task,suffix)  # Unique identifier of the study.
    storage_name = "sqlite:///{}/{}.db".format(study_path, study_name)
    
    # Optuna sampler
    resume = False
    if not resume:
        # sampler = optuna.samplers.GPSampler(seed=0, n_startup_trials=20, deterministic_objective=False)
        sampler = optuna.samplers.TPESampler(multivariate=True, group=True, n_startup_trials=20)
    else:
        sampler = pickle.load(open(os.path.join(study_path,"%s-sampler-%s.pkl"%(task,suffix)), "rb"))
    
    # Baysian Tuning
    study = optuna.create_study(study_name=study_name, storage=storage_name, load_if_exists=resume,
                                direction=study_direction, sampler=sampler, pruner=None)
    study.optimize(lambda trial: objective(trial, objective_param, metric_name, study_direction, custom_metric=custom_metric), 
                   n_trials=200, n_jobs=1, show_progress_bar=True, gc_after_trial=True)
    
    # Save the sampler with pickle to be loaded later.
    with open(os.path.join(study_path,"%s-sampler-%s.pkl"%(task,suffix)), "wb") as fout:
        pickle.dump(study.sampler, fout)
    