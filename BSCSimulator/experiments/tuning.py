""" Bayesian optimization of the simulator parameters using emukit."""

import datetime
import os
from typing import Dict, List, Tuple, Union

import GPy
import numpy as np
import pandas as pd
from emukit.bayesian_optimization.loops import BayesianOptimizationLoop
from emukit.core import ContinuousParameter, ParameterSpace
from emukit.core.initial_designs.latin_design import LatinDesign
from emukit.core.loop import UserFunctionWrapper
from emukit.core.loop.stopping_conditions import FixedIterationsStoppingCondition
from emukit.model_wrappers import GPyModelWrapper

from BSCSimulator.experiments.allo_incidence import tuning


def bayes_opt_tuning(init_points_count=25, num_iterations=50, X_init=None, Y_init=None):
    space = ParameterSpace([ContinuousParameter(w,0,1) for w in ['immunogenicity', 'usability', 'substitutions', 'fifo']])
    
    lhs_design = LatinDesign(space)
    # init_points_count = 25
    if X_init is None:
        X_init = lhs_design.get_samples(init_points_count)
        Y_init = evaluator(X_init)
    func = UserFunctionWrapper(evaluator)
    
    gpy_model = GPy.models.GPRegression(X_init, Y_init, GPy.kern.Matern52(space.dimensionality, variance=1.0, ARD=True))
    gpy_model.optimize()
    model = GPyModelWrapper(gpy_model)
    
    bo_loop = BayesianOptimizationLoop(model=model, space=space)
    # num_iterations = 50
    stopping_condition = FixedIterationsStoppingCondition(num_iterations)
    
    bo_loop.run_loop(func, stopping_condition)
    
    results = bo_loop.get_results()
    
    results_df = pd.DataFrame(np.atleast_2d(np.hstack((results.minimum_location.flatten(), [results.minimum_value]))), columns=['immunogenicity', 'usability', 'substitutions', 'fifo', 'fitness'])
    
    points = np.hstack((bo_loop.loop_state.X, bo_loop.loop_state.Y))
    points_df = pd.DataFrame(points, columns=['immunogenicity', 'usability', 'substitutions', 'fifo', 'alloimmunisations'])
    
    now = datetime.datetime.now()
    folder = os.path.realpath('out/experiments/exp3/tuning/' + now.strftime('%Y%m%d'))
    os.makedirs(folder, exist_ok=True)
    results_df.to_csv(os.path.join(folder, now.strftime('%H-%M') +  '_tuning_results.tsv'), index=False, sep='\t')
    points_df.to_csv(os.path.join(folder, now.strftime('%H-%M') +  '_tuning_points.tsv'), index=False, sep='\t')
    
    
def evaluator(X: np.ndarray) -> np.ndarray:
    """Evaluate the simulator for a given set of parameters.
    
    :param X: numpy array of shape (n_points, n_params)
    :return: numpy array of shape (n_points, 1)
    """
    fitness = np.zeros((X.shape[0], 1))
    for i, x in enumerate(X):
        alloimmunisations = tuning(weights=x)
        fitness[i] = alloimmunisations.sum()
    return fitness
    

def unpack_previous_evaluations(files: Union[List, str, Tuple]) -> Dict:
    """Unpack the previous evaluations from the tuning points file.
    
    :param files: path to the tuning points file or list of paths
    :return dict: dict with keys 'X_init' and 'Y_init'
    """
    if isinstance(files, str):
        results_df = pd.read_csv(files, sep='\t')
        X_init = results_df[['immunogenicity', 'usability', 'substitutions', 'fifo']].to_numpy()
        Y_init = results_df[['alloimmunisations']].to_numpy()
    elif isinstance(files, (list, tuple)):
        all_X_init = []
        all_Y_init = []
        for file in files:
            results_df = pd.read_csv(file, sep='\t')
            all_X_init.append(results_df[['immunogenicity', 'usability', 'substitutions', 'fifo']].to_numpy())
            all_Y_init.append(results_df[['alloimmunisations']].to_numpy())
        X_init = np.vstack(all_X_init)
        Y_init = np.vstack(all_Y_init)
    result = {'X_init': X_init, 'Y_init': Y_init}
    return result
