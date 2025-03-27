#  Copyright (c) 2025.
#  by Yi GU <yi.gu@sinicx.com>,
#  OMRON SINIC X.
#  All rights reserved.
#  This file can not be copied and/or distributed
#  without the express permission of Yi GU.


import numpy as np
import copy
import polars as pl
from pathlib import Path
from typing import List, Union, Dict, Any
import sklearn
from sklearn.preprocessing import QuantileTransformer
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import KFold
import optuna
import functools
import joblib

from xmodules.tqdm import tqdm
from xmodules.multiprocessing_agent import MultiProcessingAgent
from xmodules.utils import os_utils

from xmodules.environment import Environment

from ..base_experiment import BaseExperiment


class TabularOptuna(BaseExperiment):
    def __init__(
            self,
            xenv: Environment,
            temp_dir: Path,
            optuna_n_cv_splits=10,
            optuna_n_trials=100,
            n_workers: int = 8,
            seed=831,
            data_root: Path = None,
    ) -> None:
        super().__init__(
            xenv=xenv, temp_dir=temp_dir)
        self._optuna_n_cv_splits = optuna_n_cv_splits
        self._optuna_n_trials = optuna_n_trials
        n_workers = min(n_workers, self._xenv.n_workers)
        self._n_workers = n_workers
        self._seed = seed
        if data_root is None:
            data_root = r'/data/docker_home/gu/data/nlst'
        data_root = os_utils.format_path_string(data_root)
        self._data_root = data_root

    def run(self) -> None:
        output_dir = self._xenv.output_dir / 'results'
        tabular_df_path = self._data_root / 'norm_tabular.xlsx'
        tabular_df = pl.read_excel(tabular_df_path)
        study = _optuna_optimize(
            tabular_df,
            n_trails=self._optuna_n_trials,
            cv=self._optuna_n_cv_splits,
            n_jobs=self._n_workers,
            random_state=self._seed,
        )
        output_dir.mkdir(parents=False, exist_ok=True)
        joblib.dump(study, output_dir / "study.pkl")


def _optuna_optimize(
        tabular_df: pl.DataFrame,
        n_trails=100, cv=5, n_jobs=8, random_state=831):
    feature_keys = [
        key for key in tabular_df.columns
        if key not in [
            'patient_id',
            'study_id',
            'series_id',
            'study_yr',
            'cancer_in_1',
            'cancer_in_2',
        ]
    ]

    x_values = tabular_df.select(feature_keys).to_numpy()
    y_values = tabular_df.select('cancer_in_2').to_numpy().squeeze()

    study = optuna.create_study(direction="maximize")
    optim_fun = functools.partial(
        _optuna_objective,
        x_values=x_values, y_values=y_values,
        cv=cv, n_jobs=None, random_state=random_state,
    )
    study.optimize(
        optim_fun, n_trials=n_trails, show_progress_bar=True, n_jobs=n_jobs)
    return study


def _optuna_objective(
        trial, x_values, y_values, cv=5, n_jobs=8, random_state=831):

    rf_max_depth = trial.suggest_int(
        "rf_max_depth", 2, 128, log=True)
    rf_n_estimators = trial.suggest_int(
        "rf_n_estimators", 2, 1000, log=True)
    classifier_obj = RandomForestClassifier(
        max_depth=rf_max_depth,
        n_estimators=rf_n_estimators,
        random_state=random_state,
    )

    score = sklearn.model_selection.cross_val_score(
        classifier_obj, x_values, y_values,
        n_jobs=n_jobs,
        cv=KFold(n_splits=cv, shuffle=True, random_state=random_state),
        scoring='roc_auc',
        verbose=True,
    )
    accuracy = score.mean()
    return accuracy