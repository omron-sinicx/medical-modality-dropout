#  Copyright (c) 2024.
#  by Yi GU <yi.gu@sinicx.com>,
#  OMRON SINIC X.
#  All rights reserved.
#  This file can not be copied and/or distributed
#  without the express permission of Yi GU.

import logging
import numpy as np
import polars as pl
from pathlib import Path
from typing import  Union, Any
import sklearn
from sklearn.ensemble import RandomForestClassifier
import optuna
import joblib
import json
import shap
import random
import os
import numpy.typing as npt

from xmodules.environment import Environment

from ..base_experiment import BaseExperiment

_logger = logging.getLogger(__name__)


class CalcTabularSHAP(BaseExperiment):
    def __init__(
            self,
            xenv: Environment,
            temp_dir: Path,
            seed=831,
            debug=False,
            n_workers=8,
            n_background_samples=100,
    ):
        super().__init__(
            xenv=xenv, temp_dir=temp_dir)
        self._n_workers = min(n_workers, self._xenv.n_workers)
        os.environ['NUMEXPR_MAX_THREADS'] = str(self._n_workers)

        _logger.info(
            f'Using {self._n_workers} workers. ({self._xenv.n_workers} available)')
        self._seed = seed
        self._data_root = Path(
            "/data/share/datasets/stanford AIMI")
        self._info_root = Path(
            "/data/docker_home/gu/data/stanford_aimi")
        self._debug = debug

        if self._debug:
            _logger.info('Running in debug mode.')

        self._n_background_samples = n_background_samples

    def run(self) -> None:
        info_root = self._info_root
        tabular_data_root = info_root / 'tabular_data'
        data_split_path = info_root / 'split_data_20241125.json'
        study_load_path = tabular_data_root / 'study.pkl'
        tabular_df_path = tabular_data_root / 'norm_clean_tabular_data.xlsx'

        with data_split_path.open('r') as f:
            data_split = json.load(f)

        study: optuna.Study = joblib.load(study_load_path)
        clf = RandomForestClassifier(
            max_depth=study.best_trial.params['rf_max_depth'],
            n_estimators=study.best_trial.params['rf_n_estimators'],
        )
        del study

        tabular_df = pl.read_excel(tabular_df_path)
        feature_keys = [
            key for key in tabular_df.columns
            if key not in ['study_num', 'label']
        ]

        if self._debug:
            feature_keys = random.sample(feature_keys, 5)

        dataset_shape_values = []
        dataset_study_nums = []
        for fold in data_split:
            _logger.info(
                f'Process fold {int(fold) + 1}/{len(data_split)}.')
            train_study_nums = (
                    data_split[fold]['train'] + data_split[fold]['val'])
            test_study_nums = data_split[fold]['test']
            train_study_nums = np.asarray(train_study_nums).astype(
                int, copy=False)
            test_study_nums = np.asarray(test_study_nums).astype(
                int, copy=False)
            train_tabular_df = tabular_df.filter(
                tabular_df['study_num'].is_in(train_study_nums))
            test_tabular_df = tabular_df.filter(
                tabular_df['study_num'].is_in(test_study_nums))

            if self._debug:
                train_tabular_df = train_tabular_df.sample(10)
                test_tabular_df = test_tabular_df.sample(10)

            x_train = train_tabular_df.select(
                feature_keys).to_numpy()
            y_train = train_tabular_df.select(
                'label').to_numpy().squeeze()

            x_test = test_tabular_df.select(
                feature_keys).to_numpy()
            y_test = test_tabular_df.select(
                'label').to_numpy().squeeze()
            study_nums_test = test_tabular_df.select(
                'study_num').to_numpy().squeeze().astype(int, copy=False)

            x_train = x_train.astype(np.float32, copy=False)
            y_train = y_train.astype(np.float32, copy=False)
            x_test = x_test.astype(np.float32, copy=False)
            y_test = y_test.astype(np.float32, copy=False)

            x_train, y_train = _remove_duplicated_rows(x_train, y_train)

            clf: Union[RandomForestClassifier, Any] = sklearn.base.clone(clf)
            clf.fit(x_train, y_train)

            if len(x_train) > self._n_background_samples:
                _logger.info(f'Sample background data {x_train.shape}.')
                background_data = shap.sample(
                    x_train,
                    self._n_background_samples,
                    random_state=self._seed,
                )
            else:
                background_data = x_train
            explainer = shap.KernelExplainer(
                clf.predict_proba, background_data)
            shap_values = explainer.shap_values(x_test)

            dataset_study_nums.append(study_nums_test)
            dataset_shape_values.append(shap_values)

        # (N, C, 2)
        dataset_shape_values = np.concatenate(
            dataset_shape_values, axis=0)
        _logger.info(f'shape values {dataset_shape_values.shape}.')
        # (N,)
        dataset_study_nums = np.concatenate(
            dataset_study_nums, axis=0)

        save_path = self._xenv.output_dir / 'shap_values.npz'
        _logger.info(f'Saving SHAP values to {save_path}')
        np.savez(
            save_path,
            study_nums=dataset_study_nums,
            feature_names=feature_keys,
            shap_values=dataset_shape_values,
        )

def _remove_duplicated_rows(x: npt.NDArray, y: npt.NDArray):
    #  x: (N, C), y: (N,)
    unique_x, unique_indices = np.unique(
        x, axis=0, return_index=True)
    unique_y = y[unique_indices]
    return unique_x, unique_y