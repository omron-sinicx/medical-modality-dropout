#  Copyright (c) 2025.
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
from xmodules.utils import os_utils
from xmodules.multiprocessing_agent import MultiProcessingAgent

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
            data_root: Path = None,
    ):
        super().__init__(
            xenv=xenv, temp_dir=temp_dir)
        self._n_workers = min(n_workers, self._xenv.n_workers)
        os.environ['NUMEXPR_MAX_THREADS'] = str(self._n_workers)

        _logger.info(
            f'Using {self._n_workers} workers. ({self._xenv.n_workers} available)')
        self._seed = seed

        if data_root is None:
            data_root = r'/data/docker_home/gu/data/nlst'
        data_root = os_utils.format_path_string(data_root)
        self._data_root = data_root
        self._debug = debug

        if self._debug:
            _logger.info('Running in debug mode.')

        self._n_background_samples = n_background_samples

    def run(self) -> None:
        tabular_df_path = self._data_root / 'norm_tabular.xlsx'
        data_split_path = self._data_root / 'split_data_20250113.json'
        study_load_path = self._data_root / 'study.pkl'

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
            if key not in [
                'patient_id',
                'study_id',
                'series_id',
                'study_yr',
                'cancer_in_1',
                'cancer_in_2',
            ]
        ]

        if self._debug:
            feature_keys = random.sample(feature_keys, 5)


        args = []
        for fold in data_split:
            train_patient_ids = (
                    data_split[fold]['train'] + data_split[fold]['val'])
            test_patient_ids = data_split[fold]['test']
            args.append((
                tabular_df,
                train_patient_ids,
                test_patient_ids,
                feature_keys,
                self._n_background_samples,
                self._seed,
                clf,
            ))

        iterator = MultiProcessingAgent(contex='spawn').run(
            args=args,
            func=_calc_shap_values,
            n_workers=self._n_workers,
            progress_bar=False,
        )

        dataset_shape_values = []
        dataset_patient_ids = []
        dataset_study_ids = []
        dataset_series_ids = []

        for (patient_ids_test,  study_ids_test, series_ids_test, shap_values) in iterator:
            dataset_patient_ids.append(patient_ids_test)
            dataset_study_ids.append(study_ids_test)
            dataset_series_ids.append(series_ids_test)
            dataset_shape_values.append(shap_values)

        # (N, C, 2)
        dataset_shape_values = np.concatenate(
            dataset_shape_values, axis=0)
        _logger.info(f'shape values {dataset_shape_values.shape}.')
        # (N,)
        dataset_patient_ids = np.concatenate(
            dataset_patient_ids, axis=0)
        dataset_study_ids = np.concatenate(
            dataset_study_ids, axis=0)
        dataset_series_ids = np.concatenate(
            dataset_series_ids, axis=0)

        save_path = self._xenv.output_dir / 'shap_values.npz'
        _logger.info(f'Saving SHAP values to {save_path}')
        np.savez(
            save_path,
            patient_ids=dataset_patient_ids,
            study_ids=dataset_study_ids,
            series_ids=dataset_series_ids,
            feature_names=feature_keys,
            shap_values=dataset_shape_values,
        )

        return

        dataset_shape_values = []
        dataset_patient_ids = []
        dataset_study_ids = []
        dataset_series_ids = []
        for fold in data_split:
            _logger.info(
                f'Process fold {int(fold) + 1}/{len(data_split)}.')
            train_patient_ids = (
                    data_split[fold]['train'] + data_split[fold]['val'])
            test_patient_ids = data_split[fold]['test']
            train_patient_ids = np.asarray(train_patient_ids).astype(
                int, copy=False)
            test_patient_ids = np.asarray(test_patient_ids).astype(
                int, copy=False)
            train_tabular_df = tabular_df.filter(
                tabular_df['patient_id'].is_in(train_patient_ids))
            test_tabular_df = tabular_df.filter(
                tabular_df['patient_id'].is_in(test_patient_ids))

            if self._debug:
                train_tabular_df = train_tabular_df.sample(10)
                test_tabular_df = test_tabular_df.sample(10)

            x_train = train_tabular_df.select(
                feature_keys).to_numpy()
            y_train = train_tabular_df.select(
                'cancer_in_2').to_numpy().squeeze()

            x_test = test_tabular_df.select(
                feature_keys).to_numpy()
            y_test = test_tabular_df.select(
                'cancer_in_2').to_numpy().squeeze()
            patient_ids_test = test_tabular_df.select(
                'patient_id').to_numpy().squeeze().astype(int, copy=False)
            study_ids_test = test_tabular_df.select(
                'study_id').to_numpy().squeeze()
            series_ids_test = test_tabular_df.select(
                'series_id').to_numpy().squeeze()
            x_train = x_train.astype(np.float32, copy=False)
            y_train = y_train.astype(np.float32, copy=False)
            x_test = x_test.astype(np.float32, copy=False)
            y_test = y_test.astype(np.float32, copy=False)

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
            log_level = logging.getLogger().level
            logging.getLogger().setLevel(logging.WARNING)
            explainer = shap.KernelExplainer(
                clf.predict_proba, background_data)
            shap_values = explainer.shap_values(x_test)
            logging.getLogger().setLevel(log_level)

            dataset_patient_ids.append(patient_ids_test)
            dataset_study_ids.append(study_ids_test)
            dataset_series_ids.append(series_ids_test)
            dataset_shape_values.append(shap_values)

        # (N, C, 2)
        dataset_shape_values = np.concatenate(
            dataset_shape_values, axis=0)
        _logger.info(f'shape values {dataset_shape_values.shape}.')
        # (N,)
        dataset_patient_ids = np.concatenate(
            dataset_patient_ids, axis=0)
        dataset_study_ids = np.concatenate(
            dataset_study_ids, axis=0)
        dataset_series_ids = np.concatenate(
            dataset_series_ids, axis=0)

        save_path = self._xenv.output_dir / 'shap_values.npz'
        _logger.info(f'Saving SHAP values to {save_path}')
        np.savez(
            save_path,
            patient_ids=dataset_patient_ids,
            study_ids=dataset_study_ids,
            series_ids=dataset_series_ids,
            feature_names=feature_keys,
            shap_values=dataset_shape_values,
        )

def _calc_shap_values(
        tabular_df,
        train_patient_ids,
        test_patient_ids,
        feature_keys,
        n_background_samples,
        seed,
        clf
):
    train_tabular_df = tabular_df.filter(
        tabular_df['patient_id'].is_in(train_patient_ids))
    test_tabular_df = tabular_df.filter(
        tabular_df['patient_id'].is_in(test_patient_ids))
    x_train = train_tabular_df.select(
        feature_keys).to_numpy()
    y_train = train_tabular_df.select(
        'cancer_in_2').to_numpy().squeeze()
    x_test = test_tabular_df.select(
        feature_keys).to_numpy()
    y_test = test_tabular_df.select(
        'cancer_in_2').to_numpy().squeeze()
    patient_ids_test = test_tabular_df.select(
        'patient_id').to_numpy().squeeze().astype(int, copy=False)
    study_ids_test = test_tabular_df.select(
        'study_id').to_numpy().squeeze()
    series_ids_test = test_tabular_df.select(
        'series_id').to_numpy().squeeze()
    x_train = x_train.astype(np.float32, copy=False)
    y_train = y_train.astype(np.float32, copy=False)
    x_test = x_test.astype(np.float32, copy=False)
    y_test = y_test.astype(np.float32, copy=False)

    clf: Union[RandomForestClassifier, Any] = sklearn.base.clone(clf)
    clf.fit(x_train, y_train)

    if len(x_train) > n_background_samples:
        _logger.info(f'Sample background data {x_train.shape}.')
        background_data = shap.sample(
            x_train,
            n_background_samples,
            random_state=seed,
        )
    else:
        background_data = x_train

    log_level = logging.getLogger().level
    logging.getLogger().setLevel(logging.WARNING)
    explainer = shap.KernelExplainer(
        clf.predict_proba, background_data)
    shap_values = explainer.shap_values(x_test)
    logging.getLogger().setLevel(log_level)

    return (
        patient_ids_test,
        study_ids_test,
        series_ids_test,
        shap_values,
    )