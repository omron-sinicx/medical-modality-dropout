#  Copyright (c) 2025.
#  by Yi GU <yi.gu@sinicx.com>,
#  OMRON SINIC X.
#  All rights reserved.
#  This file can not be copied and/or distributed
#  without the express permission of Yi GU.

import json
import functools
from pathlib import Path
import polars as pl
import numpy as np
import numpy.typing as npt
from abc import ABC, abstractmethod
import logging
from typing import Literal

from sklearn.linear_model import ElasticNet
import optuna
from sklearn.metrics import roc_auc_score
import joblib

from xmodules.utils import os_utils
from xmodules.utils.typing import TypePathLike
from xmodules.environment import Environment


from ...base_experiment import BaseExperiment
from ...core.data.stanford_aimi.tabular import (
    _read_cont_cat_tabular_key_table)
from ...core.models.tabular_classification.tabular_classification import (
    BaseBinaryClassificationTest)

class BaseTrainTabENet(BaseExperiment, ABC):
    def __init__(
            self,
            xenv: Environment,
            temp_dir: Path,
            n_trails: int = 1024,
            n_workers: int = 8,
            seed: int = 831,
    ):
        super().__init__(xenv=xenv, temp_dir=temp_dir)
        n_workers = min(n_workers, self._xenv.n_workers)
        self._n_workers = n_workers
        self._n_trails = n_trails
        self._seed = seed

    def run(self):
        fold = self._xenv.split_fold
        train_data = self._load_data(mode='train')
        train_xs = train_data['feats']
        train_ys = train_data['labels']
        del train_data
        val_data = self._load_data(mode='val')
        val_xs = val_data['feats']
        val_ys = val_data['labels']
        train_xs = train_xs.astype(np.float32, copy=False)
        train_ys = train_ys.astype(np.float32, copy=False)
        val_xs = val_xs.astype(np.float32, copy=False)
        val_ys = val_ys.astype(np.float32, copy=False)
        study = _optuna_optimize(
            train_xs,
            train_ys,
            val_xs,
            val_ys,
            self._n_trails,
            self._n_workers,
            random_state=self._seed,
        )
        output_dir = self._xenv.output_dir / str(fold)
        output_dir.mkdir(parents=False, exist_ok=True)
        joblib.dump(study, output_dir / f"study.pkl")

        clf = ElasticNet(
            alpha=study.best_trial.params['alpha'],
            l1_ratio=study.best_trial.params['l1_ratio'],
            random_state=self._seed,
            max_iter=10000,
        )
        del study

        clf.fit(train_xs, train_ys)
        joblib.dump(clf, output_dir / f"model.pkl")

    @abstractmethod
    def _load_data(self, mode: str):
        raise NotImplementedError


class SAIMITrainTabENet(BaseTrainTabENet):
    def __init__(
            self,
            xenv: Environment,
            temp_dir: Path,
            top_k: int,
            info_dir = '/data/docker_home/gu/data/stanford_aimi',
            n_trails: int = 1024,
            n_workers: int = 8,
    ):
        super().__init__(
            xenv=xenv,
            temp_dir=temp_dir,
            n_trails=n_trails,
            n_workers=n_workers,
        )
        self._info_dir = os_utils.format_path_string(info_dir)
        self._top_k = top_k

    def _load_data(self, mode:str):
        return _load_saimi_data(
            self._info_dir, self._top_k, mode, self._xenv.split_fold)


def _load_saimi_data(info_dir, top_k, mode, split_fold):
    cross_val_load_path = info_dir / 'split_data_20241125.json'
    tabular_dir = info_dir / 'tabular_data'
    tabular_key_table_path = (
            tabular_dir / 'clean_tabular_keys_with_shap.xlsx')
    tabular_data_path = (tabular_dir / 'clean_tabular_data.xlsx')
    with cross_val_load_path.open('r') as f:
        split_data = json.load(f)[str(split_fold)]
    valid_study_nums = split_data[mode]
    del split_data

    tabular_df = pl.read_excel(tabular_data_path).filter(
        pl.col('study_num').is_in(valid_study_nums))
    read_fun = _read_cont_cat_tabular_key_table
    cont_tabular_key_df, cat_tabular_key_df = read_fun(
        tabular_key_table_path, top_k)
    cont_keys = None
    cat_keys = None
    if len(cont_tabular_key_df) > 0:
        cont_keys = cont_tabular_key_df.select(
            'key').to_series().to_list()
    if len(cat_tabular_key_df) > 0:
        cat_keys = cat_tabular_key_df.select(
            'key').to_series().to_list()
    assert cont_keys is not None or cat_keys is not None

    feats = _get_feats_from_table(tabular_df, cont_keys, cat_keys)
    labels = tabular_df.select(
        'label').to_series().to_numpy()
    study_nums = tabular_df.select(
        'study_num').to_series().to_numpy()

    return {
        'feats': feats,
        'labels': labels,
        'study_nums': study_nums,
    }

def _get_feats_from_table(
        tab_df, cont_keys=None, cat_keys=None):
    feats = []
    if cont_keys is not None:
        # (N, C1)
        cont_feats = tab_df.select(
            cont_keys).to_numpy().astype(np.float64, copy=False)
        feats.append(cont_feats)
        del cont_feats
    if cat_keys is not None:
        # (N, C2)
        cat_feats = tab_df.select(
            cat_keys).to_numpy().astype(np.float64, copy=False)
        feats.append(cat_feats)
        del cat_feats
    assert len(feats) > 0
    if len(feats) > 1:
        feats = np.concatenate(feats, axis=1)
    elif len(feats) == 1:
        feats = feats[0]
    else:
        raise ValueError('No features found')
    return feats



def _optuna_optimize(
        train_xs: npt.NDArray,  # (N1, C)
        train_ys: npt.NDArray,  # (N1,)
        valid_xs: npt.NDArray,  # (N2, C)
        valid_ys: npt.NDArray,  # (N2,)
        n_trails: int,
        n_jobs: int,
        random_state: int = 831,
):
    study = optuna.create_study(direction='maximize')
    optim_fun = functools.partial(
        _optuna_objective,
        train_xs=train_xs,
        train_ys=train_ys,
        valid_xs=valid_xs,
        valid_ys=valid_ys,
        random_state=random_state,
    )
    log_level = logging.getLogger().level
    logging.getLogger().setLevel(logging.WARNING)
    study.optimize(
        optim_fun,
        n_trials=n_trails,
        show_progress_bar=True,
        n_jobs=n_jobs,
    )
    logging.getLogger().setLevel(log_level)
    return study


def _optuna_objective(
        trial: optuna.Trial,
        train_xs: npt.NDArray,  # (N1, C)
        train_ys: npt.NDArray,  # (N1,)
        valid_xs: npt.NDArray,  # (N2, C)
        valid_ys: npt.NDArray,  # (N2,)
        random_state: int = 831,
):
    enet_alpha = trial.suggest_float(
        'alpha', 1e-15, 1.0, log=True)
    enet_l1_ratio = trial.suggest_float(
        'l1_ratio', 1e-15, 1.0, log=True)

    model = ElasticNet(
        alpha=enet_alpha,
        l1_ratio=enet_l1_ratio,
        random_state=random_state,
        max_iter=10000,
    )
    model.fit(train_xs, train_ys)
    pred_valid_ys = model.predict(valid_xs).clip(0., 1.)  # (N2, )
    score = roc_auc_score(valid_ys, pred_valid_ys)
    return score


class BaseTestTabENet(BaseExperiment, ABC):
    def __init__(
            self,
            xenv: Environment,
            temp_dir: Path,
            pretrain_load_dir: TypePathLike,
            n_workers: int = 8,
    ):
        super().__init__(
            xenv=xenv, temp_dir=temp_dir)
        pretrain_load_dir = os_utils.format_path_string(
            pretrain_load_dir) / str(self._xenv.split_fold)
        pretrain_load_path = pretrain_load_dir / 'model.pkl'
        clf = joblib.load(pretrain_load_path)
        self._clf = clf

        n_workers = min(n_workers, self._xenv.n_workers)
        self._n_workers = n_workers

    @abstractmethod
    def _infer_dataset(self, mode: Literal['train', 'val', 'test']):
        raise NotImplementedError

    def run(self) -> None:
        split_fold = self._xenv.split_fold
        output_dir = self._xenv.output_dir / 'results'
        output_dir.mkdir(parents=False, exist_ok=True)

        val_df = self._infer_dataset('val')
        test_df = self._infer_dataset('test')

        val_th_df = BaseBinaryClassificationTest._calc_th_score(
            val_df,
            desc='Calculating thresholds scores',
            n_workers=self._n_workers,
        )

        test_df.write_excel(
            output_dir / f'test_f{split_fold}.xlsx')
        val_df.write_excel(
            output_dir / f'val_f{split_fold}.xlsx')
        val_th_df.write_excel(
            output_dir / f'val_th_f{split_fold}.xlsx')

        calib_test_df, calib_val_df = BaseBinaryClassificationTest._calibrate(
            test_df, val_df)
        calib_val_th_df = BaseBinaryClassificationTest._calc_th_score(
            calib_val_df,
            desc='Calculating thresholds scores',
            n_workers=self._n_workers,
        )

        calib_test_df.write_excel(
            output_dir
            / f'calib_test_f{split_fold}.xlsx'
        )
        calib_val_th_df.write_excel(
            output_dir
            / f'calib_val_th_f{split_fold}.xlsx'
        )

class SAIMITestTabENet(BaseTestTabENet):
    def __init__(
            self,
            xenv: Environment,
            temp_dir: Path,
            info_dir: TypePathLike,
            top_k: int,
            pretrain_load_dir: TypePathLike,
            n_workers: int = 8,
    ):
        super().__init__(
            xenv=xenv,
            temp_dir=temp_dir,
            pretrain_load_dir=pretrain_load_dir,
            n_workers=n_workers,
        )
        self._info_dir = os_utils.format_path_string(info_dir)
        self._top_k = top_k

    def _infer_dataset(self, mode: Literal['train', 'val', 'test']):
        data = _load_saimi_data(
            self._info_dir,
            self._top_k,
            mode,
            self._xenv.split_fold,
        )

        feats = data['feats'].astype(np.float32, copy=False)  # (N, C)
        labels = data['labels'].astype(int, copy=False)  # (N,)
        study_nums = data['study_nums'].astype(int, copy=False)
        del data

        pred_probs = self._clf.predict(feats).clip(0., 1.).squeeze()  # (N,)
        pred_probs = pred_probs.astype(np.float64)

        return pl.DataFrame({
            'study_num': study_nums,
            'pred_prob': pred_probs,
            'label': labels,
        })