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
from typing import Literal, Union, Dict

from sklearn.linear_model import ElasticNet
import optuna
from sklearn.metrics import roc_auc_score
import joblib

from xmodules.utils import os_utils
from xmodules.utils.typing import TypePathLike
from xmodules.environment import Environment

from ...stanford_aimi.tab.tab_ml import (
    BaseTrainTabENet,
    BaseTestTabENet,
    _get_feats_from_table,
)
from ...core.data.nlst.tabular import (
    _read_cont_cat_tabular_key_table
)


class NLSTTrainTabNet(BaseTrainTabENet):
    def __init__(
            self,
            xenv: Environment,
            temp_dir: Path,
            top_k: int,
            data_root: TypePathLike,
            target_label: Literal['cancer_in_1', 'cancer_in_2'],
            n_trails: int = 1024,
            n_workers: int = 8,
    ):
        super().__init__(
            xenv=xenv,
            temp_dir=temp_dir,
            n_trails=n_trails,
            n_workers=n_workers,
        )
        data_root = os_utils.format_path_string(data_root)
        self._data_root = data_root
        self._top_k = top_k
        self._target_label = target_label

    def _load_data(self, mode: str):
        return _load_nlst_data(
            self._data_root,
            self._top_k,
            mode,
            self._xenv.split_fold,
            self._target_label,
        )


def _load_nlst_data(
        data_root: Path,
        top_k: int,
        mode: Literal['train', 'val', 'test'],
        split_fold: Union[str, int],
        target_label: Literal[
            'cancer_in_1',
            'cancer_in_2'
        ],
) -> Dict:

    cross_val_load_path = data_root / 'split_data_20250113.json'
    tabular_key_table_path = data_root / 'tabular_key_table_with_shap.xlsx'
    tabular_path = data_root / 'norm_tabular.xlsx'

    with cross_val_load_path.open('r') as f:
        split_data = json.load(f)[str(split_fold)]
    valid_pids = split_data[mode]
    valid_pids = list(map(str, valid_pids))
    del split_data

    pack = _read_cont_cat_tabular_key_table(
        tabular_key_table_path, top_k)
    cont_tabular_key_df, cat_tabular_key_df = pack
    del pack
    cont_keys = None
    cat_keys = None
    if len(cont_tabular_key_df) > 0:
        cont_keys = cont_tabular_key_df.select(
            'key').to_series().to_list()
    if len(cat_tabular_key_df) > 0:
        cat_keys = cat_tabular_key_df.select(
            'key').to_series().to_list()
    assert cont_keys is not None or cat_keys is not None

    tabular_df = pl.read_excel(tabular_path).with_columns(
        patient_id=pl.col('patient_id').cast(pl.String)
    ).filter(
        pl.col('patient_id').is_in(valid_pids)
    )
    assert len(tabular_df) > 0

    feats = _get_feats_from_table(tabular_df, cont_keys, cat_keys)
    patient_ids = tabular_df.select('patient_id').to_series().to_numpy()
    study_ids = tabular_df.select('study_id').to_series().to_numpy()
    series_ids = tabular_df.select('series_id').to_series().to_numpy()
    cancer_in_1s = tabular_df.select('cancer_in_1').to_series().to_numpy()
    cancer_in_2s = tabular_df.select('cancer_in_2').to_series().to_numpy()

    res = dict(
        feats=feats,
        patient_ids=patient_ids,
        study_ids=study_ids,
        series_ids=series_ids,
        cancer_in_1s=cancer_in_1s,
        cancer_in_2s=cancer_in_2s,
    )
    if target_label == 'cancer_in_1':
        res['labels'] = cancer_in_1s.copy()
    else:
        assert target_label == 'cancer_in_2'
        res['labels'] = cancer_in_2s.copy()
    return res


class NLSTTestTabENet(BaseTestTabENet):
    def __init__(
            self,
            xenv: Environment,
            temp_dir: Path,
            data_root: TypePathLike,
            top_k: int,
            target_label: Literal['cancer_in_1', 'cancer_in_2'],
            pretrain_load_dir: TypePathLike,
            n_workers: int = 8,
    ):
        super().__init__(
            xenv=xenv,
            temp_dir=temp_dir,
            pretrain_load_dir=pretrain_load_dir,
            n_workers=n_workers,
        )
        data_root = os_utils.format_path_string(data_root)
        self._data_root = data_root
        self._top_k = top_k
        self._target_label = target_label

    def _infer_dataset(self, mode: Literal['train', 'val', 'test']):
        data = _load_nlst_data(
            self._data_root,
            self._top_k,
            mode,
            self._xenv.split_fold,
            self._target_label,
        )

        feats = data['feats'].astype(np.float32, copy=False)  # (N, C)
        labels = data['labels'].astype(int, copy=False)  # (N,)
        patient_ids = data['patient_ids']  # str
        study_ids = data['study_ids']
        series_ids = data['series_ids']
        cancer_in_1s = data['cancer_in_1s']
        cancer_in_2s = data['cancer_in_2s']
        del data

        pred_probs = self._clf.predict(feats).clip(0., 1.).squeeze()  # (N,)
        pred_probs = pred_probs.astype(np.float64)

        return pl.DataFrame({
            'patient_id': patient_ids,
            'study_id': study_ids,
            'series_id': series_ids,
            'pred_prob': pred_probs,
            'label': labels,
            'cancer_in_1': cancer_in_1s,
            'cancer_in_2': cancer_in_2s,
        })