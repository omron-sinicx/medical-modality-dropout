#  Copyright (c) 2025.
#  by Yi GU <yi.gu@sinicx.com>,
#  OMRON SINIC X.
#  All rights reserved.
#  This file can not be copied and/or distributed
#  without the express permission of Yi GU.


from typing import List, Tuple, TypeAlias, Union, Literal, Optional
from pathlib import Path
from dataclasses import dataclass
import numpy.typing as npt
import numpy as np
import torch
from abc import ABC, abstractmethod
from torch.utils.data import Dataset
import polars as pl
import json
import logging

from xmodules.utils import container_utils, os_utils
from xmodules.environment import Environment
from xmodules.utils.typing import TypePathLike

from ..protocol import TrainingAndTestDatasetProtocol

from ..stanford_aimi.ct_chunk import parse_index_sampling

TypeImageSize: TypeAlias = Union[
    Tuple[int, int], List[int]]

_logger = logging.getLogger(__name__)

@dataclass
class _TabularSample:
    patient_id: str
    study_id: str
    series_id: str
    cancer_in_1: int
    cancer_in_2: int

    continuous_features: Optional[npt.NDArray[np.float64]] = None
    categorical_features: Optional[npt.NDArray[int]] = None


def _read_cont_cat_tabular_key_table(
        tabular_key_table_path: Path, top_k_feats: int,
) -> Tuple[Optional[pl.DataFrame], Optional[pl.DataFrame]]:
    assert top_k_feats > 1
    tabular_key_df = pl.read_excel(tabular_key_table_path).sort(
        by='shap_value', descending=True)
    top_k_tabular_key_df = tabular_key_df.top_k(
        top_k_feats, by='shap_value')
    cont_tabular_key_df = top_k_tabular_key_df.filter(
        pl.col('is_cat') == False
    ).sort(by='key_id', descending=False)
    cat_tabular_key_df = top_k_tabular_key_df.filter(
        pl.col('is_cat') == True
    ).sort(by='key_id', descending=False)

    if len(cont_tabular_key_df) < 1:
        cont_tabular_key_df = None
    if len(cat_tabular_key_df) < 1:
        cat_tabular_key_df = None

    assert (
            cont_tabular_key_df is not None
            or cat_tabular_key_df is not None
    ), 'No continuous or categorical features found'

    return cont_tabular_key_df, cat_tabular_key_df


def _read_tabular_samples(
        tabular_data_path: Path,
        tabular_key_table_path: Path,
        top_k_feats: int,
        valid_patient_ids: List[int],
        verbose: bool = False,
) -> List[_TabularSample]:
    assert len(valid_patient_ids) > 0
    pack = _read_cont_cat_tabular_key_table(
        tabular_key_table_path, top_k_feats)
    cont_tabular_key_df, cat_tabular_key_df = pack
    del pack

    tabular_df = pl.read_excel(tabular_data_path).filter(
        pl.col('patient_id').is_in(valid_patient_ids))
    assert len(tabular_df) > 0

    patient_ids = tabular_df.select('patient_id').to_series().cast(pl.String).to_list()
    study_ids = tabular_df.select('study_id').to_series().to_list()
    series_ids = tabular_df.select('series_id').to_series().to_list()
    cancer_in_1s = tabular_df.select('cancer_in_1').to_series().to_list()
    cancer_in_2s = tabular_df.select('cancer_in_2').to_series().to_list()

    if cont_tabular_key_df is None:
        cont_feats = [None] * len(patient_ids)
    else:
        cont_keys = cont_tabular_key_df.select(
            'key').to_series().to_list()
        if verbose:
            _logger.info(f'Continuous Keys: {cont_keys}.')
        cont_feats = tabular_df.select(
            cont_keys).to_numpy().astype(np.float64)

    if cat_tabular_key_df is None:
        cat_feats = [None] * len(patient_ids)
    else:
        cat_keys = cat_tabular_key_df.select(
            'key').to_series().to_list()
        if verbose:
            _logger.info(f'Categorical Keys: {cat_keys}.')
        cat_feats = tabular_df.select(
            cat_keys).to_numpy().astype(int)

    iterator = zip(
        patient_ids,
        study_ids,
        series_ids,
        cancer_in_1s,
        cancer_in_2s,
        cont_feats,
        cat_feats,
    )

    sample_pool = []
    for (
            patient_id,
            study_id,
            series_id,
            cancer_in_1,
            cancer_in_2,
            i_cont_feats,
            i_cat_feats,
    ) in iterator:
        tabular_sample = _TabularSample(
            patient_id=patient_id,
            study_id=study_id,
            series_id=series_id,
            cancer_in_1=cancer_in_1,
            cancer_in_2=cancer_in_2,
            continuous_features=i_cont_feats,
            categorical_features=i_cat_feats,
        )
        sample_pool.append(tabular_sample)
    return sample_pool


class BaseDataset(
    Dataset, ABC, TrainingAndTestDatasetProtocol
):
    def __init__(
            self,
            xenv: Environment,
            data_root: TypePathLike,
            top_k_feats: int,
            target_label: Literal['cancer_in_1', 'cancer_in_2'],
            split_mode: Literal['train', 'val', 'test'],
            use_balanced_sampling: bool = False,
            tabular_file = 'norm_tabular.xlsx'
    ):
        super().__init__()
        distributor = xenv.distributor
        self._xenv = xenv.to_basic()
        self._split_mode = split_mode
        self._use_balanced_sampling = use_balanced_sampling
        self._target_label = target_label
        split_fold = str(self._xenv.split_fold)

        data_root = os_utils.format_path_string(data_root)
        cross_val_load_path = data_root / 'split_data_20250113.json'
        tabular_key_table_path = data_root / 'tabular_key_table_with_shap.xlsx'
        tabular_path = data_root / tabular_file

        with cross_val_load_path.open('r') as f:
            valid_patient_ids = json.load(
                f)[split_fold][self._split_mode]

        sample_pool = _read_tabular_samples(
            tabular_data_path=tabular_path,
            tabular_key_table_path=tabular_key_table_path,
            top_k_feats=top_k_feats,
            valid_patient_ids=valid_patient_ids,
            verbose=distributor.is_main_process(),
        )

        n_shard_samples = len(sample_pool)
        sample_pool_size = len(sample_pool)
        if distributor.is_distributed():
            n_shard_samples, sample_pool = distributor.shard_data_pool(
                sample_pool)
            _logger.info(
                f'Sharded '
                f'{len(sample_pool)}/{n_shard_samples}/{sample_pool_size} '
                f'Samples.'
            )
            sample_pool_size = len(sample_pool)

        self._sample_pool = sample_pool
        self._n_shard_samples = n_shard_samples
        self._sample_pool_size = sample_pool_size
        del sample_pool, n_shard_samples, sample_pool_size

        if self._target_label == 'cancer_in_1':
            labels = [sample.cancer_in_1 for sample in self._sample_pool]
        elif self._target_label == 'cancer_in_2':
            labels = [sample.cancer_in_2 for sample in self._sample_pool]
        else:
            raise ValueError(
                f'Unknown target label: {self._target_label}')
        sample_weights = container_utils.calc_sampling_weights(
            labels, balanced=self._use_balanced_sampling)

        with torch.no_grad():
            self._sample_weights = torch.from_numpy(sample_weights)
        self._train_modes = {'train'}
        self._test_modes = {'val', 'test'}

    def __len__(self) -> int:
        return self._n_shard_samples

    def is_sharded(self) -> bool:
        return True

    @torch.no_grad()
    def __getitem__(self, index):
        index, duplicated = parse_index_sampling(
            index=index,
            n_sharded_samples=self._n_shard_samples,
            sample_pool_size=self._sample_pool_size,
            split_mode=self._split_mode,
            train_modes=self._train_modes,
            test_modes=self._test_modes,
            sample_weights=self._sample_weights,
            use_sampling_train=self._use_balanced_sampling,
        )

        tabular_sample = self._sample_pool[index]

        patient_id = tabular_sample.patient_id
        study_id = tabular_sample.study_id
        series_id = tabular_sample.series_id
        cont_feats = tabular_sample.continuous_features
        cat_feats = tabular_sample.categorical_features
        label_cancer_in_1 = tabular_sample.cancer_in_1
        label_cancer_in_2 = tabular_sample.cancer_in_2

        if self._target_label == 'cancer_in_1':
            label = torch.tensor(label_cancer_in_1, dtype=torch.long)
        elif self._target_label == 'cancer_in_2':
            label = torch.tensor(label_cancer_in_2, dtype=torch.long)
        else:
            raise NotImplementedError
        duplicated = torch.tensor(duplicated, dtype=torch.bool)

        data = {
            'duplicated': duplicated,
            'patient_id': patient_id,
            'study_id': study_id,
            'series_id': series_id,
            'label': label,
        }

        if cont_feats is not None:
            cont_feats = torch.from_numpy(
                cont_feats.astype(np.float32, copy=True))
            data['cont_feats'] = cont_feats

        if cat_feats is not None:
            cat_feats = torch.from_numpy(
                cat_feats.astype(int, copy=True))
            data['cat_feats'] = cat_feats

        return data


class TrainingDataset(BaseDataset):
    def __init__(
            self,
            xenv: Environment,
            data_root: TypePathLike,
            top_k_feats: int,
            target_label: Literal['cancer_in_1', 'cancer_in_2'],
            split_mode: Literal['train', 'val', 'test'] = 'train',
            use_balanced_sampling: bool = True,
            tabular_file='norm_tabular.xlsx'
    ):
        super().__init__(
            xenv=xenv,
            data_root=data_root,
            top_k_feats=top_k_feats,
            target_label=target_label,
            split_mode=split_mode,
            use_balanced_sampling=use_balanced_sampling,
            tabular_file=tabular_file,
        )


class TestDataset(BaseDataset):
    pass