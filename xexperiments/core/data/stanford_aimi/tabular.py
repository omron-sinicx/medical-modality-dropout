#  Copyright (c) 2024.
#  by Yi GU <yi.gu@sinicx.com>,
#  OMRON SINIC X.
#  All rights reserved.
#  This file can not be copied and/or distributed
#  without the express permission of Yi GU.


from typing import List, Tuple, TypeAlias, Union, Literal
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

from xmodules.utils import container_utils
from xmodules.environment import Environment

from ..protocol import TrainingAndTestDatasetProtocol

from .ct_chunk import parse_index_sampling

TypeImageSize: TypeAlias = Union[
    Tuple[int, int], List[int]]

_logger = logging.getLogger(__name__)

@dataclass
class _TabularSample:
    study_num: int
    label: int

    continuous_features: npt.NDArray[np.float64]
    categorical_features: npt.NDArray[int]


def _read_tabular_samples(
        tabular_data_path: Path,
        tabular_key_table_path: Path,
        top_k_feats: int,
        valid_study_nums: List[int],
        verbose: bool = False,
) -> List[_TabularSample]:
    assert len(valid_study_nums) > 0

    pack = _read_cont_cat_tabular_key_table(
        tabular_key_table_path, top_k_feats)
    cont_tabular_key_df, cat_tabular_key_df = pack
    del pack

    assert len(cont_tabular_key_df) > 0
    assert len(cat_tabular_key_df) > 0

    cont_keys = cont_tabular_key_df.select(
        'key').to_series().to_list()
    cat_keys = cat_tabular_key_df.select(
        'key').to_series().to_list()
    if verbose:
        _logger.info(
            f'Continuous Keys: {cont_keys}\n'
            f'Categorical Keys: {cat_keys}'
        )

    tabular_df = pl.read_excel(tabular_data_path).filter(
        pl.col('study_num').is_in(valid_study_nums))
    assert len(tabular_df) > 0

    study_nums = tabular_df.select(
        'study_num').to_series().to_numpy()
    labels = tabular_df.select(
        'label').to_series().to_numpy()

    # (N, C1)
    cont_feats = tabular_df.select(
        cont_keys).to_numpy().astype(np.float64)
    # (N, C2)
    cat_feats = tabular_df.select(
        cat_keys).to_numpy().astype(int)
    iterator = zip(study_nums, labels, cont_feats, cat_feats)
    sample_pool = []
    for study_num, label, i_cont_feats, i_cat_feats in iterator:
        tabular_sample = _TabularSample(
            study_num=study_num,
            label=label,
            continuous_features=i_cont_feats,
            categorical_features=i_cat_feats,
        )
        sample_pool.append(tabular_sample)
    return sample_pool


def _read_cont_cat_tabular_key_table(
        tabular_key_table_path: Path, top_k_feats: int,
) -> Tuple[pl.DataFrame, pl.DataFrame]:
    assert top_k_feats > 1
    tabular_key_df = pl.read_excel(tabular_key_table_path).sort(
        by='shap_value', descending=True)
    top_k_tabular_key_df = tabular_key_df.top_k(
        top_k_feats, by='shap_value')
    cont_tabular_key_df = top_k_tabular_key_df.filter(
        pl.col('is_categorical') == False
    ).sort(by='key_id', descending=False)
    cat_tabular_key_df = top_k_tabular_key_df.filter(
        pl.col('is_categorical') == True
    ).sort(by='key_id', descending=False)
    return cont_tabular_key_df, cat_tabular_key_df

class BaseDataset(
    Dataset, ABC, TrainingAndTestDatasetProtocol
):
    def __init__(
            self,
            xenv: Environment,
            split_mode: Literal['train', 'val', 'test'],
            top_k_feats: int,
            use_balanced_sampling: bool = False,
    ):
        super().__init__()
        distributor = xenv.distributor
        self._xenv = xenv.to_basic()
        self._split_mode = split_mode
        self._use_balanced_sampling = use_balanced_sampling
        split_fold = str(self._xenv.split_fold)


        info_dir = Path('/data/docker_home/gu/data/stanford_aimi')
        cross_val_load_path = info_dir / 'split_data_20241125.json'
        tabular_dir = info_dir / 'tabular_data'
        tabular_key_table_path = (
                tabular_dir / 'clean_tabular_keys_with_shap.xlsx')
        tabular_data_path = (tabular_dir / 'clean_tabular_data.xlsx')
        with cross_val_load_path.open('r') as f:
            valid_study_nums = json.load(
                f)[split_fold][self._split_mode]

        sample_pool = _read_tabular_samples(
            tabular_data_path=tabular_data_path,
            tabular_key_table_path=tabular_key_table_path,
            top_k_feats=top_k_feats,
            valid_study_nums=valid_study_nums,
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

        labels = [sample.label for sample in self._sample_pool]
        sample_weights = container_utils.calc_sampling_weights(
            labels, balanced=self._use_balanced_sampling)
        del labels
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

        study_num = torch.tensor(
            tabular_sample.study_num, dtype=torch.long)
        label = torch.tensor(
            tabular_sample.label, dtype=torch.long)
        cont_feats = torch.from_numpy(
            tabular_sample.continuous_features.astype(
                np.float32, copy=True)
        )
        cat_feats = torch.from_numpy(
            tabular_sample.categorical_features.astype(
                int, copy=True)
        )
        duplicated = torch.tensor(duplicated, dtype=torch.bool)
        return {
            'study_num': study_num,
            'label': label,
            'cont_feats': cont_feats,
            'cat_feats': cat_feats,
            'duplicated': duplicated,
        }

class TabularTrainingDataset(BaseDataset):
    def __init__(
            self,
            xenv: Environment,
            top_k_feats: int,
            split_mode: Literal['train', 'val', 'test'] = 'train',
            use_balanced_sampling: bool = True,
    ):
        super().__init__(
            xenv=xenv,
            top_k_feats=top_k_feats,
            split_mode=split_mode,
            use_balanced_sampling=use_balanced_sampling,
        )


class TabularTestDataset(BaseDataset):
    pass

