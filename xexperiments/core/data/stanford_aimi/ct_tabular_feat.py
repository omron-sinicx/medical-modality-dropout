#  Copyright (c) 2024.
#  by Yi GU <yi.gu@sinicx.com>,
#  OMRON SINIC X.
#  All rights reserved.
#  This file can not be copied and/or distributed
#  without the express permission of Yi GU.


from dataclasses import dataclass
import numpy.typing as npt
import numpy as np
from abc import ABC
import logging

from torch.utils.data import Dataset
import json
from typing import (
    Literal,
    List,
    override,
    Optional,
    Dict,
    Union,
    Set,
)
import torch

from xmodules.environment import Environment
from xmodules.utils import os_utils, container_utils
from xmodules.utils.typing import TypePathLike

from ..protocol import (
    TrainingAndTestDatasetProtocol,
    TrainingDatasetProtocol,
    TestDatasetProtocol,
)
from .ct_chunk import parse_index_sampling

_logger = logging.getLogger(__name__)

@dataclass
class _FeatSample(ABC):
    feats: npt.NDArray[np.float32]
    label: int
    study_num: int


@dataclass
class _TabularFeatSample(_FeatSample):
    pass


@dataclass
class _CTFeatSample(_FeatSample, ABC):
    pass


@dataclass
class _CTWholeVolumeFeatSample(_CTFeatSample):
    pass


@dataclass
class _CTWindowFeatSample(_CTFeatSample):
    chunk_id: int
    start_index: int
    end_index: int


class BaseDataset(Dataset, ABC, TrainingAndTestDatasetProtocol):
    def __init__(
            self,
            xenv: Environment,
            split_mode: Literal['train', 'val', 'test', 'train_val'],
            ct_feats_load_dir: TypePathLike,
            tabular_feats_load_dir: TypePathLike,
            ct_feat_modes: List[Literal['whole_volume', 'window']],
            use_balanced_sampling=False,
            ct_feat_dropout=0.,
            tabular_feat_dropout=0.,
            allow_drop_all=True,
    ) -> None:
        distributor = xenv.distributor
        self._xenv = xenv.to_basic()
        self._split_mode = split_mode
        self._use_balanced_sampling = use_balanced_sampling
        split_fold = str(self._xenv.split_fold)

        self._ct_feat_dropout = ct_feat_dropout
        self._tabular_feat_dropout = tabular_feat_dropout
        self._allow_drop_all = allow_drop_all

        info_root = os_utils.format_path_string(
            '/data/docker_home/gu/data/stanford_aimi')
        cross_val_load_path = info_root / 'split_data_20241125.json'

        with cross_val_load_path.open('r') as f:
            json_data = json.load(f)[split_fold]
            if self._split_mode in ['train', 'val', 'test']:
                valid_study_nums = json_data[self._split_mode]
            else:
                assert self._split_mode == 'train_val'
                valid_study_nums = json_data['train'] + json_data['val']


        valid_study_nums = set([int(num) for num in valid_study_nums])

        ct_feats_load_dir = os_utils.format_path_string(
            ct_feats_load_dir)
        tabular_feats_load_dir = os_utils.format_path_string(
            tabular_feats_load_dir)

        ct_feat_pool = []
        assert len(ct_feat_modes) > 0
        for mode in ct_feat_modes:
            if distributor.is_main_process():
                _logger.info(f'Scan {mode} features.')
            mode_ct_feat_pool = self._load_ct_feats_samples(
                    load_root=ct_feats_load_dir,
                    split_mode=self._split_mode,
                    mode=mode,
                    split_fold=split_fold,
                    valid_study_nums=valid_study_nums,
                )
            if distributor.is_main_process():
                _logger.info(
                    f'Found {len(mode_ct_feat_pool)} {mode} samples.')
            ct_feat_pool.extend(mode_ct_feat_pool)
            del mode_ct_feat_pool

        tabular_feat_pool = self._load_tabular_feats_samples(
            load_root=tabular_feats_load_dir,
            split_mode=self._split_mode,
            split_fold=split_fold,
            valid_study_nums=valid_study_nums,
        )
        if distributor.is_main_process():
            _logger.info(
                f'Found {len(tabular_feat_pool)} '
                f'tabular feature samples.'
            )

        if distributor.is_main_process():
            _logger.info(f'Solve label inconsistency.')
        # Solve label inconsistency between CT and tabular features
        clean_ct_feat_pool = []
        for ct_feat_sample in ct_feat_pool:
            study_num = ct_feat_sample.study_num
            ct_label = ct_feat_sample.label
            tabular_sample = tabular_feat_pool[study_num]
            tabular_label = tabular_sample.label
            if ct_label != tabular_label:
                continue
            clean_ct_feat_pool.append(ct_feat_sample)
        ct_feat_pool = clean_ct_feat_pool
        del clean_ct_feat_pool

        valid_study_nums = set([
            sample.study_num for sample in ct_feat_pool])
        tabular_feat_pool = {
            study_num : tabular_feat_pool[study_num]
            for study_num in valid_study_nums
        }
        del valid_study_nums
        if distributor.is_main_process():
            _logger.info(
                f'Found {len(ct_feat_pool)} CT feature samples and '
                f'{len(tabular_feat_pool)} tabular feature samples '
                f'after label inconsistency solving.'
            )

        sample_pool_size = len(ct_feat_pool)
        n_shard_samples = len(ct_feat_pool)
        if distributor.is_distributed():
            n_shard_samples, ct_feat_pool = distributor.shard_data_pool(
                ct_feat_pool)
            _logger.info(
                f'Sharded '
                f'{len(ct_feat_pool)}/{n_shard_samples}/{sample_pool_size} '
                f'Samples.'
            )
            sample_pool_size = len(ct_feat_pool)
            valid_study_nums = set([
                sample.study_num for sample in ct_feat_pool])
            tabular_feat_pool = {
                study_num: tabular_feat_pool[study_num]
                for study_num in valid_study_nums
            }

        self._sample_pool_size = sample_pool_size
        self._n_shard_samples = n_shard_samples
        self._ct_feat_pool = ct_feat_pool
        self._tabular_feat_pool = tabular_feat_pool
        del sample_pool_size, n_shard_samples
        del ct_feat_pool, tabular_feat_pool

        labels = []
        for sample in self._ct_feat_pool:
            if isinstance(sample, _CTWholeVolumeFeatSample):
                labels.append(sample.label)
            elif isinstance(sample, _CTWindowFeatSample):
                labels.append(sample.label + 2)
            else:
                raise NotImplementedError(type(sample))
        sample_weights = container_utils.calc_sampling_weights(
            labels, balanced=self._use_balanced_sampling)
        with torch.no_grad():
            self._sample_weights = torch.from_numpy(sample_weights)

        self._train_modes = {'train', 'train_val'}
        self._test_modes = {'val', 'test'}

        self._drop_weights = None
        if self._ct_feat_dropout > 0. or self._tabular_feat_dropout > 0.:
            p_drop_all = self._ct_feat_dropout * self._tabular_feat_dropout
            p_drop_a = self._ct_feat_dropout / (1. - self._tabular_feat_dropout)
            p_drop_b = self._tabular_feat_dropout / (1. - self._ct_feat_dropout)
            p_nodrop = (1. - self._ct_feat_dropout) * (1. - self._tabular_feat_dropout)
            with torch.no_grad():
                if self._allow_drop_all:
                    drop_weights = torch.tensor(
                    [p_drop_all, p_drop_a, p_drop_b, p_nodrop],
                        dtype=torch.float64,
                    )
                else:
                    drop_weights = torch.tensor(
                    [p_drop_a, p_drop_b, p_nodrop],
                        dtype=torch.float64,
                    )
            self._drop_weights = drop_weights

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

        ct_feat_sample = self._ct_feat_pool[
            index]
        tabular_feat_sample = self._tabular_feat_pool[
            ct_feat_sample.study_num]

        ct_feats = ct_feat_sample.feats.astype(
            np.float32, copy=False)
        tabular_feats = tabular_feat_sample.feats.astype(
            np.float32, copy=False)
        label = ct_feat_sample.label

        ct_feats = torch.from_numpy(ct_feats)
        tabular_feats = torch.from_numpy(tabular_feats)
        label = torch.tensor(label, dtype=torch.long)
        duplicated = torch.tensor(duplicated, dtype=torch.bool)
        study_num = torch.tensor(
            ct_feat_sample.study_num, dtype=torch.long)
        ct_label = torch.tensor(
            ct_feat_sample.label, dtype=torch.long)
        patient_label = torch.tensor(
            tabular_feat_sample.label, dtype=torch.long)

        if self._drop_weights is not None:
            with torch.no_grad():
                # (0, 1, 2) or (0, 1, 2, 3) if allow_drop_all
                drop_op = torch.multinomial(
                    self._drop_weights, 1).item()

                if not self._allow_drop_all:
                    drop_op += 1

                if drop_op == 0:
                    # drop all
                    ct_feats = torch.zeros_like(ct_feats)
                    tabular_feats = torch.zeros_like(tabular_feats)
                elif drop_op == 1:
                    ct_feats = torch.zeros_like(ct_feats)
                elif drop_op == 2:
                    tabular_feats = torch.zeros_like(tabular_feats)
                elif drop_op == 3:
                    pass

        return {
            'duplicated': duplicated,
            'study_num': study_num,
            'feat_a': ct_feats,
            'feat_b': tabular_feats,
            'label': label,
            'ct_label': ct_label,
            'patient_label': patient_label,
        }

    @classmethod
    def _load_ct_feats_data(
            cls,
            load_root: TypePathLike,
            split_mode: Literal['train', 'val', 'test', 'train_val'],
            mode: Literal['whole_volume', 'window'],
            split_fold: Union[int, str],
    ) -> Dict[str, Union[npt.NDArray, List]]:
        if split_mode in ['train', 'val', 'test']:
            load_path = (
                    load_root
                    / f'{split_mode}_folds'
                    / 'output'
                    / mode
                    / f'feats_f{split_fold}.npz'
            )
            assert load_path.exists(), f'Path {load_path} does not exist.'
            feats_data = np.load(load_path)
            return feats_data
        assert split_mode == 'train_val'

        feats_data = [
            cls._load_ct_feats_data(
                load_root=load_root,
                split_mode=sm,
                mode=mode,
                split_fold=split_fold
            )
            for sm in ['train', 'val']
        ]
        res = {}
        for k in feats_data[0].keys():
            res[k] = np.concatenate([data[k] for data in feats_data])
        return res

    @classmethod
    def _load_ct_feats_samples(
            cls,
            load_root: TypePathLike,
            split_mode: Literal['train', 'val', 'test', 'train_val'],
            mode: Literal['whole_volume', 'window'],
            split_fold: Union[int, str],
            valid_study_nums: Set[int],
    ):
        feats_data = cls._load_ct_feats_data(
            load_root=load_root,
            split_mode=split_mode,
            mode=mode,
            split_fold=split_fold,
        )

        study_nums = feats_data['study_num']
        feats = feats_data['pred_feat']
        labels = feats_data['label']
        chunk_ids, start_indexes, end_indexes = None, None, None
        if mode == 'window':
            chunk_ids = feats_data['chunk_id']
            start_indexes = feats_data['start_index']
            end_indexes = feats_data['end_index']

            sample_class = _CTWindowFeatSample
        else:
            assert mode == 'whole_volume'
            sample_class = _CTWholeVolumeFeatSample
        del feats_data
        ct_feat_pool = []
        for i in range(len(study_nums)):
            if study_nums[i] not in valid_study_nums:
                continue

            kwargs = dict(
                feats=feats[i],
                label=labels[i],
                study_num=study_nums[i],
            )
            if mode == 'window':
                kwargs.update(
                    dict(
                        chunk_id=chunk_ids[i],
                        start_index=start_indexes[i],
                        end_index=end_indexes[i],
                    )
                )
            ct_feat_pool.append(sample_class(**kwargs))
        return ct_feat_pool

    @classmethod
    def _load_tabular_feats_data(
            cls,
            load_root: TypePathLike,
            split_mode: Literal['train', 'val', 'test', 'train_val'],
            split_fold: Union[int, str],
    ) -> Dict[str, Union[npt.NDArray, List]]:
        if split_mode in ['train', 'val', 'test']:
            load_path = (
                    load_root
                    / f'{split_mode}_folds'
                    / 'output'
                    / 'results'
                    / f'feats_f{split_fold}.npz'
            )
            assert load_path.exists(), f'Path {load_path} does not exist.'
            feats_data = np.load(load_path)
            return feats_data

        feats_data = [
            cls._load_tabular_feats_data(
                load_root=load_root,
                split_mode=sm,
                split_fold=split_fold
            )
            for sm in ['train', 'val']
        ]
        res = {}
        for k in feats_data[0].keys():
            res[k] = np.concatenate([data[k] for data in feats_data])
        return res

    @classmethod
    def _load_tabular_feats_samples(
            cls,
            load_root: TypePathLike,
            split_mode: Literal['train', 'val', 'test', 'train_val'],
            split_fold: Union[int, str],
            valid_study_nums: Set[int],
    ):
        feats_data = cls._load_tabular_feats_data(
            load_root=load_root,
            split_mode=split_mode,
            split_fold=split_fold,
        )
        study_nums = feats_data['study_num']
        feats = feats_data['pred_feat']
        labels = feats_data['label']
        tabular_feat_pool = {}
        for i in range(len(study_nums)):
            if study_nums[i] not in valid_study_nums:
                continue
            tabular_feat_pool[study_nums[i]] = _TabularFeatSample(
                feats=feats[i],
                label=labels[i],
                study_num=study_nums[i],
            )
        del study_nums, feats, labels
        return tabular_feat_pool


class TrainingDataset(BaseDataset, TrainingDatasetProtocol):
    @override
    def __init__(
            self,
            xenv: Environment,
            ct_feats_load_dir: TypePathLike,
            tabular_feats_load_dir: TypePathLike,
            split_mode: Literal['train', 'val', 'test'] = 'train',
            ct_feat_modes: Optional[List[
                Literal['whole_volume', 'window']
            ]] = None,
            use_balanced_sampling=False,
            ct_feat_dropout=0.,
            tabular_feat_dropout=0.,
            allow_drop_all=True,
    ) -> None:
        if ct_feat_modes is None:
            ct_feat_modes = ['whole_volume', 'window']
        super().__init__(
            xenv=xenv,
            split_mode=split_mode,
            ct_feats_load_dir=ct_feats_load_dir,
            tabular_feats_load_dir=tabular_feats_load_dir,
            ct_feat_modes=ct_feat_modes,
            use_balanced_sampling=use_balanced_sampling,
            ct_feat_dropout=ct_feat_dropout,
            tabular_feat_dropout=tabular_feat_dropout,
            allow_drop_all=allow_drop_all,
        )


class TestDataset(BaseDataset, TestDatasetProtocol):
    @override
    def __init__(
            self,
            xenv: Environment,
            ct_feats_load_dir: TypePathLike,
            tabular_feats_load_dir: TypePathLike,
            split_mode: Literal['train', 'val', 'test'],
            ct_feat_modes: Optional[List[
                Literal['whole_volume', 'window']
            ]] = None,
            use_balanced_sampling=False,
    ) -> None:
        if ct_feat_modes is None:
            ct_feat_modes = ['whole_volume']
        super().__init__(
            xenv=xenv,
            split_mode=split_mode,
            ct_feats_load_dir=ct_feats_load_dir,
            tabular_feats_load_dir=tabular_feats_load_dir,
            ct_feat_modes=ct_feat_modes,
            use_balanced_sampling=use_balanced_sampling,
        )
