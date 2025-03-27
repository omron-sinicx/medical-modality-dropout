#  Copyright (c) 2025.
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
from pathlib import Path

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
    Sequence,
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

from ..stanford_aimi.ct_chunk import parse_index_sampling

_logger = logging.getLogger(__name__)

@dataclass
class _Sample(ABC):
    sample_id: str
    patient_id: str
    study_id: str
    series_id: str
    cancer_in_1: Optional[int] = None
    cancer_in_2: Optional[int] = None


@dataclass
class _FeatSample(_Sample):
    feats: Optional[npt.NDArray[np.float32]] = None

@dataclass
class _TabularFeatSample(_FeatSample):
    pass

@dataclass
class _CTFeatSample(_FeatSample):
    pass


class BaseDataset(Dataset, ABC, TrainingAndTestDatasetProtocol):
    def __init__(
            self,
            xenv: Environment,
            target_label: Literal['cancer_in_1', 'cancer_in_2'],
            data_root: TypePathLike,
            tabular_feats_load_dir: TypePathLike,
            split_mode: Literal['train', 'val', 'test'],
            use_balanced_sampling=False,
            ct_feat_dropout=0.,
            tabular_feat_dropout=0.,
            allow_drop_all=False,
    ) -> None:
        super().__init__()
        distributor = xenv.distributor
        self._xenv = xenv.to_basic()
        self._split_mode = split_mode
        self._use_balanced_sampling = use_balanced_sampling
        self._target_label = target_label
        split_fold = str(self._xenv.split_fold)

        self._ct_feat_dropout = ct_feat_dropout
        self._tabular_feat_dropout = tabular_feat_dropout
        self._allow_drop_all = allow_drop_all

        data_root = os_utils.format_path_string(
            data_root)
        tabular_feats_load_dir = os_utils.format_path_string(
            tabular_feats_load_dir)
        cross_val_load_path = data_root / 'split_data_20250113.json'

        with cross_val_load_path.open('r') as f:
            valid_patient_ids = json.load(
                f)[split_fold][self._split_mode]
        valid_patient_ids = list(map(str, valid_patient_ids))

        n1 = len(valid_patient_ids)
        valid_patient_ids = set(valid_patient_ids)
        n2 = len(valid_patient_ids)
        assert n1 == n2, f'Patient IDs are not unique. {n1} -> {n2}'

        ct_feat_samples: List[_CTFeatSample] = _load_ct_feat_samples(
            data_root, valid_patient_ids)
        tab_feat_samples: Dict[str, _TabularFeatSample]
        tab_feat_samples = _load_tabular_feat_samples(
            load_root=tabular_feats_load_dir,
            split_mode=self._split_mode,
            split_fold=split_fold,
        )

        assert (n1 := len(ct_feat_samples)) > 0, \
            'No CT features loaded.'
        assert (n2 := len(tab_feat_samples)) > 0, \
            'No tabular features loaded.'
        assert n1 == n2, (
            f'CT and tabular features have different lengths. '
            f'{n1} != {n2}'
        )
        for ct_feat_sample in ct_feat_samples:
            assert ct_feat_sample.sample_id in tab_feat_samples, (
                f'CT sample {ct_feat_sample.sample_id} not found '
                f'in tabular samples.'
            )

        if distributor.is_main_process():
            _logger.info(f'Found {len(ct_feat_samples)} samples.')

        ct_feat_pool = ct_feat_samples
        del ct_feat_samples

        n_shard_samples = len(ct_feat_pool)
        sample_pool_size = len(ct_feat_pool)
        if distributor.is_distributed():
            n_shard_samples, ct_feat_pool = distributor.shard_data_pool(
                ct_feat_pool)
            _logger.info(
                f'Sharded '
                f'{len(ct_feat_pool)}/{n_shard_samples}/{sample_pool_size} '
                f'Samples.'
            )
            sample_pool_size = len(ct_feat_pool)
            tab_feat_samples = {
                ct_feat_sample.sample_id: (
                    tab_feat_samples[ct_feat_sample.sample_id])
                for ct_feat_sample in ct_feat_pool
            }

        self._ct_feat_pool = ct_feat_pool
        self._tab_feat_samples = tab_feat_samples
        self._sample_pool_size = sample_pool_size
        self._n_shard_samples = n_shard_samples

        del ct_feat_pool, tab_feat_samples
        del sample_pool_size, n_shard_samples

        labels = []
        for sample in self._ct_feat_pool:
            if target_label == 'cancer_in_1':
                labels.append(sample.cancer_in_1)
            elif target_label == 'cancer_in_2':
                labels.append(sample.cancer_in_2)
            else:
                raise ValueError(
                    f'Unknown target label: {target_label}')
        sample_weights = container_utils.calc_sampling_weights(
            labels, balanced=self._use_balanced_sampling)
        with torch.no_grad():
            self._sample_weights = torch.from_numpy(sample_weights)

        self._train_modes = {'train'}
        self._test_modes = {'val', 'test'}

        self._drop_weights = None
        if self._ct_feat_dropout > 0. or self._tabular_feat_dropout > 0.:
            p_drop_all = (
                    self._ct_feat_dropout
                    * self._tabular_feat_dropout
            )
            p_drop_a = (
                    self._ct_feat_dropout
                    / (1. - self._tabular_feat_dropout)
            )
            p_drop_b = (
                    self._tabular_feat_dropout
                    / (1. - self._ct_feat_dropout)
            )
            p_nodrop = (
                    (1. - self._ct_feat_dropout)
                    * (1. - self._tabular_feat_dropout)
            )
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
        tab_feat_sample = self._tab_feat_samples[
            ct_feat_sample.sample_id]

        ct_feats = ct_feat_sample.feats.astype(
            np.float32, copy=False)
        tabular_feats = tab_feat_sample.feats.astype(
            np.float32, copy=False)

        if self._target_label == 'cancer_in_1':
            label = ct_feat_sample.cancer_in_1
        elif self._target_label == 'cancer_in_2':
            label = ct_feat_sample.cancer_in_2
        else:
            raise NotImplementedError(self._target_label)

        ct_feats = torch.from_numpy(ct_feats)
        tabular_feats = torch.from_numpy(tabular_feats)
        label = torch.tensor(label, dtype=torch.long)
        duplicated = torch.tensor(duplicated, dtype=torch.bool)
        patient_id = ct_feat_sample.patient_id
        study_id = ct_feat_sample.study_id
        series_id = ct_feat_sample.series_id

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
            'patient_id': patient_id,
            'study_id': study_id,
            'series_id': series_id,
            'feat_a': ct_feats,
            'feat_b': tabular_feats,
            'label': label,
        }


class TrainingDataset(BaseDataset, TrainingDatasetProtocol):
    @override
    def __init__(
            self,
            xenv: Environment,
            target_label: Literal['cancer_in_1', 'cancer_in_2'],
            data_root: TypePathLike,
            tabular_feats_load_dir: TypePathLike,
            split_mode: Literal['train', 'val', 'test'] = 'train',
            use_balanced_sampling=True,
            ct_feat_dropout=0.,
            tabular_feat_dropout=0.,
            allow_drop_all=False,
    ) -> None:
        super().__init__(
            xenv=xenv,
            target_label=target_label,
            data_root=data_root,
            tabular_feats_load_dir=tabular_feats_load_dir,
            split_mode=split_mode,
            use_balanced_sampling=use_balanced_sampling,
            ct_feat_dropout=ct_feat_dropout,
            tabular_feat_dropout=tabular_feat_dropout,
            allow_drop_all=allow_drop_all,
        )


class TestDataset(BaseDataset, TestDatasetProtocol):
    def __init__(
            self,
            xenv: Environment,
            target_label: Literal['cancer_in_1', 'cancer_in_2'],
            data_root: TypePathLike,
            tabular_feats_load_dir: TypePathLike,
            split_mode: Literal['train', 'val', 'test'],
    ) -> None:
        super().__init__(
            xenv=xenv,
            target_label=target_label,
            data_root=data_root,
            tabular_feats_load_dir=tabular_feats_load_dir,
            split_mode=split_mode,
            use_balanced_sampling=False,
            ct_feat_dropout=0,
            tabular_feat_dropout=0,
            allow_drop_all=False,
        )


def _load_tabular_feats(
        load_root: Path,
        split_mode: Literal['train', 'val', 'test'],
        split_fold: Union[int, str],
) -> Dict:
    load_path = (
        load_root
        / f'{split_mode}_folds'
        / 'output'
        / 'results'
        / f'feats_f{split_fold}.npz'
    )
    assert load_path.exists(), f'Path {load_path} does not exist.'
    return np.load(load_path, allow_pickle=True)

def _load_tabular_feat_samples(
        load_root: Path,
        split_mode: Literal['train', 'val', 'test'],
        split_fold: Union[int, str],
) -> Dict[str, _TabularFeatSample]:
    tabular_feats = _load_tabular_feats(
        load_root=load_root,
        split_mode=split_mode,
        split_fold=split_fold,
    )
    patient_ids: List[str] = tabular_feats['patient_ids']
    study_ids: List[str] = tabular_feats['study_ids']
    series_ids: List[str] = tabular_feats['series_ids']
    feats: npt.NDArray = tabular_feats['pred_feats']  # (N, C)

    res = {}
    for p_id, st_id, se_id, feat in zip(
            patient_ids, study_ids, series_ids, feats):
        p_id = str(p_id)
        sample_id = f'{p_id}_{st_id}_{se_id}'
        res[sample_id] = _TabularFeatSample(
            sample_id=sample_id,
            patient_id=p_id,
            study_id=st_id,
            series_id=se_id,
            feats=feat,
        )
    return res

def _load_ct_feat_samples(
        load_root: Path,
        valid_patient_ids: Union[Set[str], Sequence[str]],
):
    embeddings = _load_ct_feats(load_root)

    res = []
    for filename, sample in embeddings.items():
        _, p_id, st_id, se_id = filename.split('/')
        p_id = str(p_id)
        if p_id not in valid_patient_ids:
            continue
        sample_id = f'{p_id}_{st_id}_{se_id}'
        res.append(_CTFeatSample(
            sample_id=sample_id,
            patient_id=p_id,
            study_id=st_id,
            series_id=se_id,
            feats=sample['embedding'],
            cancer_in_1=sample['cancer_in_1'],
            cancer_in_2=sample['cancer_in_2'],
        ))
    return res


def _load_ct_feats(load_root: Path):
    def __load_ct_feats(
            load_path: Union[TypePathLike, Sequence[TypePathLike]]):
        if isinstance(load_path, str):
            load_path = os_utils.format_path_string(load_path)
        if not isinstance(load_path, Sequence):
            load_path = [load_path]
        load_path = [os_utils.format_path_string(p) for p in load_path]
        load_paths = load_path
        del load_path

        res = {}
        for load_path in load_paths:
            feats_data = np.load(load_path, allow_pickle=True)['arr_0'].item()

            """
            {
                filename: {
                    'embedding': np.ndarray,
                    'cancer_in_2': int,
                    'cancer_in_1': int,
                }
            }
            """

            res.update(feats_data)
        return res

    embeddings = __load_ct_feats([
        load_root / 'nlst_train_with_labels.npz',
        load_root / 'nlst_tune_with_labels.npz',
    ])

    return embeddings



