#  Copyright (c) 2024.
#  by Yi GU <yi.gu@sinicx.com>,
#  OMRON SINIC X.
#  All rights reserved.
#  This file can not be copied and/or distributed
#  without the express permission of Yi GU.

from typing import List, Self, Tuple, TypeAlias, Union, Optional, Literal, Set, override
from pathlib import Path
from dataclasses import dataclass
import numpy.typing as npt
import numpy as np
import h5py
import torch
from abc import ABC, abstractmethod
import copy
from torch.utils.data import Dataset
import polars as pl
import json
import math
import logging

from xmodules.utils import image_utils, os_utils, container_utils
from xmodules.environment import Environment
from xmodules.multiprocessing_agent import MultiProcessingAgent
from xmodules.distributor import DistributorProtocol

from ..protocol import (
    TrainingAndTestDatasetProtocol,
    TrainingDatasetProtocol,
    TestDatasetProtocol,
)

TypeImageSize: TypeAlias = Union[
    Tuple[int, int], List[int]]

_logger = logging.getLogger(__name__)


@dataclass
class _CTSample:
    study_num: int
    n_slices: int
    n_pe_slices: int
    pe_indices: Union[List[int], npt.NDArray[int], Set[int]]
    patient_label: int
    ct_label: int
    load_size: TypeImageSize
    ct: Optional[npt.NDArray[np.float32]] = None
    process_dtype: np.dtype = np.float64

    def _load_ct(
            self,
            hdf5_path: Path,
            start_index: Optional[int] = None,
            end_index: Optional[int] = None,
    ) -> npt.NDArray:
        if start_index is not None:
            assert start_index >= 0
        else:
            start_index = 0
        if end_index is not None:
            assert end_index <= self.n_slices
        else:
            end_index = self.n_slices

        with h5py.File(hdf5_path, 'r') as f:
            ct = f[str(self.study_num)][start_index: end_index]

        ct = ct.astype(self.process_dtype, copy=False)
        ct = ct.clip(-1024, 1024)
        ct = image_utils.batch_resize(ct, self.load_size, 1)
        ct = ct.astype(np.float32, copy=False)
        return ct

    def load(self, hdf5_path: Path) -> Self:
        self.ct = self._load_ct(hdf5_path)
        return self

    def get_chunk(
            self,
            hdf5_path: Path,
            start_index: int,
            end_index: int,
            padding: bool = True,
            padding_value: float = -1024.0,
    ) -> npt.NDArray[np.float32]:
        _chunk_indices_check(self.n_slices, start_index, end_index)
        desired_n_slices = end_index - start_index
        padding_top, padding_bottom = 0, 0
        if start_index < 0:
            padding_top = -start_index
            start_index = 0

        if end_index > self.n_slices:
            padding_bottom = end_index - self.n_slices
            end_index = self.n_slices

        if self.ct is None:
            ct_chunk = self._load_ct(hdf5_path, start_index, end_index)
        else:
            ct_chunk = self.ct[start_index: end_index]

        if padding:
            pad_widths = (
                (padding_top, padding_bottom), (0, 0), (0, 0))
            ct_chunk = np.pad(
                ct_chunk,
                pad_widths,
                mode='constant',
                constant_values=padding_value,
            )
            assert desired_n_slices == len(ct_chunk)

        return ct_chunk

    def get_chunk_label(
            self,
            start_index: int,
            end_index: int,
            min_n_pe_slices_positive: int = 4) -> int:
        _chunk_indices_check(self.n_slices, start_index, end_index)

        start_index = max(0, start_index)
        end_index = min(self.n_slices, end_index)

        if self.n_pe_slices == 0:
            return 0
        assert self.n_pe_slices > 0

        pe_count = 0
        for i in range(start_index, end_index):
            if i in self.pe_indices:
                pe_count += 1
            if pe_count >= min_n_pe_slices_positive:
                return 1
        return 0


@dataclass
class _CTChunkSample:
    chunk_id: int
    ct_sample: _CTSample
    start_index: int  # Allow negative
    end_index: int  # Allow > n_slices

    def get_chunk(
            self,
            hdf5_path: Path,
            jitter_slices: Optional[float] = None,
            padding: bool = True,
            padding_value: float = -1024.0,
    ) -> npt.NDArray[np.float32]:
        start_index, end_index = self.get_jitter_slices(jitter_slices)

        return self.ct_sample.get_chunk(
            hdf5_path, start_index, end_index, padding, padding_value)

    def get_chunk_and_label(
            self,
            hdf5_path: Path,
            jitter_slices: Optional[float] = None,
            padding: bool = True,
            padding_value: float = -1024.0,
            min_n_pe_slices_positive: int = 4
    ) -> Tuple[npt.NDArray[np.float32], int]:
        start_index, end_index = self.get_jitter_slices(jitter_slices)
        ct_chunk = self.ct_sample.get_chunk(
            hdf5_path, start_index, end_index, padding, padding_value)
        ct_label = self.ct_sample.get_chunk_label(
            start_index, end_index,
            min_n_pe_slices_positive=min_n_pe_slices_positive)
        return ct_chunk, ct_label

    def get_jitter_slices(
            self, jitter_slices: Optional[float] = None):
        start_index = self.start_index
        end_index = self.end_index
        if jitter_slices is None:
            return start_index, end_index
        n_chunk_slices = end_index - start_index
        jitter_slices = abs(jitter_slices)
        max_jitter_slices = round(n_chunk_slices * jitter_slices)
        if max_jitter_slices >= n_chunk_slices:
            max_jitter_slices = n_chunk_slices - 1

        n_jitter_slices = torch.randint(
            max_jitter_slices, (1,)).item()
        direction = (torch.randn((1,)) > 0.5).to(torch.long).item()
        shift = n_jitter_slices * direction
        shift_start_index = start_index + shift
        shift_end_index = end_index + shift

        invalid_shift_end = shift_end_index <= 0
        invalid_shift_start = shift_start_index >= self.ct_sample.n_slices
        if invalid_shift_start or invalid_shift_end:
            # restore shift
            shift_start_index = start_index
            shift_end_index = end_index
        start_index = shift_start_index
        end_index = shift_end_index
        return start_index, end_index


class BaseDataset(
    Dataset, ABC, TrainingAndTestDatasetProtocol
):
    def __init__(
            self,
            xenv: Environment,
            split_mode: Literal['train', 'val', 'test'],
            load_size: Union[TypeImageSize, int],
            min_n_pe_slices_positive=4,
            process_dtype: str = 'float64',
            ignore_study_nums: Optional[list[int]] = None,
            tabular_top_k_feats: int = 8,
    ) -> None:
        super().__init__()
        distributor = xenv.distributor
        self._xenv = xenv.to_basic()
        self._split_mode = split_mode
        split_fold = str(self._xenv.split_fold)

        if ignore_study_nums is None:
            ignore_study_nums = []

        if len(ignore_study_nums) > 0:
            if distributor.is_main_process():
                _logger.info(
                    f'Ignoring study nums: {ignore_study_nums}.')

        self._load_size = container_utils.to_2tuple(load_size)
        self._min_n_pe_slices_positive = min_n_pe_slices_positive
        self._process_dtype = np.dtype(process_dtype)

        if distributor.is_main_process():
            _logger.info(
                f'Using '
                f'min_n_pe_slices_positive='
                f'{self._min_n_pe_slices_positive} '
                f'for mode {self._split_mode}.')

        info_root = os_utils.format_path_string(
            '/data/docker_home/gu/data/stanford_aimi')
        self._ct_hdf5_path = info_root / 'ct_data.hdf5'
        series_list_load_path = info_root / 'series_list.csv'
        cross_val_load_path = info_root / 'split_data_20241125.json'
        ct_statistics_load_path = info_root / 'ct_statistics.json'

        self._ct_statistics = _load_ct_statistics(
            ct_statistics_load_path)

        series_df = pl.read_csv(series_list_load_path)
        with cross_val_load_path.open('r') as f:
            valid_study_nums = json.load(
                f)[split_fold][self._split_mode]
        series_df = series_df.filter(
            pl.col('study_num').is_in(valid_study_nums))
        del valid_study_nums

        ct_table = {}
        unsatisfied_pe_cts = []
        for data in series_df.iter_rows(named=True):
            study_num = data['study_num']
            if study_num in ignore_study_nums:
                if distributor.is_main_process():
                    _logger.info(
                        f'Ignoring study num: {study_num}.')
                continue
            n_slices = data['num_slices']
            n_pe_slices = data['n_pe_idxs']
            patient_label = int(data['is_positive'])
            ct_label = int(n_pe_slices >= self._min_n_pe_slices_positive)
            if n_pe_slices >= self._min_n_pe_slices_positive:
                # "'2','3','4'" -> ['2', '3', '4']
                assert len(data['pe_idxs']) > 0
                pe_indices = data['pe_idxs'].strip().split(',')
                pe_indices = set(int(i) for i in pe_indices)
                assert len(pe_indices) == n_pe_slices, \
                    f'{len(pe_indices)} {n_pe_slices} {pe_indices}'
            else:
                if n_pe_slices > 0:
                    unsatisfied_pe_cts.append((
                        study_num, data['pe_idxs']))
                pe_indices = set()
            ct_sample = _CTSample(
                study_num=study_num,
                n_slices=n_slices,
                n_pe_slices=n_pe_slices,
                pe_indices=pe_indices,
                patient_label=patient_label,
                ct_label=ct_label,
                load_size=self._load_size,
                process_dtype=self._process_dtype,
            )
            ct_table[study_num] = ct_sample
        if len(unsatisfied_pe_cts) > 0:
            if distributor.is_main_process():
                _logger.info(
                    f'Unsatisfied PE CTs '
                    f'for mode {self._split_mode}: {unsatisfied_pe_cts}.')
        self._ct_table = ct_table
        self._tabular_table = self._read_tabular_sample_pool(
            distributor,
            split_fold,
            self._split_mode,
            top_k_feats=tabular_top_k_feats,
        )

        tabular_table = {}
        for k in self._ct_table:
            assert k in self._tabular_table, f'{k} not in tabular table'
            tabular_table[k] = self._tabular_table[k]
        self._tabular_table = tabular_table

    def _try_preload_ct(
            self,
            distributor: DistributorProtocol,
            n_workers: int,
            preload_ct: Union[Union[bool, int], float] = False,
    ) -> int:
        n_preload = 0
        if isinstance(preload_ct, bool):
            if preload_ct:
                n_preload = len(self._ct_table)
        elif isinstance(preload_ct, int):
            n_preload = int(preload_ct / distributor.world_size)
        elif isinstance(preload_ct, float):
            assert 0. <= preload_ct <= 1.
            n_preload = int(preload_ct * len(self._ct_table))
        else:
            raise ValueError(f'Invalid preload_ct: {preload_ct}.')

        n_loaded = 0
        if n_preload > 0 and len(self._ct_table) > 0:
            ct_pool = list(self._ct_table.values())
            args = []
            preload_flags = torch.randperm(len(ct_pool)) < n_preload
            _logger.info(
                f'Preloading {(n_loaded := preload_flags.to(torch.long).sum().item())} CT samples.'
            )
            for preload_flag, ct_sample in zip(preload_flags, ct_pool):
                args.append((
                    ct_sample, self._ct_hdf5_path, preload_flag))
            iterator = MultiProcessingAgent().run(
                args=args,
                func=_load_sample,
                n_workers=n_workers,
                mininterval=30, maxinterval=60,
                desc=f'Preloading CT samples ({self._split_mode})',
                progress_bar=distributor.is_main_process(),
            )
            ct_pool = list(iterator)
            self._ct_table = {
                ct_sample.study_num: ct_sample for ct_sample in ct_pool}
            del ct_pool
        return n_loaded

    @staticmethod
    def _read_tabular_sample_pool(
            distributor,
            split_fold: str,
            split_mode: str,
            top_k_feats: int,
    ):
        info_dir = Path('/data/docker_home/gu/data/stanford_aimi')
        cross_val_load_path = info_dir / 'split_data_20241125.json'
        tabular_dir = info_dir / 'tabular_data'
        tabular_key_table_path = (
                tabular_dir / 'clean_tabular_keys_with_shap.xlsx')
        tabular_data_path = (tabular_dir / 'clean_tabular_data.xlsx')
        with cross_val_load_path.open('r') as f:
            valid_study_nums = json.load(
                f)[str(split_fold)][split_mode]
        from .tabular import _read_tabular_samples
        sample_pool = _read_tabular_samples(
            tabular_data_path=tabular_data_path,
            tabular_key_table_path=tabular_key_table_path,
            top_k_feats=top_k_feats,
            valid_study_nums=valid_study_nums,
            verbose=distributor.is_main_process(),
        )
        sample_pool = {
            sample.study_num: sample for sample in sample_pool}
        return sample_pool


class BaseCTDataset(BaseDataset):
    def __init__(
            self,
            xenv: Environment,
            split_mode: Literal['train', 'val', 'test'],
            load_size: Union[TypeImageSize, int],
            image_size: Union[TypeImageSize, int],
            min_n_pe_slices_positive=4,
            use_balanced_sampling=False,
            preload_ct: Union[Union[bool, int], float] = False,
            n_workers: int = 8,
            process_dtype: str = 'float64',
            sampling_pool_size: int = -1,
            debug: bool = False,
            ignore_study_nums: Optional[list[int]] = None,
    ) -> None:
        super().__init__(
            xenv=xenv,
            split_mode=split_mode,
            load_size=load_size,
            min_n_pe_slices_positive=min_n_pe_slices_positive,
            process_dtype=process_dtype,
            ignore_study_nums=ignore_study_nums,
        )
        n_workers = min(n_workers, self._xenv.n_workers)

        distributor = xenv.distributor
        self._debug = debug
        self._use_balanced_sampling = use_balanced_sampling
        self._image_size = container_utils.to_2tuple(image_size)

        if self._debug:
            _logger.warning('Debugging mode is enabled.')

        if self._debug:
            sampling_pool_size = 5

        if sampling_pool_size > 0 and distributor.world_size > 1:
            sampling_pool_size = math.ceil(
                sampling_pool_size / distributor.world_size)
        self._sampling_pool_size = sampling_pool_size

        ct_pool_size = len(self._ct_table)
        n_sharded_samples = ct_pool_size
        if distributor.is_distributed():
            ct_pool = list(self._ct_table.values())
            n_sharded_samples, ct_pool = distributor.shard_data_pool(
                ct_pool)
            _logger.info(
                f'Sharded '
                f'{len(ct_pool)}/{n_sharded_samples}/{ct_pool_size} '
                f'Samples.'
            )
            ct_pool_size = len(ct_pool)
            self._ct_table = {
                ct_sample.study_num: ct_sample for ct_sample in ct_pool}
            self._tabular_table = {
                study_num: self._tabular_table[study_num]
                for study_num in self._ct_table
            }
            del ct_pool
        self._n_sharded_samples = n_sharded_samples
        self._sample_pool_size = ct_pool_size
        del n_sharded_samples, ct_pool_size

        self._try_preload_ct(
            distributor, n_workers, preload_ct)

        self._ct_pool = list(self._ct_table.values())
        del self._ct_table
        ct_labels = [ct_sample.ct_label for ct_sample in self._ct_pool]

        sample_weights = container_utils.calc_sampling_weights(
            ct_labels, balanced=self._use_balanced_sampling)
        with torch.no_grad():
            self._sample_weights = torch.from_numpy(sample_weights)

        self._train_modes = {'train'}
        self._test_modes = {'val', 'test'}

    def __len__(self) -> int:
        if self._sampling_pool_size > 0:
            return self._sampling_pool_size
        return self._n_sharded_samples

    def is_sharded(self) -> bool:
        return True

    @torch.no_grad()
    def __getitem__(self, index):

        n_sharded_samples = self._n_sharded_samples
        if self._sampling_pool_size > 0:
            n_sharded_samples = self._sampling_pool_size
        use_sampling_train = (
                self._use_balanced_sampling
                or self._sampling_pool_size > 0
        )
        index, duplicated = parse_index_sampling(
            index=index,
            n_sharded_samples=n_sharded_samples,
            sample_pool_size=self._sample_pool_size,
            split_mode=self._split_mode,
            train_modes=self._train_modes,
            test_modes=self._test_modes,
            sample_weights=self._sample_weights,
            use_sampling_train=use_sampling_train,
        )

        ct_sample = self._ct_pool[index]
        tabular_sample = self._tabular_table[ct_sample.study_num]
        assert tabular_sample.label == ct_sample.patient_label, \
            f'{tabular_sample.label} {ct_sample.patient_label}'
        if ct_sample.ct is None:
            copy_data = False
            ct_sample = copy.deepcopy(ct_sample)
            ct_sample.load(self._ct_hdf5_path)
        else:
            # preloaded sample, require copy.
            copy_data = True

        ct = ct_sample.ct.astype(
            self._process_dtype, copy=copy_data)

        ct = self._augment_ct(ct)

        # Resize
        if self._image_size != self._load_size:
            ct = image_utils.batch_resize(
                ct, self._image_size, 1)

        # normalize
        ct = _z_norm_ct(
            ct,
            self._ct_statistics.astype(self._process_dtype, copy=False),
        )

        ct = torch.from_numpy(ct.astype(np.float32))
        ct = ct[None, ...]  # (D, H, W) -> (C, D, H, W)
        ct_statistics = torch.from_numpy(self._ct_statistics)  # (4,)
        ct_label = torch.tensor(ct_sample.ct_label, dtype=torch.long)
        patient_label = torch.tensor(
            ct_sample.patient_label, dtype=torch.long)
        study_num = torch.tensor(
            ct_sample.study_num, dtype=torch.long)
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
            'image': ct,
            'cont_feats': cont_feats,
            'cat_feats': cat_feats,
            'image_statistics': ct_statistics,
            'label': ct_label,
            'ct_label': ct_label,
            'patient_label': patient_label,
            'study_num': study_num,
            'duplicated': duplicated,
        }

    @abstractmethod
    def _augment_ct(self, ct: npt.NDArray) -> npt.NDArray:
        raise NotImplementedError


class CTTestDataset(BaseCTDataset, TestDatasetProtocol):
    @override
    def __init__(
            self,
            xenv: Environment,
            split_mode: Literal['train', 'val', 'test'],
            image_size: Union[TypeImageSize, int],
            min_n_pe_slices_positive=4,
            preload_ct: Union[Union[bool, int], float] = False,
            n_workers: int = 8,
            process_dtype: str = 'float64',
            debug: bool = False,
            ignore_study_nums: Optional[list[int]] = None,
    ) -> None:
        super().__init__(
            xenv=xenv,
            split_mode=split_mode,
            load_size=image_size,
            image_size=image_size,
            min_n_pe_slices_positive=min_n_pe_slices_positive,
            use_balanced_sampling=False,
            preload_ct=preload_ct,
            n_workers=n_workers,
            process_dtype=process_dtype,
            debug=debug,
            ignore_study_nums=ignore_study_nums,
        )


    def _augment_ct(self, ct: npt.NDArray) -> npt.NDArray:
        return ct


class BaseCTChunkDataset(BaseDataset):
    @override
    def __init__(
            self,
            xenv: Environment,
            split_mode: Literal['train', 'val', 'test'],
            load_size: Union[TypeImageSize, int],
            image_size: Union[TypeImageSize, int],
            chunk_size=24,
            preload_ct: Union[Union[bool, int], float] = False,
            n_workers: int = 8,
            use_balanced_sampling: bool = False,
            jitter_slices: Optional[float] = None,
            min_n_pe_slices_positive=4,
            process_dtype: str = 'float64',
            sampling_pool_size: int = -1,
            debug: bool = False,
            match_patient_label = False,
    ) -> None:
        super().__init__(
            xenv=xenv,
            split_mode=split_mode,
            load_size=load_size,
            min_n_pe_slices_positive=min_n_pe_slices_positive,
            process_dtype=process_dtype,
        )
        self._debug = debug
        if self._debug:
            _logger.warning('Debug mode is enabled.')
        distributor = xenv.distributor
        self._image_size = container_utils.to_2tuple(image_size)
        self._chunk_size = chunk_size
        self._preload_ct = preload_ct
        n_workers = min(n_workers, self._xenv.n_workers)
        self._use_balanced_sampling = use_balanced_sampling
        self._jitter_slices = jitter_slices

        if self._debug:
            sampling_pool_size = 100

        if sampling_pool_size > 0 and distributor.world_size > 1:
            sampling_pool_size = math.ceil(
                sampling_pool_size / distributor.world_size)
        self._sampling_pool_size = sampling_pool_size

        ct_chunk_pool = []
        count = 0
        for _, ct_sample in self._ct_table.items():
            n_slices = ct_sample.n_slices
            chunk_indices = calc_chunk_indices(
                n_slices, self._chunk_size)
            for i, (start_index, end_index) in enumerate(chunk_indices):
                chunk_label = ct_sample.get_chunk_label(
                    start_index, end_index,
                    min_n_pe_slices_positive=min_n_pe_slices_positive,
                )
                if match_patient_label:
                    if chunk_label != ct_sample.patient_label:
                        continue
                ct_chunk_sample = _CTChunkSample(
                    chunk_id=i,
                    ct_sample=ct_sample,
                    start_index=start_index,
                    end_index=end_index,
                )
                ct_chunk_pool.append(ct_chunk_sample)
                count += 1

        ct_chunk_pool_size = len(ct_chunk_pool)
        n_sharded_samples = ct_chunk_pool_size
        if distributor.world_size > 1:
            n_sharded_samples, ct_chunk_pool = \
                distributor.shard_data_pool(ct_chunk_pool)
            _logger.info(
                f'Sharded '
                f'{len(ct_chunk_pool)}/{n_sharded_samples}/{ct_chunk_pool_size} '
                f'Samples.'
            )
            ct_chunk_pool_size = len(ct_chunk_pool)
            valid_study_nums = set()
            for ct_chunk_sample in ct_chunk_pool:
                valid_study_nums.add(ct_chunk_sample.ct_sample.study_num)
            self._ct_table = {
                study_num: self._ct_table[study_num]
                for study_num in valid_study_nums
            }
            self._tabular_table = {
                study_num: self._tabular_table[study_num]
                for study_num in self._ct_table
            }
            del valid_study_nums
        self._n_sharded_samples = n_sharded_samples
        self._sample_pool_size = ct_chunk_pool_size
        del n_sharded_samples, ct_chunk_pool_size

        n_loaded = self._try_preload_ct(
            distributor, n_workers, preload_ct)
        if n_loaded > 0:
            for ct_chunk_sample in ct_chunk_pool:
                ct_chunk_sample.ct_sample = self._ct_table[
                    ct_chunk_sample.ct_sample.study_num]
        del n_loaded

        self._ct_chunk_pool = ct_chunk_pool
        del ct_chunk_pool

        chunk_labels = []
        for ct_chunk_sample in self._ct_chunk_pool:
            ct_sample = ct_chunk_sample.ct_sample
            label = ct_sample.get_chunk_label(
                ct_chunk_sample.start_index,
                ct_chunk_sample.end_index,
                min_n_pe_slices_positive=min_n_pe_slices_positive,
            )
            chunk_labels.append(label)

        sample_weights = container_utils.calc_sampling_weights(
            chunk_labels, balanced=use_balanced_sampling)
        del chunk_labels
        with torch.no_grad():
            self._sample_weights = torch.from_numpy(sample_weights)

        self._train_modes = {'train'}
        self._test_modes = {'val', 'test'}

    def __len__(self) -> int:
        if self._sampling_pool_size > 0:
            return self._sampling_pool_size
        return self._n_sharded_samples

    def is_sharded(self) -> bool:
        return True

    @torch.no_grad()
    def __getitem__(self, index):

        n_sharded_samples = self._n_sharded_samples
        if self._sampling_pool_size > 0:
            n_sharded_samples = self._sampling_pool_size
        use_sampling_train = (
                self._use_balanced_sampling
                or self._sampling_pool_size > 0
        )
        index, duplicated = parse_index_sampling(
            index=index,
            n_sharded_samples=n_sharded_samples,
            sample_pool_size=self._sample_pool_size,
            split_mode=self._split_mode,
            train_modes=self._train_modes,
            test_modes=self._test_modes,
            sample_weights=self._sample_weights,
            use_sampling_train=use_sampling_train,
        )

        ct_chunk_sample = self._ct_chunk_pool[index]
        ct_sample = ct_chunk_sample.ct_sample
        tabular_sample = self._tabular_table[ct_sample.study_num]
        if ct_sample.ct is None:
            copy_data = False
        else:
            # preloaded sample, require copy.
            copy_data = True
        ct_chunk, ct_chunk_label = ct_chunk_sample.get_chunk_and_label(
            self._ct_hdf5_path,
            jitter_slices=self._jitter_slices,
            min_n_pe_slices_positive=self._min_n_pe_slices_positive
        )
        ct_chunk = ct_chunk.astype(self._process_dtype, copy=copy_data)

        # Augment
        ct_chunk = self._augment_ct_chunk(ct_chunk)

        # Resize
        if self._image_size != self._load_size:
            ct_chunk = image_utils.batch_resize(
                ct_chunk, self._image_size, 1)

        # normalize
        ct_chunk = _z_norm_ct(
            ct_chunk,
            self._ct_statistics.astype(self._process_dtype, copy=False),
        )

        ct_chunk = torch.from_numpy(ct_chunk.astype(np.float32))
        ct_chunk = ct_chunk[None, ...]  # (D, H, W) -> (C, D, H, W)
        ct_statistics = torch.from_numpy(self._ct_statistics)  # (4,)
        ct_chunk_label = torch.tensor(ct_chunk_label, dtype=torch.long)
        ct_label = torch.tensor(ct_sample.ct_label, dtype=torch.long)
        patient_label = torch.tensor(ct_sample.patient_label, dtype=torch.long)
        study_num = torch.tensor(
            ct_sample.study_num, dtype=torch.long)
        chunk_id = torch.tensor(
            ct_chunk_sample.chunk_id, dtype=torch.long)
        start_index = torch.tensor(
            ct_chunk_sample.start_index, dtype=torch.long)
        end_index = torch.tensor(
            ct_chunk_sample.end_index, dtype=torch.long)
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
            'image': ct_chunk,
            'cont_feats': cont_feats,
            'cat_feats': cat_feats,
            'image_statistics': ct_statistics,
            'label': ct_chunk_label,
            'ct_label': ct_label,
            'patient_label': patient_label,
            'study_num': study_num,
            'chunk_id': chunk_id,
            'start_index': start_index,
            'end_index': end_index,
            'duplicated': duplicated,
        }

    @abstractmethod
    def _augment_ct_chunk(self, ct: npt.NDArray) -> npt.NDArray:
        raise NotImplementedError

class CTChunkTrainingDataset(BaseCTChunkDataset, TrainingDatasetProtocol):
    @override
    def __init__(
            self,
            xenv: Environment,
            load_size: Union[TypeImageSize, int],
            image_size: Union[TypeImageSize, int],
            split_mode: Literal['train', 'val', 'test'] = 'train',
            chunk_size=24,
            preload_ct: Union[Union[bool, int], float] = False,
            n_workers: int = 8,
            min_n_pe_slices_positive=4,
            use_balanced_sampling: bool = False,
            jitter_slices: Optional[float] = None,
            process_dtype: str = 'float64',
            sampling_pool_size: int = -1,
            debug: bool = False,
            match_patient_label=False,
    ) -> None:
        super().__init__(
            xenv=xenv,
            split_mode=split_mode,
            load_size=load_size,
            image_size=image_size,
            chunk_size=chunk_size,
            preload_ct=preload_ct,
            n_workers=n_workers,
            min_n_pe_slices_positive=min_n_pe_slices_positive,
            use_balanced_sampling=use_balanced_sampling,
            jitter_slices=jitter_slices,
            process_dtype=process_dtype,
            sampling_pool_size=sampling_pool_size,
            debug=debug,
            match_patient_label=match_patient_label,
        )

        from .modules.trivial_augment import TrivialAugmentWideCTChunk
        self._transformer = TrivialAugmentWideCTChunk()

    @torch.no_grad()
    def _augment_ct_chunk(
            self, ct: npt.NDArray) -> npt.NDArray:
        # CT: (N, H, W)
        flipping_flags = torch.rand(3) >= 0.5  # (0, 1, 1) or (1, 0, 1) ...
        for i, flag in enumerate(flipping_flags):
            if flag:
                ct = np.flip(ct, axis=i)
        try:
            ct = torch.from_numpy(ct)
        except ValueError:
            ct = torch.from_numpy(ct.copy())
        ct = self._transformer(ct).numpy()
        return ct


class CTChunkTestDataset(BaseCTChunkDataset, TestDatasetProtocol):

    @override
    def __init__(
            self,
            xenv: Environment,
            split_mode: Literal['train', 'val', 'test'],
            image_size: Union[TypeImageSize, int],
            load_size: Optional[Union[TypeImageSize, int]] = None,
            chunk_size=24,
            preload_ct: Union[Union[bool, int], float] = False,
            n_workers: int = 8,
            min_n_pe_slices_positive=4,
            process_dtype: str = 'float64',
            debug: bool = False,
            match_patient_label=False,
    ) -> None:
        if load_size is None:
            load_size = image_size
        super().__init__(
            xenv=xenv,
            split_mode=split_mode,
            load_size=load_size,
            image_size=image_size,
            chunk_size=chunk_size,
            preload_ct=preload_ct,
            n_workers=n_workers,
            min_n_pe_slices_positive=min_n_pe_slices_positive,
            use_balanced_sampling=False,
            jitter_slices=None,
            process_dtype=process_dtype,
            debug=debug,
            match_patient_label=match_patient_label,
        )

    def _augment_ct_chunk(
            self, ct: npt.NDArray) -> npt.NDArray:
        return ct

def _load_ct_statistics(load_path: Path) -> npt.NDArray[np.float64]:
    with load_path.open('r') as f:
        data = json.load(f)
    res = [data['min'], data['max'], data['mean'], data['std']]
    res = np.asarray(res).astype(np.float64)
    return res


def _z_norm_ct(
        ct: npt.NDArray, statistics: npt.NDArray
) -> npt.NDArray:
    _, _, mean, std = statistics
    return (ct - mean) / std


def _z_denorm_ct(
        ct: npt.NDArray, statistics: npt.NDArray
) -> npt.NDArray:
    _, _, mean, std = statistics
    return ct * std + mean


def _load_sample(
        ct_sample: _CTSample, hdf5_path: Path, load=True) -> _CTSample:
    if load:
        return ct_sample.load(hdf5_path)
    else:
        return ct_sample


def _chunk_indices_check(n_slices, start_index, end_index):
    assert start_index < end_index, f'{start_index} {end_index}'
    assert start_index < n_slices, f'{start_index} {n_slices}'
    assert end_index > 0, f'{end_index}'


def calc_chunk_indices(n_slices: int, chunk_size: int) -> List[Tuple[int, int]]:
    n_chunks = math.ceil(n_slices / chunk_size)
    n_pad_slices = n_chunks * chunk_size - n_slices
    chunk_indices = []

    if n_pad_slices > 0:
        n_shift_slices_top = n_pad_slices // 2
    else:
        n_shift_slices_top = 0

    for i in range(n_chunks):
        start_index = i * chunk_size - n_shift_slices_top
        end_index = start_index + chunk_size
        chunk_indices.append((start_index, end_index))
    return chunk_indices


def parse_index_sampling(
        index: int,
        n_sharded_samples: int,
        sample_pool_size: int,
        split_mode: str,
        train_modes: Set[str],
        test_modes: Set[str],
        sample_weights: torch.Tensor,
        use_sampling_train: bool = False,
):
    if index >= n_sharded_samples:
        raise IndexError(
            f'Index {index} out of {n_sharded_samples}.')
    assert len(sample_weights) == sample_pool_size, \
        f'{len(sample_weights)} {sample_pool_size}'

    sampling = False
    duplicated = False
    if split_mode in train_modes:
        if use_sampling_train:
            sampling = True
        elif index >= sample_pool_size:
            sampling = True
    else:
        assert split_mode in test_modes
        if index >= sample_pool_size:
            duplicated = True

    # Pre-sampling here to avoid stochastic sampling
    # to avoid asynchronous sampling among worlds
    # if function get called outside of Dataset __getitem__.
    with torch.no_grad():
        sampled_index = torch.multinomial(
            sample_weights,
            num_samples=1,
        ).item()

    if sampling:
        index = sampled_index
    else:
        index = index % sample_pool_size
    return index, duplicated