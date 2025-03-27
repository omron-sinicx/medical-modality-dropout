#  Copyright (c) 2024.
#  by Yi GU <yi.gu@sinicx.com>,
#  OMRON SINIC X.
#  All rights reserved.
#  This file can not be copied and/or distributed
#  without the express permission of Yi GU.
import copy
import logging

from torch.utils.data import Dataset, DataLoader, DistributedSampler
from typing import Optional, Union, Any, TypeAlias, List, Dict
from xmodules.environment import Environment
from xmodules.utils import import_utils
from xmodules.utils.typing import TypeConfig
from xmodules.logger import Logger
from .protocol import (
    DataModuleProtocol,
    TestDatasetProtocol,
    TrainingDatasetProtocol,
    VisualizationDatasetProtocol,
    TypeDataLoader,
)


_logger: Union[Logger, Logger] = logging.getLogger(__name__)

TypeTrainingDataset: TypeAlias = Union[
    TrainingDatasetProtocol, Dataset]
TypeTestDataset: TypeAlias = Union[
    TestDatasetProtocol, Dataset]
TypeVisualizationDataset: TypeAlias = Union[
    VisualizationDatasetProtocol, Dataset]
TypeDataset: TypeAlias = Union[
    Union[TypeTrainingDataset, TypeTestDataset],
    TypeVisualizationDataset,
]
TypeDatasetConfig: TypeAlias = Union[TypeConfig, List[TypeConfig]]
TypeBatchSize: TypeAlias = Union[int, List[int]]
TypeLoadingWorker: TypeAlias = Union[int, List[int]]


class DataModule(DataModuleProtocol):
    def __init__(
            self,
            xenv: Environment,
            training_batch_size: int = 1,
            test_batch_size: TypeBatchSize = 1,
            validation_batch_size: TypeBatchSize = 1,
            visualization_batch_size: TypeBatchSize = 1,
            training_dataset_config: Optional[TypeConfig] = None,
            test_dataset_config: Optional[TypeDatasetConfig] = None,
            validation_dataset_config: Optional[TypeDatasetConfig] = None,
            visualization_dataset_config: Optional[TypeDatasetConfig] = None,
            n_training_loading_workers: TypeLoadingWorker = 0,
            n_test_loading_workers: TypeLoadingWorker = 0,
            n_validation_loading_workers: TypeLoadingWorker = 0,
            n_visualization_loading_workers: TypeLoadingWorker = 0,
            test_dataset_use_worker_init=False,
            validation_dataset_use_worker_init=False,
            multiprocessing_context: Optional[Any] = None,
    ):
        self._xenv = xenv

        self._training_dataloader: Optional[DataLoader] = None
        self._test_dataloader: Optional[TypeDataLoader] = None
        self._visualization_dataloader: Optional[TypeDataLoader] = None
        self._validation_dataloader: Optional[TypeDataLoader] = None

        if training_dataset_config is not None:
            self._training_dataloader = self._get_dataloader(
                dataset_config=training_dataset_config,
                batch_size=training_batch_size,
                shuffle=True,
                n_workers=n_training_loading_workers,
                use_worker_init=True,
                message_prefix='Training',
                multiprocessing_context=multiprocessing_context,
            )
            assert not isinstance(self._training_dataloader, list)

        if test_dataset_config is not None:
            self._test_dataloader = self._get_dataloader(
                dataset_config=test_dataset_config,
                batch_size=test_batch_size,
                shuffle=False,
                n_workers=n_test_loading_workers,
                use_worker_init=test_dataset_use_worker_init,
                message_prefix='Test',
                multiprocessing_context=multiprocessing_context,
            )

        if validation_dataset_config is not None:
            self._validation_dataloader = self._get_dataloader(
                dataset_config=validation_dataset_config,
                batch_size=validation_batch_size,
                shuffle=False,
                n_workers=n_validation_loading_workers,
                use_worker_init=validation_dataset_use_worker_init,
                message_prefix='Validation',
                multiprocessing_context=multiprocessing_context,
            )

        if visualization_dataset_config is not None:
            self._visualization_dataloader = self._get_visualization_dataloader(
                dataset_config=visualization_dataset_config,
                batch_size=visualization_batch_size,
                shuffle=False,
                n_workers=n_visualization_loading_workers,
                use_worker_init=False,
                message_prefix='Visualization',
                multiprocessing_context=multiprocessing_context,
            )


    def set_epoch(self, epoch: int) -> None:
        dataloaders = (
            self._training_dataloader,
            self._test_dataloader,
            self._visualization_dataloader,
            self._validation_dataloader
        )
        tags = ('training', 'test', 'visualization', 'validation')
        for tag, dataloader in zip(tags, dataloaders):
            if dataloader is None:
                continue

            if not isinstance(dataloader, list):
                dataloader = [dataloader]

            for i_dataloader in dataloader:
                dataset: Dataset = i_dataloader.dataset
                if hasattr(dataset, 'set_epoch'):
                    if self._xenv.distributor.is_main_process():
                        _logger.info_once(
                            f'found set_epoch in {tag} dataset.')
                    dataset.set_epoch(epoch=epoch)
                sampler = i_dataloader.sampler
                if hasattr(sampler, 'set_epoch'):
                    _logger.info_once(
                        f'found set_epoch in {tag} sampler.')
                    sampler.set_epoch(epoch=epoch)

    @property
    def training_dataloader(self) -> Optional[DataLoader]:
        return self._training_dataloader

    @property
    def test_dataloader(self) -> Optional[TypeDataLoader]:
        return self._test_dataloader

    @property
    def visualization_dataloader(self) -> Optional[TypeDataLoader]:
        return self._visualization_dataloader

    @property
    def validation_dataloader(
            self) -> Optional[TypeDataLoader]:
        return self._validation_dataloader

    def _get_dataset(self, dataset_config: TypeConfig, **kwargs) -> TypeDataset:
        dataset_config_ = copy.deepcopy(dataset_config)
        dataset_config_['class'] = \
            f'xexperiments.core.data.{dataset_config_["class"]}'
        return import_utils.get_object_from_config(
            dataset_config_,
            xenv=self._xenv,
            **kwargs
        )

    def _get_dataloader(
            self,
            dataset_config: TypeDatasetConfig,
            batch_size: TypeBatchSize,
            shuffle,
            n_workers,
            use_worker_init,
            message_prefix: str,
            dataset_kwargs=None,
            multiprocessing_context=None,
    ) -> Union[DataLoader, List[DataLoader]]:
        if dataset_kwargs is None:
            dataset_kwargs = {}
        distributor = self._xenv.distributor
        is_distributed = distributor.is_distributed()
        dataset_config, batch_size, n_workers, dataset_kwargs = _format_dataset_config_n_batch_size(
            dataset_config=dataset_config,
            batch_size=batch_size,
            n_workers=n_workers,
            dataset_kwargs=dataset_kwargs,
            error_prefix=message_prefix,
            xenv=self._xenv,
        )
        dataset_config: List[TypeConfig]
        batch_size: List[int]

        if distributor.is_main_process():
            _logger.info(f'Initializing {message_prefix} dataset.')
            _logger.info(
                f'Using training batch size on a rank: '
                f'{batch_size[0] if len(batch_size) == 1 else batch_size}.')

        dataloaders = []
        for i_dataset_config, i_batch_size, i_n_workers, i_dataset_kwargs in zip(
                dataset_config, batch_size, n_workers, dataset_kwargs):
            dataset = self._get_dataset(
                i_dataset_config, **i_dataset_kwargs)
            sampler = None
            if is_distributed and not dataset.is_sharded():
                sampler = DistributedSampler(dataset, shuffle=shuffle)
            worker_init_fn = None
            if use_worker_init:
                worker_init_fn = distributor.get_dataloader_worker_init_fn()
            dataloader = DataLoader(
                dataset,
                batch_size=i_batch_size,
                shuffle=sampler is None if shuffle else False,
                sampler=sampler,
                num_workers=i_n_workers,
                worker_init_fn=worker_init_fn,
                pin_memory=True,
                multiprocessing_context=multiprocessing_context,
            )
            dataloaders.append(dataloader)
        if len(dataloaders) == 1:
            return dataloaders[0]
        assert len(dataloaders) > 1, f'{len(dataloaders)}'
        return dataloaders

    def _get_visualization_dataloader(
            self,
            dataset_config: TypeDatasetConfig,
            batch_size: TypeBatchSize,
            shuffle,
            n_workers,
            use_worker_init,
            message_prefix: str,
            multiprocessing_context=None,
    ):
        if self._test_dataloader is not None:
            source_dataloader = self._test_dataloader
        elif self._validation_dataloader is not None:
            source_dataloader = self._validation_dataloader
        else:
            raise RuntimeError('No source dataloader found.')

        if not isinstance(source_dataloader, list):
            source_dataloader = [source_dataloader]
        if not isinstance(dataset_config, list):
            dataset_config = [dataset_config]

        assert len(source_dataloader) == len(dataset_config), \
            f'{len(source_dataloader)}, {len(dataset_config)}'

        dataset_kwargs = [
            {'dataset': dl.dataset} for dl in source_dataloader]


        return self._get_dataloader(
            dataset_config=dataset_config,
            batch_size=batch_size,
            shuffle=shuffle,
            n_workers=n_workers,
            use_worker_init=use_worker_init,
            message_prefix=message_prefix,
            dataset_kwargs=dataset_kwargs,
            multiprocessing_context=multiprocessing_context,
        )


def _adopt_distributed_batch_size(
        batch_size: int,
        world_size: int,
        error_prefix: str,
) -> int:
    if batch_size % world_size != 0:
        raise RuntimeError(
            f'{error_prefix} batch size {batch_size} dose not '
            f'work with world size {world_size}.'
        )
    return batch_size // world_size


def _format_dataset_config_n_batch_size(
        dataset_config: TypeDatasetConfig,
        batch_size: Union[int, List[int]],
        n_workers: Union[int, List[int]],
        dataset_kwargs: Union[Dict[str, Any], List[Dict[str, Any]]],
        error_prefix: str,
        xenv: Environment,
):
    if not isinstance(dataset_config, list):
        dataset_config = [dataset_config]

    if not isinstance(batch_size, list):
        batch_size = [batch_size] * len(dataset_config)

    if not isinstance(n_workers, list):
        n_workers = [n_workers] * len(dataset_config)
    if not isinstance(dataset_kwargs, list):
        dataset_kwargs = [dataset_kwargs] * len(dataset_config)

    assert (
            len(batch_size) == len(dataset_config)
            and len(n_workers) == len(dataset_config)
            and len(dataset_kwargs) == len(dataset_config)
    ), f'{len(batch_size)}, {len(dataset_config)}, {len(n_workers)}, {len(dataset_kwargs)}'

    batch_size = [
        _adopt_distributed_batch_size(
            bs, xenv.distributor.world_size, error_prefix)
        for bs in batch_size
    ]
    n_workers = [min(nw, xenv.n_workers) for nw in n_workers]
    return dataset_config, batch_size, n_workers, dataset_kwargs
