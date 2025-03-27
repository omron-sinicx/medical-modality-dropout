#  Copyright (c) 2024.
#  by Yi GU <yi.gu@sinicx.com>,
#  OMRON SINIC X.
#  All rights reserved.
#  This file can not be copied and/or distributed
#  without the express permission of Yi GU.


from typing import (
    Protocol, Sized, Optional, Any, runtime_checkable, TypeAlias, Union, List)
from abc import abstractmethod

from torch.utils.data import DataLoader

TypeDataLoader: TypeAlias = Union[DataLoader, List[DataLoader]]


@runtime_checkable
class DatasetProtocol(Sized, Protocol):
    @abstractmethod
    def __getitem__(self, index: int) -> Any:
        raise NotImplementedError

    @abstractmethod
    def is_sharded(self) -> bool:
        raise NotImplementedError


@runtime_checkable
class TrainingAndTestDatasetProtocol(DatasetProtocol, Protocol):
    pass


@runtime_checkable
class TrainingDatasetProtocol(TrainingAndTestDatasetProtocol, Protocol):
    pass


@runtime_checkable
class TestDatasetProtocol(TrainingAndTestDatasetProtocol, Protocol):
    pass


@runtime_checkable
class VisualizationDatasetProtocol(DatasetProtocol, Protocol):
    @abstractmethod
    def set_epoch(self, epoch: int) -> None:
        raise NotImplementedError


@runtime_checkable
class DataModuleProtocol(Protocol):

    @abstractmethod
    def set_epoch(self, epoch: int) -> None:
        raise NotImplementedError

    @property
    @abstractmethod
    def training_dataloader(self) -> Optional[DataLoader]:
        raise NotImplementedError

    @property
    @abstractmethod
    def test_dataloader(self) -> Optional[TypeDataLoader]:
        raise NotImplementedError

    @property
    @abstractmethod
    def visualization_dataloader(self) -> Optional[TypeDataLoader]:
        raise NotImplementedError

    @property
    @abstractmethod
    def validation_dataloader(self) -> Optional[TypeDataLoader]:
        raise NotImplementedError

