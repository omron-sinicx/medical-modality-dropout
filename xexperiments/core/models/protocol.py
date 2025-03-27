#  Copyright (c) 2024.
#  by Yi GU <yi.gu@sinicx.com>,
#  OMRON SINIC X.
#  All rights reserved.
#  This file can not be copied and/or distributed
#  without the express permission of Yi GU.


from typing import Protocol, runtime_checkable
from typing import List, Dict, Union, Any
from abc import abstractmethod
from pathlib import Path
import torch
from torch.utils.data import DataLoader
import numpy.typing as npt
from typing import Optional
from xmodules.utils.typing import TypeNPDTypeFloat

from ..data.protocol import DataModuleProtocol


@runtime_checkable
class ModelProtocol(Protocol):

    @abstractmethod
    def validate_init(self) -> None:
        raise NotImplementedError

    @abstractmethod
    def load_product(
            self, load_dir: Path, prefix='latest', strict=True) -> None:
        raise NotImplementedError

    @abstractmethod
    def switch_mode(self, train=True) -> None:
        raise NotImplementedError

    @abstractmethod
    def train_mode(self) -> None:
        raise NotImplementedError

    @abstractmethod
    def eval_mode(self) -> None:
        raise NotImplementedError

    @abstractmethod
    def _register_product(
            self, name: str, net: torch.nn.Module) -> None:
        raise NotImplementedError

    @abstractmethod
    def _unregister_product(
            self, name: str) -> None:
        raise NotImplementedError


@runtime_checkable
class TrainingModelProtocol(ModelProtocol, Protocol):

    @abstractmethod
    def validate_init(self) -> None:
        raise NotImplementedError

    @property
    @abstractmethod
    def current_epoch(self) -> int:
        raise NotImplementedError

    @property
    @abstractmethod
    def n_epochs(self) -> int:
        raise NotImplementedError

    @abstractmethod
    def get_current_learning_rates(self) -> List[float]:
        raise NotImplementedError

    @abstractmethod
    def epoch_step(self) -> None:
        """ Called after every epoch """
        raise NotImplementedError

    @abstractmethod
    def train_epoch(
            self, dataloader: DataLoader) -> Dict[str, float]:
        raise NotImplementedError

    @abstractmethod
    def test_epoch(
            self, dataloader: DataLoader) -> Dict[str, float]:
        raise NotImplementedError

    @abstractmethod
    def visualize_epoch(
            self, dataloader: DataLoader
    ) -> Dict[str, Union[torch.Tensor, npt.NDArray[TypeNPDTypeFloat]]]:
        raise NotImplementedError

    @abstractmethod
    def save_checkpoint(self, save_path: Path, prefix='latest') -> None:
        raise NotImplementedError

    @abstractmethod
    def load_checkpoint(self, load_dir: Path, prefix='latest') -> None:
        raise NotImplementedError

    @abstractmethod
    def save_product(self, save_dir: Path, prefix='latest') -> None:
        raise NotImplementedError


@runtime_checkable
class TestModelProtocol(ModelProtocol, Protocol):

    @abstractmethod
    def test_and_save(
            self,
            save_dir: Path,
            datamodule: Optional[DataModuleProtocol] = None,
    ) -> None:
        raise NotImplementedError
