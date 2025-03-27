#  Copyright (c) 2024.
#  by Yi GU <yi.gu@sinicx.com>,
#  OMRON SINIC X.
#  All rights reserved.
#  This file can not be copied and/or distributed
#  without the express permission of Yi GU.
from typing import ContextManager, Union
import os
from .base_distributor import BaseDistributor
from lightning import Fabric
from lightning.fabric.fabric import _FabricModule
from lightning.fabric.strategies import DeepSpeedStrategy, DDPStrategy, SingleDeviceStrategy
# from accelerate import Accelerator
import torch
from lightning.fabric.wrappers import _unwrap_objects, _unwrap_compiled
import logging
from typing import Callable, Dict, Any, Optional
import functools
from .utils import pl_worker_init_function
from typing import List, Tuple, TypeAlias
from torch._dynamo import OptimizedModule
from torch.optim import Optimizer
from xmodules.utils import dist_utils
from contextlib import ExitStack, contextmanager, nullcontext
from typing import override
from typing import Literal

from fsspec import register_implementation
from fsspec.implementations.local import LocalFileOpener, LocalFileSystem
import shutil


TypeModule: TypeAlias = Union[
    Union[Optimizer, torch.nn.Module],
    Union[_FabricModule, OptimizedModule]
]


_logger = logging.getLogger(__name__)


class FabricDistributor(BaseDistributor):

    @override
    def __init__(
            self,
            seed=831,
            tracker='tb',
            float32_matmul_precision: Literal[
                'highest', 'high', 'medium'] = 'highest',
            precision: Literal[
                '32-true', '16-mixed', '16-true', 'bf16-mixed', 'bf16-true'
            ] = '32-true'
    ):
        super().__init__(
            backend='fabric',
            seed=seed,
            tracker=tracker,
            float32_matmul_precision=float32_matmul_precision,
        )

        # Hack to replace file system that use copy2 with ours that use copyfile
        register_implementation(
            'file', XLocalFileSystem, clobber=True)
        register_implementation(
            'local', XLocalFileSystem, clobber=True)

        n_nodes = 1
        n_devices = 1 if torch.cuda.is_available() else 0
        _logger.info(
            f'CUDA available is {torch.cuda.is_available()}.')
        # Check if in slurm
        if dist_utils.is_running_on_slurm():
            # in slurm check if multi devices
            n_nodes = int(os.environ['SLURM_NNODES'])
            n_devices_tpn = int(os.environ.get('SLURM_NTASKS_PER_NODE', 0))
            n_devices_gpn = int(os.environ.get('SLURM_GPUS_PER_NODE', 0))
            if n_devices_tpn > 0:
                n_devices = n_devices_tpn
            if n_devices_gpn > 0:
                n_devices = n_devices_gpn
            if n_devices_tpn > 0 and n_devices_gpn > 0:
                assert n_devices_tpn == n_devices_gpn
                n_devices = n_devices_tpn
            _logger.info(
                f'Fabric num_nodes={n_nodes}, num_devices={n_devices}.')
        if n_devices == 0:
            # Running CPU only
            n_devices = 'auto'
        self.fabric = Fabric(
            num_nodes=n_nodes,
            devices=n_devices,
            precision=precision,
        )
        _logger.info(
            f'Using precision {precision} with float32_matmul_precision='
            f'{float32_matmul_precision}'
        )

        supported_strategies = (SingleDeviceStrategy, DDPStrategy)
        strategy = self.fabric.strategy
        if not isinstance(strategy, supported_strategies):
            raise NotImplementedError(strategy)
        if isinstance(strategy, DeepSpeedStrategy):
            if is_stage3 := strategy.zero_stage_3:
                raise NotImplementedError(
                    f"{strategy} strategy.zero_stage_3={is_stage3}.")
        _logger.info(f'Using strategy {strategy}.')

    def launch(self) -> None:
        self.fabric.launch()
        _logger.info('Running fabric.')
        self.global_rank = self.fabric.global_rank
        self.local_rank = self.fabric.local_rank
        self.world_size = self.fabric.world_size
        _logger.info(
            f'World:\n'
            f'global_rank {self.global_rank}\n'
            f'local_rank {self.local_rank}\n'
            f'world_size {self.world_size}'
        )

    def to_device(
            self,
            *x: Union[
                torch.Tensor,
                Union[TypeModule],
            ]
    ) -> Optional[Union[
        Union[torch.Tensor, TypeModule],
        Tuple[Union[torch.Tensor, TypeModule]], ...]
    ]:
        if len(x) == 0:
            return None
        if len(x) == 1:
            return self.fabric.to_device(x[0])
        return self.fabric.to_device(x)

    @property
    def device(self) -> torch.device:
        return self.fabric.device

    def backward(
            self,
            loss: torch.Tensor,
            model: Optional[torch.nn.Module] = None,
            **kwargs) -> None:
        self.fabric.backward(loss, model=model, **kwargs)

    def no_sync(
            self,
            *model: TypeModule,
            enabled=True
    ) -> ContextManager:
        if not enabled:
            return nullcontext()
        if len(model) == 0:
            return nullcontext()
        if len(model) == 1:
            return self.fabric.no_backward_sync(model[0], enabled=enabled)
        contexts = (
            self.fabric.no_backward_sync(m, enabled=True)
            for m in model
        )
        return _multi_context(*contexts)

    def barrier(self) -> None:
        self.fabric.barrier()

    def all_reduce(
            self, x: torch.Tensor, reduce_op='sum') -> torch.Tensor:
        return self.fabric.all_reduce(x, reduce_op=reduce_op)


    def all_gather(self, x: torch.Tensor) -> torch.Tensor:
        if self.world_size == 1:
            return x.unsqueeze(0)  # (1,)
        return self.fabric.all_gather(x)  # (ws, ...) or (...)

    @override
    def seed_everything(self, seed: int) -> None:
        super().seed_everything(seed)
        self.fabric.seed_everything(seed)

    def get_dataloader_worker_init_fn(self) -> Callable[[int, ], None]:
        init_fn = functools.partial(
            pl_worker_init_function, rank=self.global_rank)
        return init_fn

    def _backend_unwrap_model(self, model: Union[torch.nn.Module, torch.optim.Optimizer]) -> Union[torch.nn.Module, torch.optim.Optimizer]:
        return _fabric_unwrap_objects(model)

    def is_main_process(self) -> bool:
        return self.fabric.is_global_zero

    def init_model(self) -> ContextManager:
        return self.fabric.init_module()

    def setup_models(
            self,
            models: Union[
                TypeModule,
                Union[List[TypeModule], Tuple[TypeModule, ...]],
            ],
            optimizers: Union[
                Optimizer,
                Union[List[Optimizer], Tuple[Optimizer, ...]],
            ],
    ) -> Tuple[
        Union[TypeModule, List[TypeModule]],
        Union[Optimizer, List[Optimizer]],
    ]:
        if not isinstance(models, (List, Tuple)):
            models = [models]
        if not isinstance(optimizers, (List, Tuple)):
            optimizers = [optimizers]

        if (n_models := len(models)) != (n_optimizers := len(optimizers)):
            raise RuntimeError(
                f'Number of models {n_models} dosen\'t match '
                f'the number of optimizers {n_optimizers}'
            )
        res_models = []
        res_optimizers = []
        for model, optimizer in zip(models, optimizers):
            model, optimizer = self.fabric.setup(model, optimizer)
            res_models.append(model)
            res_optimizers.append(optimizer)

        if n_models == 1:
            res_models = res_models[0]
            res_optimizers = res_optimizers[0]
        return res_models, res_optimizers


class XLocalFileOpener(LocalFileOpener):

    def commit(self):
        # Replace copy2 with copy to work on our system
        if self.autocommit:
            raise RuntimeError("Can only commit if not already set to autocommit")
        shutil.move(self.temp, self.path, copy_function=shutil.copyfile)


class XLocalFileSystem(LocalFileSystem):

    def _open(self, path, mode="rb", block_size=None, **kwargs):
        path = self._strip_protocol(path)
        if self.auto_mkdir and "w" in mode:
            self.makedirs(self._parent(path), exist_ok=True)
        return XLocalFileOpener(path, mode, fs=self, **kwargs)


@contextmanager
def _multi_context(*cms):
    with ExitStack() as stack:
        yield [stack.enter_context(cls) for cls in cms]


def _fabric_unwrap_objects(model: TypeModule) -> torch.nn.Module:
    unwrapped = _unwrap_objects(model)
    if isinstance(unwrapped, OptimizedModule):
        unwrapped = _unwrap_compiled(unwrapped)[0]
    return unwrapped
