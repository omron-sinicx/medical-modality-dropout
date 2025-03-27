#  Copyright (c) 2024.
#  by Yi GU <yi.gu@sinicx.com>,
#  OMRON SINIC X.
#  All rights reserved.
#  This file can not be copied and/or distributed
#  without the express permission of Yi GU.
from torch.optim import Optimizer

from .base_distributor import BaseDistributor
import torch
from torch._dynamo import OptimizedModule
from typing import Union, Any, Optional, Dict, Tuple, Callable, ContextManager, List
from contextlib import nullcontext
from .utils import pl_worker_init_function
import functools
from typing import override, Literal, TypeAlias

TypeModule: TypeAlias = Union[
    Optimizer,
    Union[torch.nn.Module, OptimizedModule]
]

_BLOCKING_DEVICE_TYPES = ("cpu", "mps")


class DummyDistributor(BaseDistributor):

    def setup_models(self, models: Union[
        TypeModule,
        Union[List[TypeModule], Tuple[TypeModule, ...]],
    ], optimizers: Union[
        Optimizer,
        Union[List[Optimizer], Tuple[Optimizer, ...]],
    ]) -> Tuple[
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
            # Do nothing
            res_models.append(model)
            res_optimizers.append(optimizer)

        if n_models == 1:
            res_models = res_models[0]
            res_optimizers = res_optimizers[0]
        return res_models, res_optimizers

    def init_model(self) -> ContextManager:
        return nullcontext()

    def is_main_process(self) -> bool:
        return True

    @override
    def __init__(
            self,
            seed=831,
            tracker='tb',
            float32_matmul_precision: Literal[
                'highest', 'high', 'medium'] = 'highest'
    ):
        super().__init__(
            backend='none',
            seed=seed,
            tracker=tracker,
            float32_matmul_precision=float32_matmul_precision,
        )
        self._device = (
            torch.device('cuda')
            if torch.cuda.is_available()
            else torch.device('cpu')
        )

    def launch(self) -> None:
        return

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
            return self._to_device(x[0])
        return tuple(self._to_device(x_) for x_ in x)

    def _to_device(
            self,
            x: Union[
                torch.Tensor,
                Union[TypeModule],
            ]
    ) -> Union[
        torch.Tensor,
        Union[TypeModule],
    ]:
        device = self._device
        if isinstance(x, torch.Tensor) and device.type not in _BLOCKING_DEVICE_TYPES:
            return x.to(device, non_blocking=True)
        return x.to(device)

    @property
    def device(self) -> torch.device:
        return self._device

    def backward(self, loss: torch.Tensor, **kwargs) -> None:
        if 'model' in kwargs:
            kwargs.pop('model')  # for Fabric
        loss.backward(**kwargs)

    def no_sync(
            self,
            *model: TypeModule,
            enabled=True
    ) -> ContextManager:
        return nullcontext()

    def barrier(self) -> None:
        return

    def all_reduce(
            self, x: torch.Tensor, reduce_op='sum') -> torch.Tensor:
        if reduce_op == 'sum':
            return x.sum()
        if reduce_op == 'mean':
            return x.mean()
        raise RuntimeError(f'Unknown reduce_op: {reduce_op}')

    def all_gather(self, x: torch.Tensor) -> torch.Tensor:
        return x.unsqueeze(0)

    def _backend_unwrap_model(self, model: torch.nn.Module) -> torch.nn.Module:
        return self._unwrap_compiled(model)[0]

    @staticmethod
    def _unwrap_compiled(
            obj: Union[Any, OptimizedModule]
    ) -> Tuple[Union[Any, torch.nn.Module], Optional[Dict[str, Any]]]:
        """Removes the :class:`torch._dynamo.OptimizedModule` around the object if it is wrapped.

        Use this function before instance checks against e.g. :class:`_FabricModule`.

        """
        if isinstance(obj, OptimizedModule):
            if (compile_kwargs := getattr(obj, "_compile_kwargs", None)) is None:
                raise RuntimeError(
                    "Failed to determine the arguments that were used to compile the module. Make sure to import"
                    " lightning before `torch.compile` is used."
                )
            return obj._orig_mod, compile_kwargs
        return obj, None

    def get_dataloader_worker_init_fn(self) -> Callable[[int, ], None]:
        init_fn = functools.partial(
            pl_worker_init_function, rank=self.global_rank)
        return init_fn
