#  Copyright (c) 2024.
#  by Yi GU <yi.gu@sinicx.com>,
#  OMRON SINIC X.
#  All rights reserved.
#  This file can not be copied and/or distributed
#  without the express permission of Yi GU.


from abc import ABC, abstractmethod
from typing import override, Optional
from torch.utils.data import DataLoader
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
import torch
import logging
from pathlib import Path
from typing import Tuple, Dict, Any, List, Sequence, Callable, Type

from xmodules.tqdm import tqdm
from xmodules.environment import Environment
from xmodules.utils import import_utils, torch_utils

from ..modules.epoch_loss_collector import EpochLossCollector
from ..modules.scheduler import LRWarmupper, get_lr_scheduler
from .protocol import ModelProtocol, TrainingModelProtocol, TestModelProtocol

_logger = logging.getLogger(__name__)


class BaseModel(ABC, ModelProtocol):
    def __init__(self, xenv: Environment, temp_dir: Path):
        self._xenv = xenv
        self._temp_dir = temp_dir
        self._products = {}

    def train_mode(self) -> None:
        self.switch_mode(train=True)

    def eval_mode(self) -> None:
        self.switch_mode(train=False)

    def _register_product(
            self, name: str, model: torch.nn.Module) -> None:
        # distributor = self._env_config.distributor
        if name in self._products:
            raise ValueError(f'Net {name} already registered.')
        self._products[name] = model

    def _unregister_product(self, name: str):
        if name not in self._products:
            raise ValueError(f'Net {name} not registered.')
        del self._products[name]

    def load_product(
            self, load_dir: Path, prefix='latest', strict=True) -> None:

        distributor = self._xenv.distributor
        for name, net in self._products.items():
            load_path = load_dir / f'{prefix}_{name}.pt'
            distributor.load_raw(
                model=net, load_path=load_path, strict=strict)
            _logger.info(
                f'Model {name} weights loaded from {load_path}.')


class BaseTrainingModel(BaseModel, ABC, TrainingModelProtocol):

    @override
    def __init__(
            self,
            xenv: Environment,
            temp_dir: Path,
            n_epochs: int,
            tqdm_train_mininterval=300,
            accumulate_grad_steps=1,
    ):
        super().__init__(xenv, temp_dir=temp_dir)
        self._tqdm_train_mininterval = tqdm_train_mininterval
        self._accumulate_grad_steps = accumulate_grad_steps

        # They must have the same length
        self._models: List[torch.nn.Module] = []
        self._optimizers: List[Optimizer] = []
        self._schedulers: List[LRScheduler] = []
        self._warmuppers: List[LRWarmupper] = []

        self._elc = EpochLossCollector(self._xenv)

        self._n_epochs = int(n_epochs)
        self._current_epoch = 1

    def validate_init(self) -> None:
        pack = (
            self._models,
            self._optimizers,
            self._schedulers,
            self._warmuppers,
        )
        pack_n = tuple(len(obj) for obj in pack)
        for n in pack_n:
            if n != pack_n[0]:
                raise RuntimeError(
                    f'Number of models does not match {pack_n}.')

    def switch_mode(self, train=True) -> None:
        for model in self._models:
            model.train() if train else model.eval()

    def save_checkpoint(self, save_dir: Path, prefix='latest') -> None:
        distributor = self._xenv.distributor
        state = self._build_checkpoint_state()
        save_path = save_dir / f'{prefix}_model.ckpt'
        distributor.save_checkpoint(save_path, state)

    def load_checkpoint(self, load_dir: Path, prefix='latest') -> None:
        distributor = self._xenv.distributor
        load_path = load_dir / f'{prefix}_model.ckpt'
        reminder = distributor.load_checkpoint(load_path)
        reminder = self._load_weights(reminder)

        if len(reminder) > 0:
            raise RuntimeError(
                f'Unexpected checkpoint loaded '
                f'with unknown keys {reminder.keys()}.'
            )


    def _load_weights(self, reminder: Dict) -> Dict:
        distributor = self._xenv.distributor
        self._current_epoch = reminder.pop('current_epoch')
        distributor.set_rng_states(reminder.pop('rng_state'))
        for i in range(len(self._models)):
            self._models[i].load_state_dict(
                reminder.pop(f'model{i}'))
            self._optimizers[i].load_state_dict(
                reminder.pop(f'optimizer{i}'))
            self._schedulers[i].load_state_dict(
                reminder.pop(f'scheduler{i}'))
            self._warmuppers[i].load_state_dict(
                reminder.pop(f'warmuper{i}'))
        return reminder


    def _build_checkpoint_state(self) -> Dict[str, Any]:
        distributor = self._xenv.distributor
        state = {
            'current_epoch': self._current_epoch,
            'rng_state': distributor.collect_rng_states()
        }
        pack = (
            self._models,
            self._optimizers,
            self._schedulers,
            self._warmuppers,
        )

        iterator = enumerate(zip(*pack))
        for i, (model, optimizer, scheduler, warmuper) in iterator:
            model = distributor.unwrap_model(model)
            optimizer = distributor.unwrap_model(optimizer)
            state[f'model{i}'] = model.state_dict()
            state[f'optimizer{i}'] = optimizer.state_dict()
            state[f'scheduler{i}'] = scheduler.state_dict()
            state[f'warmuper{i}'] = warmuper.state_dict()
        return state

    def save_product(self, save_dir: Path, prefix='latest') -> None:
        distributor = self._xenv.distributor
        for name, net in self._products.items():
            save_path = save_dir / f'{prefix}_{name}.pt'
            distributor.save_raw(net, save_path=save_path)
            _logger.info(
                f'Model {name} weights saved to {save_path}.')

    @abstractmethod
    def _compute_loss(
            self,
            data: Dict,
            batch_id: int,
            batch_size: int,
            elc: EpochLossCollector,
    ) -> Tuple[int, Sequence[torch.Tensor]]:
        raise NotImplementedError

    def train_epoch(
            self, dataloader: DataLoader) -> Dict[str, float]:
        distributor = self._xenv.distributor
        n_iter = len(dataloader)
        if distributor.is_main_process():
            iterator = tqdm(
                dataloader,
                desc='Training',
                mininterval=self._tqdm_train_mininterval,
                total=n_iter,
            )
        else:
            iterator = dataloader
        batch_size = dataloader.batch_size
        self._elc.clear()
        for batch_id, data in enumerate(iterator):
            data: Dict[str, Any]
            is_accumulating = (batch_id + 1) % self._accumulate_grad_steps != 0
            if batch_id + 1 == n_iter:
                is_accumulating = False

            with distributor.no_sync(*self._models):
                n_samples, losses = self._compute_loss(
                    data=data,
                    batch_id=batch_id,
                    batch_size=batch_size,
                    elc=self._elc)
                re_weight = n_samples / batch_size / self._accumulate_grad_steps
                for loss, model in zip(losses, self._models):
                    distributor.backward(loss * re_weight, model=model)

            if not is_accumulating:
                for optimizer, scheduler, warmuper in zip(
                    self._optimizers, self._schedulers, self._warmuppers
                ):
                    optimizer: Optimizer
                    warmuper: LRWarmupper
                    optimizer.step()
                    scheduler.step(
                        self._current_epoch - 1 + (batch_id + 1) / n_iter)
                    warmuper.step(
                        steps=self._accumulate_grad_steps)
                    optimizer.zero_grad()
                self._optimization_step(elc=self._elc)
        return self._elc.summary()

    def get_current_learning_rates(self) -> List[float]:
        return [
            optimizer.param_groups[0]['lr']
            for optimizer in self._optimizers
        ]

    @property
    def current_epoch(self) -> int:
        return self._current_epoch

    @property
    def n_epochs(self) -> int:
        return self._n_epochs

    def epoch_step(self) -> None:
        self._current_epoch = self._current_epoch + 1

    @abstractmethod
    def _optimization_step(self, elc: EpochLossCollector) -> None:
        raise NotImplementedError

    def _get_optimization_components(
            self,
            model: torch.nn.Module,
            optimizer_config,
            lr_scheduler_config,
            use_compiling: bool,
            n_warmup_steps: Optional[int] = None,
            use_param_zd_groups: bool = False,
            param_groups_func: Optional[
                Callable[
                    [
                        torch.nn.Module,
                        Optional[List[Type[torch.nn.Module]]]
                    ],
                    List[Dict[str, Any]],
                ]
            ] = None,
            param_groups_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Tuple[
        torch.nn.Module,
        Optimizer,
        LRScheduler,
        LRWarmupper,
    ]:
        distributor = self._xenv.distributor
        if param_groups_kwargs is None:
            param_groups_kwargs = {}

        if use_param_zd_groups:
            _logger.info('Using zero-decay parameter groups.')
            if param_groups_func is None:
                params = self._make_param_groups(model, **param_groups_kwargs)
            else:
                params = param_groups_func(model, **param_groups_kwargs)
        else:
            params = model.parameters()

        optimizer = import_utils.get_object_from_config(
            optimizer_config,
            params=params,
        )
        _logger.info(f'Optimizer param 0: {len(optimizer.param_groups[0]["params"])}.')
        _logger.info(f'Optimizer param 1: {len(optimizer.param_groups[1]["params"])}.')
        scheduler = get_lr_scheduler(
            optimizer,
            scheduler_config=lr_scheduler_config,
            n_epochs=self._n_epochs,
        )
        warmupper = LRWarmupper(scheduler, n_warmup_steps)
        model = distributor.compile(
            model,
            enabled=use_compiling)
        model, optimizer = distributor.setup_models(
            model, optimizer)
        return model, optimizer, scheduler, warmupper

    @staticmethod
    def _make_param_groups(
            model: torch.nn.Module,
            zero_decay_layer_types: Optional[
                List[Type[torch.nn.Module]]] = None
    ) -> List[Dict[str, Any]]:
        if zero_decay_layer_types is None:
            zero_decay_layer_types = [torch.nn.LayerNorm]

        for zd_type in zero_decay_layer_types:
            if isinstance(model, zd_type):
                return [{
                    "params": [
                        p for n, p in model.named_parameters()],
                    "weight_decay": 0.0,
                }]

        decay_parameters = torch_utils.get_parameter_names(
            model, zero_decay_layer_types)
        decay_parameters = [
            name for name in decay_parameters
            if not name.endswith(".bias")
        ]
        optimizer_grouped_parameters = [
            {
                "params": [
                    p for n, p in model.named_parameters()
                    if n in decay_parameters],
            },
            {
                "params": [
                    p for n, p in model.named_parameters()
                    if n not in decay_parameters],
                "weight_decay": 0.0,
            },
        ]
        _logger.info(f'Zero-decay parameters: {len(optimizer_grouped_parameters[1]["params"])}.')
        _logger.info(f'Other parameters: {len(optimizer_grouped_parameters[0]["params"])}.')
        return optimizer_grouped_parameters


class BaseTestModel(BaseModel, ABC, TestModelProtocol):
    pass