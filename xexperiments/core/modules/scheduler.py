#  Copyright (c) 2024.
#  by Yi GU <yi.gu@sinicx.com>,
#  OMRON SINIC X.
#  All rights reserved.
#  This file can not be copied and/or distributed
#  without the express permission of Yi GU.

from typing import Iterable

from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from torch.optim.lr_scheduler import LRScheduler, _warn_get_lr_called_within_step
from torch.optim import Optimizer
from typing import Optional, Union
from xmodules.utils.typing import TypeConfig


def get_lr_scheduler(
        optimizer: Optimizer,
        scheduler_config: TypeConfig,
        n_epochs: int,
) -> LRScheduler:

    def _check_allow_keys(
            config: TypeConfig, allow_keys: Iterable) -> None:
        for key in config:
            if key not in allow_keys:
                raise ValueError(f"Invalid key: {key}")

    policy = scheduler_config['policy']
    if policy == 'constant':
        _check_allow_keys(scheduler_config, ['policy'])
        return ConstantLRScheduler(optimizer)
    if policy == 'constant_linear_restart':
        _check_allow_keys(
            scheduler_config,
            [
                'policy',
                'T_0',
                'T_mult',
                'eta_min',
                'constant_ratio'
            ]
        )
        t_0 = scheduler_config['T_0']
        t_mult = scheduler_config.get('T_mult', 1)
        eta_min = scheduler_config.get('eta_min', 0)
        constant_ratio = scheduler_config.get('constant_ratio', 0.5)
        return ConstantLinearAnnealingWarmRestarts(
            optimizer, T_0=t_0, T_mult=t_mult, eta_min=eta_min,
            constant_ratio=constant_ratio,
        )
    if policy == 'cosine_restart':
        _check_allow_keys(
            scheduler_config,
            [
                'policy',
                'T_0',
                'T_mult',
                'eta_min',
            ]
        )
        t_0 = scheduler_config['T_0']
        t_mult = scheduler_config.get('T_mult', 1)
        eta_min = scheduler_config.get('eta_min', 0)
        return CosineAnnealingWarmRestarts(
            optimizer, T_0=t_0, T_mult=t_mult, eta_min=eta_min,
        )
    raise NotImplementedError(policy)


class ConstantLRScheduler(LRScheduler):

    def get_last_lr(self):
        return self.base_lrs

    def get_lr(self):
        return self.base_lrs

    def step(self, epoch: Optional[Union[int, float]] = None):
        pass


class ConstantLinearAnnealingWarmRestarts(CosineAnnealingWarmRestarts):
    def __init__(
            self,
            optimizer: Optimizer,
            T_0: int,
            T_mult=1,
            eta_min=0,
            constant_ratio=0.5,
            last_epoch=-1,
            verbose="deprecated",
    ):
        self.alpha = constant_ratio
        super().__init__(
            optimizer=optimizer,
            T_0=T_0, T_mult=T_mult, eta_min=eta_min,
            last_epoch=last_epoch,
            verbose=verbose
        )

    def get_lr(self):
        _warn_get_lr_called_within_step(self)

        ratio = self.T_cur / self.T_i
        if ratio <= self.alpha:
            return [base_lr for base_lr in self.base_lrs]

        return [
            self.eta_min
            + (base_lr - self.eta_min) * (1 - self.T_cur / self.T_i)
            / (1 - self.alpha)
            for base_lr in self.base_lrs
        ]


class LRWarmupper:
    def __init__(self, scheduler: LRScheduler, n_warmup_steps=None):
        valid_schedulers = (
            ConstantLRScheduler,
            CosineAnnealingWarmRestarts,
            ConstantLinearAnnealingWarmRestarts,
        )
        if not isinstance(scheduler, valid_schedulers):
            raise NotImplementedError(scheduler)
        self.scheduler = scheduler
        if n_warmup_steps is None:
            beta2 = self.scheduler.optimizer.param_groups[0]["betas"][1]
            n_warmup_steps = 2 / (1 - beta2)
        self.n_warmup_steps = n_warmup_steps
        if self.n_warmup_steps < 1:
            self.enabled = False
        else:
            self.enabled = True
        self.tau = 0
        self.base_weight = 1

        self.step()

    def step(self, steps=1):
        self.tau += steps
        if not self.enabled:
            return

        weight = min(self.base_weight, self.tau / self.n_warmup_steps)
        self._last_lr = []
        for scheduler_last_lr, param_group in zip(
                self.scheduler.get_last_lr(),
                self.scheduler.optimizer.param_groups):
            param_group["lr"] = scheduler_last_lr * weight
            self._last_lr.append(param_group["lr"])

    def state_dict(self):
        """Returns the state of the scheduler as a :class:`dict`.

        It contains an entry for every variable in self.__dict__ which
        is not the optimizer.
        """
        return {
            key: value for key, value in self.__dict__.items() if key != "scheduler"
        }

    def load_state_dict(self, state_dict):
        """Loads the schedulers state.

        Args:
            state_dict (dict): scheduler state. Should be an object returned
                from a call to :meth:`state_dict`.
        """
        self.__dict__.update(state_dict)