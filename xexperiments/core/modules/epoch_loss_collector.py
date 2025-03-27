#  Copyright (c) 2024.
#  by Yi GU <yi.gu@sinicx.com>,
#  OMRON SINIC X.
#  All rights reserved.
#  This file can not be copied and/or distributed
#  without the express permission of Yi GU.


from collections import defaultdict
import torch
from typing import Dict, Union
from xmodules.environment import Environment


class EpochLossCollector:
    def __init__(self, xenv: Environment):
        self._xenv = xenv
        creator = lambda: (
            self._xenv.distributor.to_device(torch.tensor([0.])))

        self._mean_losses: dict[str, torch.Tensor] = defaultdict(creator)
        self._iter_counts = defaultdict(creator)

    def clear(self):
        self._mean_losses.clear()
        self._iter_counts.clear()

    @torch.no_grad()
    def log(self, tag: str, value: Union[torch.Tensor, float, int]):
        if isinstance(value, torch.Tensor):
            value = value.detach()
        else:
            value = self._xenv.distributor.to_device(
                torch.tensor(value))
        if value.ndim == 0:
            n = 1
        elif value.ndim == 1:
            n = len(value)
        else:
            raise RuntimeError(value.shape)
        mena_loss = self._mean_losses[tag]
        count = self._iter_counts[tag]

        new_count = count + n
        weight_a = count / new_count
        weight_b = n / new_count
        mean_loss = weight_a * mena_loss + weight_b * value.mean()

        self._mean_losses[tag] = mean_loss
        self._iter_counts[tag] = new_count

    @torch.no_grad()
    def summary(self) -> Dict[str, float]:
        distributor = self._xenv.distributor
        distributor.barrier()
        ret = {}
        for tag in self._mean_losses:

            mean_loss = self._mean_losses[tag]  # (1,

            mean_loss = distributor.all_reduce(
                mean_loss, 'mean')

            ret[tag] = mean_loss.cpu().item()

        return ret