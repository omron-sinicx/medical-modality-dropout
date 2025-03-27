#  Copyright (c) 2024.
#  by Yi GU <yi.gu@sinicx.com>,
#  OMRON SINIC X.
#  All rights reserved.
#  This file can not be copied and/or distributed
#  without the express permission of Yi GU.

from typing import Optional, Tuple, Union, Literal
import torch
from torch import Tensor
from ..functional.image.psnr import peak_signal_noise_ratio


class PeakSignalNoiseRatio(torch.nn.Module):

    def __init__(
            self,
            data_range: Optional[Union[float, Tuple[float, float]]] = None,
            base: float = 10.0,
            reduction: Literal["elementwise_mean", "sum", "none", None] = "elementwise_mean",
            dim: Optional[Union[int, Tuple[int, ...]]] = None,
    ):
        super().__init__()
        self.data_range = data_range
        self.base = base
        self.reduction = reduction
        self.dim = dim

    def forward(
            self,
            preds: Tensor,
            target: Tensor,
            masks: Optional[Tensor] = None,):
        return peak_signal_noise_ratio(
            preds=preds, target=target, masks=masks, data_range=self.data_range, base=self.base,
            reduction=self.reduction, dim=self.dim)