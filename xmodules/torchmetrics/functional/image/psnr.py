#  Copyright (c) 2024.
#  by Yi GU <yi.gu@sinicx.com>,
#  OMRON SINIC X.
#  All rights reserved.
#  This file can not be copied and/or distributed
#  without the express permission of Yi GU.

from torchmetrics.utilities import rank_zero_warn, reduce
from typing import Optional, Tuple, Union, Literal
import torch
from torch import Tensor, tensor
from .mse import _compute_mse



def peak_signal_noise_ratio(
        preds: Tensor,
        target: Tensor,
        masks: Optional[Tensor] = None,
        data_range: Optional[Union[float, Tuple[float, float]]] = None,
        base: float = 10.0,
        reduction: Literal["elementwise_mean", "sum", "none", None] = "elementwise_mean",
        dim: Optional[Union[int, Tuple[int, ...]]] = None,
) -> Tensor:

    if dim is None and reduction != "elementwise_mean":
        rank_zero_warn(f"The `reduction={reduction}` will not have any effect when `dim` is None.")

    if data_range is None:
        if dim is not None:
            # Maybe we could use `torch.amax(target, dim=dim) - torch.amin(target, dim=dim)` in PyTorch 1.7 to calculate
            # `data_range` in the future.
            raise ValueError("The `data_range` must be given when `dim` is not None.")

        data_range = target.max() - target.min()  # type: ignore[assignment]
    elif isinstance(data_range, tuple):
        preds = torch.clamp(preds, min=data_range[0], max=data_range[1])
        target = torch.clamp(target, min=data_range[0], max=data_range[1])
        data_range = tensor(data_range[1] - data_range[0])  # type: ignore[assignment]
    else:
        data_range = tensor(float(data_range))  # type: ignore[assignment]

    mse = _compute_mse(preds, target, masks, dim=dim)

    psnr_base_e = 2 * torch.log(data_range) - torch.log(mse)
    psnr_vals = psnr_base_e * (10 / torch.log(tensor(base)))
    return reduce(psnr_vals, reduction=reduction)
