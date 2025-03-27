#  Copyright (c) 2024.
#  by Yi GU <yi.gu@sinicx.com>,
#  OMRON SINIC X.
#  All rights reserved.
#  This file can not be copied and/or distributed
#  without the express permission of Yi GU.

import torch
from torch import Tensor, tensor
from typing import Optional, Union, Tuple, Literal
from torchmetrics.utilities import rank_zero_warn, reduce

def _compute_mse(
        preds: Tensor,
        target: Tensor,
        masks: Optional[Tensor] = None,
        dim: Optional[Union[int, Tuple[int, ...]]] = None,
) -> torch.Tensor:
    se = torch.square(preds - target)

    if masks is not None:
        se = torch.mul(masks, se)
        weights = torch.sum(masks, dim=dim, keepdim=True)
        mse = torch.sum(torch.div(se, weights), dim=dim)
        return mse

    if dim is None:
        return torch.mean(se)

    dim_list = [dim] if isinstance(dim, int) else list(dim)
    weights = torch.prod(
        tensor(target.shape, device=target.device)[dim_list])
    weights = weights.expand_as(se)
    mse = torch.sum(torch.div(se, weights), dim=dim)
    return mse

def mean_squared_error(
        preds: Tensor,
        target: Tensor,
        masks: Optional[Tensor] = None,
        dim: Optional[Union[int, Tuple[int, ...]]] = None,
        reduction: Literal["elementwise_mean", "sum", "none", None] = "elementwise_mean",
) -> torch.Tensor:
    if dim is None and reduction != "elementwise_mean":
        rank_zero_warn(
            f"The `reduction={reduction}` will not have any effect when `dim` is None.")

    mse = _compute_mse(preds, target, masks, dim)
    return reduce(mse, reduction=reduction)