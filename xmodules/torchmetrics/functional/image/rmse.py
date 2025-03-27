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
from .mse import _compute_mse


def root_mean_squared_error(
        preds: Tensor,
        target: Tensor,
        masks: Optional[Tensor] = None,
        dim: Optional[Union[int, Tuple[int, ...]]] = None,
        reduction: Literal["elementwise_mean", "sum", "none", None] = "elementwise_mean",
):
    if dim is None and reduction != "elementwise_mean":
        rank_zero_warn(
            f"The `reduction={reduction}` will not have any effect when `dim` is None.")

    mse = _compute_mse(preds=preds, target=target, masks=masks, dim=dim)
    rmse = torch.sqrt(mse)
    return reduce(rmse, reduction=reduction)