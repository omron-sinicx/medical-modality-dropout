#  Copyright (c) 2024.
#  by Yi GU <yi.gu@sinicx.com>,
#  OMRON SINIC X.
#  All rights reserved.
#  This file can not be copied and/or distributed
#  without the express permission of Yi GU.

import torch
from typing import Sequence, Optional, Literal
from torch import Tensor
from ..functional.image.uqi import universal_image_quality_index


class UniversalImageQualityIndex(torch.nn.Module):

    def __init__(
            self,
            kernel_size: Sequence[int] = (11, 11),
            sigma: Sequence[float] = (1.5, 1.5),
            reduction: Optional[Literal["elementwise_mean", "sum", "none"]] = "elementwise_mean",
    ) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.sigma = sigma
        self.reduction = reduction

    def forward(
            self,
            preds: Tensor,
            target: Tensor,
            masks: Optional[Tensor] = None,
    ) -> Tensor:
        return universal_image_quality_index(
            preds=preds,
            target=target,
            masks=masks,
            kernel_size=self.kernel_size,
            sigma=self.sigma,
            reduction=self.reduction
        )