#  Copyright (c) 2024.
#  by Yi GU <yi.gu@sinicx.com>,
#  OMRON SINIC X.
#  All rights reserved.
#  This file can not be copied and/or distributed
#  without the express permission of Yi GU.

import torch
from typing import Union, Sequence, Literal, Optional, Tuple, override
from torch import Tensor
from ..functional.image.ssim import structural_similarity_index_measure
from ..functional.image.ssim import multiscale_structural_similarity_index_measure


class BaseStructuralSimilarityIndexMeasure(torch.nn.Module):

    @override
    def __init__(
            self,
            gaussian_kernel: bool = True,
            sigma: Union[float, Sequence[float]] = 1.5,
            kernel_size: Union[int, Sequence[int]] = 11,
            reduction: Literal["elementwise_mean", "sum", "none", None] = "elementwise_mean",
            data_range: Optional[Union[float, Tuple[float, float]]] = None,
            k1: float = 0.01,
            k2: float = 0.03,
            return_full_image: bool = False,
            return_contrast_sensitivity: bool = False,
    ):
        super().__init__()
        self.gaussian_kernel = gaussian_kernel
        self.sigma = sigma
        self.kernel_size = kernel_size
        self.reduction = reduction
        self.data_range = data_range
        self.k1 = k1
        self.k2 = k2
        self.return_full_image = return_full_image
        self.return_contrast_sensitivity = return_contrast_sensitivity


class StructuralSimilarityIndexMeasure(
    BaseStructuralSimilarityIndexMeasure
):

    def forward(
            self,
            preds: Tensor,
            target: Tensor,
            masks: Optional[Tensor] = None,
    ):
        return structural_similarity_index_measure(
            preds=preds,
            target=target,
            masks=masks,
            gaussian_kernel=self.gaussian_kernel,
            sigma=self.sigma,
            kernel_size=self.kernel_size,
            reduction=self.reduction,
            data_range=self.data_range,
            k1=self.k1,
            k2=self.k2,
            return_full_image=self.return_full_image,
            return_contrast_sensitivity=self.return_contrast_sensitivity,
        )


class MultiScaleStructuralSimilarityIndexMeasure(
    BaseStructuralSimilarityIndexMeasure
):
    @override
    def __init__(
            self,
            gaussian_kernel: bool = True,
            sigma: Union[float, Sequence[float]] = 1.5,
            kernel_size: Union[int, Sequence[int]] = 11,
            reduction: Literal["elementwise_mean", "sum", "none", None] = "elementwise_mean",
            data_range: Optional[Union[float, Tuple[float, float]]] = None,
            k1: float = 0.01,
            k2: float = 0.03,
    ):
        super().__init__(
            gaussian_kernel=gaussian_kernel,
            sigma=sigma,
            kernel_size=kernel_size,
            reduction=reduction,
            data_range=data_range,
            k1=k1,
            k2=k2
        )

    def forward(
            self,
            preds: Tensor,
            target: Tensor,
            masks: Optional[Tensor] = None,
    ):
        return multiscale_structural_similarity_index_measure(
            preds=preds,
            target=target,
            masks=masks,
            gaussian_kernel=self.gaussian_kernel,
            sigma=self.sigma,
            kernel_size=self.kernel_size,
            reduction=self.reduction,
            data_range=self.data_range,
            k1=self.k1,
            k2=self.k2,
        )
