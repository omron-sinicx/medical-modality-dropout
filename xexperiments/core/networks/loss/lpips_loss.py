#  Copyright (c) 2024.
#  by Yi GU <yi.gu@sinicx.com>,
#  OMRON SINIC X.
#  All rights reserved.
#  This file can not be copied and/or distributed
#  without the express permission of Yi GU.

import torch
import torch.nn as nn
import torch.nn.functional as F
from lpips import LPIPS
from typing import Iterator, Optional, override
from torch.nn import Parameter
from einops import rearrange

_BLOCKING_DEVICES = ('cpu', 'mps')


class LPIPSLoss(nn.Module):
    @override
    def __init__(self, channel_wise: bool) -> None:
        super().__init__()
        self.channel_wise = channel_wise
        backbone = LPIPS(net='vgg')
        backbone.eval()
        backbone.requires_grad_(False)
        self.backbone = backbone
        self.image_size = (224, 224)

        self.eval()
        self.requires_grad_(False)

    def train(self, mode=True):
        return super().train(False)

    def requires_grad_(self, requires_grad: bool = True):
        return super().requires_grad_(False)

    def parameters(self, recurse: bool = True) -> Iterator[Parameter]:
        yield from ()

    def forward(
            self,
            image_a: torch.Tensor,
            image_b: torch.Tensor,
            normalize: bool = True,
    ) -> torch.Tensor:
        # turn on normalize if input is [0,1] so it can be adjusted to [-1, +1]
        # Assuming images are in [0, 1] value range
        shape_a, shape_b = image_a.shape, image_b.shape
        if shape_a != shape_b:
            raise RuntimeError(
                f'shape mismatch: {shape_a} != {shape_b}.')
        n_batches, n_channels, _, _ = shape_a
        if self.channel_wise:
            image_a = rearrange(
                image_a, 'b c h w -> (b c) 1 h w')
            image_b = rearrange(
                image_b, 'b c h w -> (b c) 1 h w')
        else:
            n_channels = 1

        _B, _C, _, _ = image_a.shape
        if _C == 1:
            image_a = torch.tile(image_a, (1, 3, 1, 1))
            image_b = torch.tile(image_b, (1, 3, 1, 1))
        elif _C == 3:
            pass
        else:
            RuntimeError(
                f'Unsupported number of channels: {_C}.')
        image_a = F.interpolate(
            image_a, self.image_size,
            mode='bilinear', align_corners=True, antialias=True,
        )
        image_b = F.interpolate(
            image_b, self.image_size,
            mode='bilinear', align_corners=True, antialias=True,
        )

        image_a, image_b = (
            (image - 0.5) / 0.5 for image in (image_a, image_b))

        loss = torch.empty((n_batches, n_channels), device=image_a.device)
        for i in range(n_channels):
            loss[:, i] = torch.squeeze(self.backbone(
                image_a[i * n_batches: (i + 1) * n_batches],
                image_b[i * n_batches: (i + 1) * n_batches],
                normalize=normalize
            ))  #
        # loss (B, C)
        if self.channel_wise:
            loss = torch.squeeze(loss, dim=1)
        return loss.mean()
