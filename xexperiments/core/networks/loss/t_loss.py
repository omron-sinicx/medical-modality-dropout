#  Copyright (c) 2024.
#  by Yi GU <yi.gu@sinicx.com>,
#  OMRON SINIC X.
#  All rights reserved.
#  This file can not be copied and/or distributed
#  without the express permission of Yi GU.

import numpy as np
import torch
import torch.nn as nn


class TLoss(nn.Module):
    def __init__(
            self,
            D: int,
            dim: int,
            nu: float = 1.0,
            epsilon: float = 1e-8,
            reduction: str = "mean",
    ):
        super(TLoss, self).__init__()
        self.dim = dim

        D = torch.tensor([D])
        self.register_buffer('D', D)  # (1,)

        lambdas = torch.ones((D.item(),))
        self.register_buffer('lambdas', lambdas)  # (D,)

        nu = torch.tensor([nu] * dim)  # (dim,)
        self.nu = nn.Parameter(nu)

        epsilon = torch.tensor(epsilon)  # (0,)
        self.register_buffer('epsilon', epsilon)
        self.reduction = reduction

        self.register_buffer('pi', torch.tensor([np.pi]))

    def forward(self, pred: torch.Tensor, target: torch.Tensor):
        #  (B, C, ...) (B, C, ...)

        if pred.shape != target.shape:
            raise RuntimeError(f'{pred.shape} != {target.shape}')

        if pred.ndim == 2:
            pred = pred[..., None]  # (B, C, 1)
            target = target[..., None]
        elif pred.ndim > 2:
            pred = torch.flatten(pred, start_dim=2)  # (B, C, D)
            target = torch.flatten(target, start_dim=2)
        else:
            raise NotImplementedError(f'{pred.shape}')

        delta_i = pred - target
        sum_nu_epsilon = torch.exp(self.nu) + self.epsilon  # (C,)
        first_term = -torch.lgamma((sum_nu_epsilon + self.D) / 2)  # (C,)
        second_term = torch.lgamma(sum_nu_epsilon / 2)  # (C,)
        third_term = -0.5 * torch.sum(
            self.lambdas + self.epsilon, dim=0, keepdim=True)  # (1,)
        fourth_term = (self.D / 2) * torch.log(self.pi)  # (1,)
        fifth_term = (self.D / 2) * (self.nu + self.epsilon)  # (C,)

        delta_squared = torch.pow(delta_i, 2)  # (B, C, D)
        lambdas_exp = torch.exp(self.lambdas + self.epsilon)  # (D,)
        numerator = torch.mul(delta_squared, lambdas_exp[None, None, ...]) # (B, C, D))
        numerator = torch.sum(numerator, dim=-1)  # (B, C)
        fraction = torch.div(numerator, sum_nu_epsilon[None, ...])  # (B, C)
        sixth_term = torch.mul(
            ((sum_nu_epsilon + self.D) / 2)[None, ...],
            torch.log(1 + fraction),
        )

        total_losses = (
                first_term[None, ...]  # (1, C)
                + second_term[None, ...]  # (1, C)
                + third_term[None, ...]  # (1, 1)
                + fourth_term[None, ...]  # (1, 1)
                + fifth_term[None, ...]  # (1, C)
                + sixth_term  # (B, C)
        )

        if self.reduction == "mean":
            return total_losses.mean()
        elif self.reduction == "sum":
            return total_losses.sum()
        elif self.reduction == "none":
            return total_losses
        else:
            raise ValueError(
                f"The reduction method '{self.reduction}' is not implemented."
            )