#  Copyright (c) 2024.
#  by Yi GU <yi.gu@sinicx.com>,
#  OMRON SINIC X.
#  All rights reserved.
#  This file can not be copied and/or distributed
#  without the express permission of Yi GU.

from typing import Union, Optional, Tuple, Sequence, Literal
import torch
import torch.nn.functional as F


def pearson_correlation(
        x: torch.Tensor,
        y: torch.Tensor,
        dim: Optional[Union[int, Tuple[int, ...]]] = None,
        keepdim: bool = False,
        eps=1e-8,
) -> torch.Tensor:
    if x.shape != y.shape:
        raise RuntimeError(
            f'{x.shape} and {y.shape} do not have the same size.')
    x_mean = torch.mean(x, dim=dim, keepdim=True)
    y_mean = torch.mean(y, dim=dim, keepdim=True)
    x_z_mean = x - x_mean
    y_z_mean = y - y_mean
    x_z_norm = torch.linalg.norm(
        x_z_mean, dim=dim, keepdims=True)
    y_z_norm = torch.linalg.norm(
        y_z_mean, dim=dim, keepdims=True)
    denominator = torch.mul(x_z_norm, y_z_norm)
    corr = torch.sum(
        torch.div(torch.mul(x_z_mean, y_z_mean), denominator + eps),
        dim=dim, keepdim=keepdim,
    )
    return corr


def intra_class_correlation(
        x: torch.Tensor,
        y: torch.Tensor,
        dim: Optional[Union[int, Tuple[int, ...]]] = None,
        keepdim: bool = False,
        eps=1e-8,
) -> torch.Tensor:
    if x.shape != y.shape:
        raise RuntimeError(
            f'{x.shape} and {y.shape} do not have the same size.')
    x_mean = torch.mean(x, dim=dim, keepdim=True)
    y_mean = torch.mean(y, dim=dim, keepdim=True)
    global_mean = (x_mean + y_mean) / 2
    x_z_mean = x - global_mean
    y_z_mean = y - global_mean
    denom_t1 = torch.sum(
        torch.square(x_z_mean), dim=dim, keepdim=True)
    denom_t2 = torch.sum(
        torch.square(y_z_mean), dim=dim, keepdim=True)
    denorm = denom_t1 + denom_t2
    coor = torch.sum(
        torch.div(torch.mul(x_z_mean, y_z_mean), denorm + eps),
        dim=dim, keepdim=keepdim
    ) * 2.
    return coor


def get_intersection_and_sum(
        x: torch.Tensor,
        y: torch.Tensor,
        dim: Optional[Union[int, Tuple[int, ...]]] = None,
        keepdim: bool = False,
)-> Tuple[
    torch.Tensor, torch.Tensor, torch.Tensor]:
    if x.shape != y.shape:
        raise RuntimeError(
            f'{x.shape} and {y.shape} do not have the same size.')
    if torch.min(x) < 0 or torch.max(x) > 1:
        raise RuntimeError(
            f'Only support binary values '
            f'but got {torch.min(x)} {torch.max(x)}.')
    if torch.min(y) < 0 or torch.max(y) > 1:
        raise RuntimeError(
            f'Only support binary values '
            f'but got {torch.min(y)} {torch.max(y)}.')

    intersection = torch.sum(torch.mul(x, y), dim=dim, keepdim=keepdim)
    sum_ = (
            torch.sum(x, dim=dim, keepdim=keepdim)
            + torch.sum(y, dim=dim, keepdim=keepdim)
    )
    mask = (sum_ > 0.)
    return intersection, sum_, mask


def dice_score(
        x: torch.Tensor,
        y: torch.Tensor,
        dim: Optional[Union[int, Tuple[int, ...]]] = None,
        keepdim: bool = False,
) -> torch.Tensor:
    intersection, sum_, mask = get_intersection_and_sum(
        x=x, y=y, dim=dim, keepdim=keepdim)
    dice = torch.ones_like(intersection)
    dice[mask] = torch.div(intersection[mask] * 2., sum_[mask])
    return dice


def jaccard_index(
        x: torch.Tensor,
        y: torch.Tensor,
        dim: Optional[Union[int, Tuple[int, ...]]] = None,
        keepdim: bool = False,
) -> torch.Tensor:
    intersection, sum_, mask = get_intersection_and_sum(
        x=x, y=y, dim=dim, keepdim=keepdim)
    jac = torch.ones_like(intersection)
    valid_intersection = intersection[mask]
    jac[mask] = torch.div(
        valid_intersection, sum_[mask] - valid_intersection)
    return jac


def signal_to_noise_ratio(
        x: torch.Tensor,
        y: torch.Tensor,
        r=255.,
        dim: Optional[Union[int, Tuple[int, ...]]] = None,
        keepdim: bool = False,
        eps=1e-8
) -> torch.Tensor:
    mse = torch.mean(torch.square(x / r - y / r), dim=dim, keepdim=keepdim)
    return 10 * torch.log10(mse + eps)


def entropy_with_logits(
        logits: torch.Tensor,
        probs: Optional[torch.Tensor] = None,
        dim: Optional[int] = None,
        keepdim: bool = False,
):
    if dim is not None:
        assert isinstance(dim, int)
        max_logits = torch.max(logits, dim=dim, keepdim=True).values
    else:
        max_logits = torch.max(logits)
    if probs is None:
        probs = torch.softmax(logits, dim=dim)
    else:
        assert probs.shape == logits.shape, \
            f'{probs.shape} and {logits.shape} do not have the same size.'
    shifted = logits - max_logits
    log_softmax = shifted - torch.logsumexp(
        shifted, dim=dim, keepdim=True)
    return torch.sum(
        -torch.mul(probs, log_softmax), dim=dim, keepdim=keepdim)


def binary_entropy_with_logits(
        logits: torch.Tensor,
        probs: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if probs is None:
        probs = torch.sigmoid(logits)
    else:
        assert probs.shape == logits.shape, \
            f'{probs.shape} and {logits.shape} do not have the same size.'
    h = F.binary_cross_entropy_with_logits(
        logits, probs, reduction='none')
    return h


def entropy(
        probs: torch.Tensor,
        dim: Optional[Union[int, Tuple[int, ...]]] = None,
        keepdim: bool = False,
) -> torch.Tensor:
    valid = (probs > 0)
    h = torch.zeros_like(probs)
    valid_probs = probs[valid]
    h[valid] = -torch.mul(valid_probs, torch.log(valid_probs))
    h = torch.sum(h, dim=dim, keepdim=keepdim)
    return h

def binary_entropy(probs: torch.Tensor) -> torch.Tensor:
    valid = torch.logical_and(probs > 0., probs < 1.)
    valid_probs = probs[valid]
    h = torch.zeros_like(probs)
    h[valid] = (
        -valid_probs * torch.log(valid_probs)
        - (1 - valid_probs) * torch.log(1 - valid_probs)
    )
    return h

def unit_test_entropy():
    logit = torch.randn(2, 5)
    prob = torch.nn.functional.softmax(logit, dim=1)

    h = entropy_with_logits(logit, dim=1)
    print(h)
    h = entropy_with_logits(logit, prob, dim=1)
    print(h)
    h = entropy(prob, dim=1)
    print(h)

    logit = torch.randn(5, 1)
    prob = torch.nn.functional.sigmoid(logit)
    h = binary_entropy_with_logits(logit).squeeze(1)
    print(h)
    h = binary_entropy_with_logits(logit, prob).squeeze(1)
    print(h)
    h = binary_entropy(prob).squeeze(1)
    print(h)
