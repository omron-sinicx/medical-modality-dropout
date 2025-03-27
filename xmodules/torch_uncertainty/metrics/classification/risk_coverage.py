#  Copyright (c) 2024.
#  by Yi GU <yi.gu@sinicx.com>,
#  OMRON SINIC X.
#  All rights reserved.
#  This file can not be copied and/or distributed
#  without the express permission of Yi GU.

import torch
from torch import Tensor
from torchmetrics.utilities.compute import _auc_compute



def _aurc_rejection_rate_compute(
    scores: Tensor,
    errors: Tensor,
) -> Tensor:
    """Compute the cumulative error rates for a given set of scores and errors.

    Args:
        scores (Tensor): confidence scores of shape :math:`(B,)`
        errors (Tensor): binary errors of shape :math:`(B,)`
    """
    errors = errors[scores.argsort(descending=True)]
    return errors.cumsum(dim=-1) / torch.arange(
        1, scores.size(0) + 1, dtype=scores.dtype, device=scores.device
    )

def area_under_risk_coverage_curve(scores: Tensor, errors: Tensor, generalized: bool) -> Tensor:
    assert scores.shape == errors.shape, \
        f'{scores.shape} and {errors.shape} do not have the same size.'
    assert scores.ndim == 1, \
        f'{scores.ndim} is not equal to 1.'
    error_rates = _aurc_rejection_rate_compute(scores, errors)
    num_samples = len(error_rates)
    if num_samples < 2:
        return torch.tensor([float("nan")], device=scores.device)
    cov = torch.arange(
        1, num_samples + 1, device=scores.device) / num_samples
    if generalized:
        return _auc_compute(
            cov, error_rates * cov) / (1 - 1 / num_samples)
    return _auc_compute(
        cov, error_rates) / (1 - 1 / num_samples)