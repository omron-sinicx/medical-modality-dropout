#  Copyright (c) 2024.
#  by Yi GU <yi.gu@sinicx.com>,
#  OMRON SINIC X.
#  All rights reserved.
#  This file can not be copied and/or distributed
#  without the express permission of Yi GU.


from ..typing import TypeNPDTypeFloat
from typing import Union, Optional, Tuple, Sequence
import numpy as np
import numpy.typing as npt


def pearson_correlation(
        x: npt.NDArray[TypeNPDTypeFloat],
        y: npt.NDArray[TypeNPDTypeFloat],
        axis: Optional[Union[int, Tuple[int, ...]]] = None,
        keepdims=False,
        eps=1e-8,
) -> Union[float, npt.NDArray[TypeNPDTypeFloat]]:
    if x.shape != y.shape:
        raise RuntimeError(
            f'{x.shape} and {y.shape} do not have the same size.')
    x_mean = np.mean(x, axis=axis, keepdims=keepdims)
    y_mean = np.mean(y, axis=axis, keepdims=keepdims)
    x_z_mean = x - x_mean
    y_z_mean = y - y_mean
    x_z_mean_norm = np.linalg.norm(
        x_z_mean, axis=axis, keepdims=keepdims)
    y_z_mean_norm = np.linalg.norm(
        y_z_mean, axis=axis, keepdims=keepdims)
    denominator = np.multiply(x_z_mean_norm, y_z_mean_norm)
    corr = np.sum(
        np.divide(np.multiply(x_z_mean, y_z_mean), denominator + eps),
        axis=axis, keepdims=keepdims,
    )
    return corr


def intra_class_correlation(
        x: npt.NDArray[TypeNPDTypeFloat],
        y: npt.NDArray[TypeNPDTypeFloat],
        axis: Optional[Union[int, Tuple[int, ...]]] = None,
        keepdims=False,
        eps=1e-8,
) -> Union[float, npt.NDArray[TypeNPDTypeFloat]]:
    if x.shape != y.shape:
        raise RuntimeError(
            f'{x.shape} and {y.shape} do not have the same size')
    x_mean = np.mean(x, axis=axis, keepdims=keepdims)
    y_mean = np.mean(y, axis=axis, keepdims=keepdims)
    global_mean = (x_mean + y_mean) / 2.
    x_zero_mean = x - global_mean
    y_zero_mean = y - global_mean

    denom_t1 = np.sum(np.square(x_zero_mean), axis=axis, keepdims=keepdims)
    denom_t2 = np.sum(np.square(y_zero_mean), axis=axis, keepdims=keepdims)
    denorm = denom_t1 + denom_t2
    corr = np.sum(
        np.divide(np.multiply(x_zero_mean, y_zero_mean), denorm + eps),
        axis=axis, keepdims=keepdims
    ) * 2.
    return corr

def get_intersection_and_sum(
        x: npt.NDArray[TypeNPDTypeFloat],
        y: npt.NDArray[TypeNPDTypeFloat],
        axis: Optional[Union[int, Tuple[int, ...]]] = None,
        keepdims=False,
) -> Tuple[
    npt.NDArray[TypeNPDTypeFloat],
    npt.NDArray[TypeNPDTypeFloat],
    npt.NDArray[TypeNPDTypeFloat],
]:
    if x.shape != y.shape:
        raise RuntimeError(
            f'{x.shape} and {y.shape} do not have the same size.')
    if np.min(x) < 0 or np.max(x) > 1:
        raise RuntimeError(
            f'Only support binary values but got {np.min(x)} {np.max(x)}.')
    if np.min(y) < 0 or np.max(y) > 1:
        raise RuntimeError(
            f'Only support binary values but got {np.min(y)} {np.max(y)}.')

    intersection = np.sum(np.multiply(x, y), axis=axis, keepdims=keepdims)
    sum_ = (
            np.sum(x, axis=axis, keepdims=keepdims)
            + np.sum(y, axis=axis, keepdims=keepdims)
    )
    mask = (sum_ > 0.)
    return intersection, sum_, mask


def dice_score(
        x: npt.NDArray[TypeNPDTypeFloat],
        y: npt.NDArray[TypeNPDTypeFloat],
        axis: Optional[Union[int, Tuple[int, ...]]] = None,
        keepdims=False,
) -> Union[float, npt.NDArray[TypeNPDTypeFloat]]:
    intersection, sum_, mask = get_intersection_and_sum(
        x=x, y=y, axis=axis, keepdims=keepdims)
    dice = np.ones_like(intersection)
    dice[mask] = np.divide(intersection[mask] * 2., sum_[mask])
    return dice


def jaccard_index(
        x: npt.NDArray[TypeNPDTypeFloat],
        y: npt.NDArray[TypeNPDTypeFloat],
        axis: Optional[Union[int, Tuple[int, ...]]] = None,
        keepdims=False,
) -> Union[float, npt.NDArray[TypeNPDTypeFloat]]:
    # x: (B, C, H*W)
    # Jaccard = (|X & Y|)/ (|X|+ |Y| - |X & Y|)
    intersection, sum_, mask = get_intersection_and_sum(
        x=x, y=y, axis=axis, keepdims=keepdims)
    jac = np.ones_like(intersection)
    valid_intersection = intersection[mask]
    jac[mask] = np.divide(
        valid_intersection, sum_[mask] - valid_intersection)
    return jac


def signal_to_noise_ratio(
        x: npt.NDArray[TypeNPDTypeFloat],
        y: npt.NDArray[TypeNPDTypeFloat],
        r=255.,
        axis: Optional[Union[int, Tuple[int, ...]]] = None,
        keepdims=False,
        eps=1e-8,
) -> Union[float, npt.NDArray[TypeNPDTypeFloat]]:
    mse = np.mean(np.square(x / r - y / r), axis=axis, keepdims=keepdims)
    return 10 * np.log10(1. / (mse + eps))