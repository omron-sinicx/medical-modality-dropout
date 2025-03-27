#  Copyright (c) 2023-2024.
#  by Yi GU <yi.gu@sinicx.com>,
#  OMRON SINIC X.
#  All rights reserved.
#  This file can not be copied and/or distributed
#  without the express permission of Yi GU.


import numpy as np
from third_party import metaimageio
from typing import Any, TypeVar, Tuple, Dict, Optional
import numpy.typing as npt
from .typing import TypeNPDTypeFloat, TypePathLike

T = TypeVar('T')



def read(
        path: TypePathLike
) -> Tuple[npt.NDArray, npt.NDArray[TypeNPDTypeFloat]]:
    image, spacing, meta = read_return_head(path)
    return image, spacing


def read_return_head(
        path: TypePathLike
) -> Tuple[npt.NDArray, npt.NDArray[TypeNPDTypeFloat], Dict[str, Any]]:
    image, meta = metaimageio.read(path)
    spacing = meta['ElementSpacing']

    # Check dim consistency
    if image.ndim < spacing.shape[0]:
        # Trim spacing
        spacing = spacing[:image.ndim]
    elif image.ndim > spacing.shape[0]:
        # Pad spacing
        spacing = np.concatenate(
            [spacing, np.ones((1,), dtype=spacing.dtype)])

    # reverse spacing order
    spacing = spacing[::-1]
    return image, spacing, meta


def read_head(path: TypePathLike) -> Dict[str, Any]:
    meta, _, _, _ = metaimageio.read_meta(path)
    return meta


def write(
        path: TypePathLike,
        array: npt.NDArray,
        spacing: Optional[npt.NDArray[TypeNPDTypeFloat]] = None,
        compress=True,
        **kwargs
) -> None:
    if spacing is not None:
        element_spacing = np.array(spacing[::-1])
        if element_spacing.ndim > 1:
            raise RuntimeError(element_spacing.ndim)

        # Check dim consistency
        if array.ndim < element_spacing.shape[0]:
            element_spacing = element_spacing[:array.ndim]
        elif array.ndim > element_spacing.shape[0]:
            element_spacing = np.pad(
                element_spacing,
                (0, array.ndim - element_spacing.shape[0]),
                mode="constant",
                constant_values=1.
            )
    else:
        element_spacing = np.ones(array.ndim, dtype=np.float64)
    metaimageio.write(
        path, array,
        ElementSpacing=element_spacing,
        CompressedData=compress,
        **kwargs
    )