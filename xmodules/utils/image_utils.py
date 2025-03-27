#  Copyright (c) 2024.
#  by Yi GU <yi.gu@sinicx.com>,
#  OMRON SINIC X.
#  All rights reserved.
#  This file can not be copied and/or distributed
#  without the express permission of Yi GU.


import io
import cv2
import matplotlib.pyplot as plt
import numpy as np
from typing import Sequence, Union, List, Optional, Tuple, TypeVar
from .typing import TypeNPDTypeUnsigned, TypeNPDInt
import numpy.typing as npt
import skimage.transform as skt

T = TypeVar('T')


def resize(
        image: npt.NDArray[T],
        output_shape: Tuple[int, int],
        order: int,
        mode='reflect',
        cval=0,
        clip=True,
        preserve_range=True,
        anti_aliasing=True,
        anti_aliasing_sigma: Optional[
            Union[float, Tuple[float, float]]
        ] = None
) -> npt.NDArray[T]:
    if order == 0:
        anti_aliasing = False
    return skt.resize(
        image,
        output_shape=output_shape,
        order=order,
        mode=mode,
        cval=cval,
        clip=clip,
        preserve_range=preserve_range,
        anti_aliasing=anti_aliasing,
        anti_aliasing_sigma=anti_aliasing_sigma,
    )


def batch_resize(
        batch_image: npt.NDArray[T],
        output_shape: Tuple[int, int],
        order: int,
        mode='reflect',
        cval=0,
        clip=True,
        preserve_range=True,
        anti_aliasing=True,
        anti_aliasing_sigma: Optional[
            Union[float, Tuple[float, float]]
        ] = None
) -> npt.NDArray[T]:
    #  (B, H, W) or (B, H, W, 3)
    if batch_image.ndim == 3:
        B, H, W = batch_image.shape
        batch_resized_image = np.empty(
            (B, *output_shape), dtype=batch_image.dtype)
    elif batch_image.ndim == 4:
        B, H, W, C = batch_image.shape
        batch_resized_image = np.empty(
            (B, *output_shape, C), dtype=batch_image.dtype)
    else:
        raise RuntimeError(batch_image.shape)
    for i in range(B):
        image = batch_image[i]
        batch_resized_image[i] = resize(
            image,
            output_shape=output_shape,
            order=order,
            mode=mode,
            cval=cval,
            clip=clip,
            preserve_range=preserve_range,
            anti_aliasing=anti_aliasing,
            anti_aliasing_sigma=anti_aliasing_sigma,
        )
    return batch_resized_image


def calc_center_cropping(
        image_size: Tuple[int, int], w_to_h_ratio: float
) -> Tuple[int, int, int, int]:
    H, W = image_size
    image_size_ratio = W / H
    cx, cy, cw, ch = 0, 0, W, H
    if image_size_ratio < w_to_h_ratio:
        new_H = W / w_to_h_ratio
        y = round((H - new_H) / 2)
        cy, ch = y, y + round(new_H)
    elif image_size_ratio > w_to_h_ratio:
        new_W = H * w_to_h_ratio
        x = round((W - new_W) / 2)
        cx, cw = x, x + round(new_W)
    return cx, cy, cw, ch


def cropping(
        image: npt.NDArray[T], cropping_box: Tuple[int, int, int, int]
) -> npt.NDArray[T]:
    cx, cy, cw, ch = cropping_box
    return image[cy: cy + ch, cx: cx + cw]


def center_cropping(
        image: npt.NDArray[T], w_to_h_ratio: float) -> npt.NDArray[T]:
    H, W = image.shape[:2]
    box = calc_center_cropping(
        image_size=(H, W), w_to_h_ratio=w_to_h_ratio)
    return cropping(image=image, cropping_box=box)


def calc_center_padding(
        image_size: Tuple[int, int], w_to_h_ratio: float
) -> npt.NDArray[TypeNPDTypeUnsigned]:
    H, W = image_size
    image_size_ratio = W / H
    pads = [(0, 0), (0, 0)]
    if image_size_ratio < w_to_h_ratio:
        new_W = H * w_to_h_ratio
        pad_length = new_W - W
        pad_left = round(pad_length / 2)
        pad_right = round(pad_length - pad_left)
        pads[1] = (pad_left, pad_right)
    elif image_size_ratio > w_to_h_ratio:
        new_H = W / w_to_h_ratio
        pad_length = new_H - H
        pad_left = round(pad_length / 2)
        pad_right = round(pad_length - pad_left)
        pads[0] = (pad_left, pad_right)
    return np.asarray(pads)


def padding(
        image: npt.NDArray[T],
        pad_width: Union[int, npt.NDArray[TypeNPDInt]],
        mode='constant',
        constant_values: Union[float, Sequence[float]] = 0.
) -> npt.NDArray[T]:
    pad_width = formate_pad_width(
        pad_width=pad_width, image_ndim=image.ndim)
    return np.pad(image, pad_width, mode, constant_values=constant_values)


def center_padding(
        image: npt.NDArray[T],
        w_to_h_ratio: float,
        mode='constant',
        constant_values: Union[float, Sequence[float]] = 0.,
) -> npt.NDArray[T]:
    H, W = image.shape[: 2]
    pad_width = calc_center_padding(
        (H, W), w_to_h_ratio=w_to_h_ratio)
    return padding(
        image=image,
        pad_width=pad_width,
        mode=mode,
        constant_values=constant_values,
    )


def batch_center_padding(
        batch_image: npt.NDArray[T],
        w_to_h_ratio: float,
        mode='constant',
        constant_values: Union[float, Sequence[float]] = 0.,
) -> npt.NDArray[T]:
    #  (B, H, W) or (B, H, W, 3)
    if batch_image.ndim == 3:
        B, H, W = batch_image.shape
    elif batch_image.ndim == 4:
        B, H, W, C = batch_image.shape
    else:
        raise RuntimeError(batch_image.shape)

    # Slow solution using stack
    batch_padded_image = []
    for i in range(B):
        image = batch_image[i]
        padded_image = center_padding(
            image=image,
            w_to_h_ratio=w_to_h_ratio,
            mode=mode,
            constant_values=constant_values,
        )
        batch_padded_image.append(padded_image)
    batch_padded_image = np.stack(batch_padded_image)
    return batch_padded_image


def unpadding(
        image: npt.NDArray[T],
        pad_width: Union[int, npt.NDArray[TypeNPDTypeUnsigned]],
) -> npt.NDArray[T]:
    pad_width = formate_pad_width(
        pad_width=pad_width, image_ndim=image.ndim)
    slices: List[slice] = []
    for c in pad_width.tolist():
        e = None if c[1] == 0 else -c[1]
        slices.append(slice(c[0], e))
    return image[tuple(slices)]


def formate_pad_width(
        pad_width: Union[int, npt.NDArray[TypeNPDTypeUnsigned]],
        image_ndim: int,
) -> npt.NDArray[TypeNPDTypeUnsigned]:
    if not isinstance(pad_width, np.ndarray):
        assert isinstance(pad_width, int)
        pad_width = np.zeros((2, 2), dtype=int) + pad_width
    else:
        assert pad_width.shape == (2, 2)

    len_pad_width = len(pad_width)
    dim_diff = len_pad_width - image_ndim
    if dim_diff < 0:
        pad_width_add = np.zeros(
            (-dim_diff, 2), dtype=pad_width.dtype)
        pad_width = np.concatenate([pad_width, pad_width_add])
    else:
        assert dim_diff == 0, f'{len_pad_width} {image_ndim}'
    return pad_width


def convert_pltfig_to_np(
        fig: plt.Figure, **kwargs) -> npt.NDArray[np.ushort]:
    io_buf = io.BytesIO()
    fig.savefig(io_buf, format="png", **kwargs)
    io_buf.seek(0)
    img_arr = np.frombuffer(io_buf.getvalue(), dtype=np.uint8)
    io_buf.close()
    img = cv2.imdecode(img_arr, 1)
    return img