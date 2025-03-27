#  Copyright (c) 2024.
#  by Yi GU <yi.gu@sinicx.com>,
#  OMRON SINIC X.
#  All rights reserved.
#  This file can not be copied and/or distributed
#  without the express permission of Yi GU.
from collections import defaultdict
from itertools import repeat
from typing import (
    Any, Callable, Iterable, Tuple, Sequence, TypeVar, Union, List, Dict
)
import numpy.typing as npt
import numpy as np
from operator import itemgetter
import random

from .typing import TypeNPDTypeUnsigned
import logging

_logger = logging.getLogger(__name__)


# T = TypeVar("T")
# TD = TypeVar("TD")


def _ntuple(n) -> Callable[[int], Tuple[Any, ...]]:
    def parse(x) -> Tuple[Any, ...]:
        if isinstance(x, Iterable):
            return tuple(x)
        return tuple(repeat(x, n))

    return parse


to_1tuple = _ntuple(1)
to_2tuple = _ntuple(2)
to_3tuple = _ntuple(3)
to_4tuple = _ntuple(4)
to_ntuple = _ntuple

# def _check_ntuple(n) -> Callable[[]]


def item_to_index[T,](items: T, container: Sequence[T]) -> List[int]:
    assert isinstance(container, Sequence), f"{type(container)}"
    if not isinstance(items, Sequence):
        items = [items]
    return [container.index(item) for item in items]


def select_item_by_indexes[T, TD](
        container: Union[npt.NDArray[TD], Sequence[T]],
        indexes: Union[npt.NDArray[TypeNPDTypeUnsigned], Sequence[int]]
) -> list[T] | npt.NDArray[TD]:
    if isinstance(container, np.ndarray) and isinstance(indexes, np.ndarray):
        assert container.ndim == 1 and indexes.ndim == 1, \
            f"{container.ndim}, {indexes.ndim}"
        return container[indexes]

    assert isinstance(container, Sequence) and isinstance(indexes, Sequence), \
        f"{type(container)}, {type(indexes)}"
    if len(indexes) == 0:
        return []
    if len(indexes) == 1:
        return [container[indexes[0]]]
    return list(itemgetter(*indexes)(container))


def sample_n_items[T, TD](
        container: Union[npt.NDArray[TD], Sequence[T]],
        n_samples: Union[int, Sequence[int]]
) -> tuple[Union[List[T], npt.NDArray[TD]], List[int]]:
    if isinstance(container, np.ndarray):
        assert container.ndim == 1, f"{container.ndim}"
    else:
        assert isinstance(container, Sequence), f"{type(container)}"
    sample_indexes = n_samples

    if not isinstance(n_samples, Sequence):
        if n_samples == 0:
            return [], []
        assert 0 < n_samples <= len(container), \
            f"{n_samples}, {len(container)}"

        # New
        indexes = list(range(len(container)))
        random.shuffle(indexes)
        sample_indexes = indexes[: n_samples]

        # Old
        # sample_indexes = random.sample(
        # [i for i in range(len(container))], n_samples)

    return (
        select_item_by_indexes(container, sample_indexes), sample_indexes)


def update_dict_(base_dict: Dict, updating_dict: Dict) -> Dict:
    for k, v in updating_dict.items():
        if k in base_dict:
            _logger.info(
                f'Overriding key {k} value from {base_dict[k]} to {v}.')
        base_dict[k] = v
    return base_dict


def calc_sampling_weights(
        labels: Sequence[int], balanced: bool
) -> npt.NDArray[np.float64]:
    n_samples = len(labels)
    sample_weights = np.zeros(len(labels), dtype=np.float64)
    sample_weights += 1. / n_samples
    if not balanced:
        return sample_weights

    label_count_dict = defaultdict(lambda: 0)
    unique_labels = set()
    for label in labels:
        label_count_dict[label] += 1
        if label not in unique_labels:
            unique_labels.add(label)
    labels = np.asarray(labels)
    n_class = len(unique_labels)
    for label in unique_labels:
        class_count = label_count_dict[label]
        balanced_class_weight = 1. / n_class
        balanced_sample_weight = balanced_class_weight / class_count
        condit = labels == label
        sample_weights[condit] = balanced_sample_weight
        _logger.info(
            f'Class {label} weight '
            f'with {class_count} samples '
            f'balanced to {balanced_class_weight} '
            f'from {class_count / n_samples}.')
        _logger.info(
            f'Class {label} sample weight '
            f'with {class_count} samples '
            f'balanced to {balanced_sample_weight} '
            f'from {1. / n_samples}.'
        )
    return sample_weights