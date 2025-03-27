#  Copyright (c) 2024.
#  by Yi GU <yi.gu@sinicx.com>,
#  OMRON SINIC X.
#  All rights reserved.
#  This file can not be copied and/or distributed
#  without the express permission of Yi GU.

import torch
from typing import Union, Dict, Type
import torchvision.transforms.v2 as v2
from torchvision.transforms.v2._auto_augment import _FillType


class TrivialAugmentWideCTChunk(v2.TrivialAugmentWide):
    def __init__(
            self,
            num_magnitude_bins: int = 31,
            interpolation: Union[
                v2.InterpolationMode, int] = v2.InterpolationMode.BILINEAR,
            fill: Union[_FillType, Dict[Union[Type, str], _FillType]] = -1024,
    ):
        super().__init__(
            num_magnitude_bins=num_magnitude_bins,
            interpolation=interpolation,
            fill=fill
        )

        self._AUGMENTATION_SPACE = {
            "Identity": (lambda num_bins, height, width: None, False),
            "ShearX": (lambda num_bins, height, width: torch.linspace(0.0, 0.99, num_bins), True),
            "ShearY": (lambda num_bins, height, width: torch.linspace(0.0, 0.99, num_bins), True),
            "TranslateX": (lambda num_bins, height, width: torch.linspace(0.0, 32.0, num_bins), True),
            "TranslateY": (lambda num_bins, height, width: torch.linspace(0.0, 32.0, num_bins), True),
            "Rotate": (lambda num_bins, height, width: torch.linspace(0.0, 135.0, num_bins), True),
            # "Brightness": (lambda num_bins, height, width: torch.linspace(0.0, 0.99, num_bins), True),
            # "Color": (lambda num_bins, height, width: torch.linspace(0.0, 0.99, num_bins), True),
            # "Contrast": (lambda num_bins, height, width: torch.linspace(0.0, 0.99, num_bins), True),
            # "Sharpness": (lambda num_bins, height, width: torch.linspace(0.0, 0.99, num_bins), True),
            # "Posterize": (
            #     lambda num_bins, height, width: (8 - (torch.arange(num_bins) / ((num_bins - 1) / 6))).round().int(),
            #     False,
            # ),
            # "Solarize": (lambda num_bins, height, width: torch.linspace(1.0, 0.0, num_bins), False),
            # "AutoContrast": (lambda num_bins, height, width: None, False),
            # "Equalize": (lambda num_bins, height, width: None, False),
        }