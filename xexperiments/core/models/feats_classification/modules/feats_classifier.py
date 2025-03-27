#  Copyright (c) 2025.
#  by Yi GU <yi.gu@sinicx.com>,
#  OMRON SINIC X.
#  All rights reserved.
#  This file can not be copied and/or distributed
#  without the express permission of Yi GU.

from typing import Dict, Optional, Literal
import torch
import torch.nn as nn
from torch import Tensor

from xmodules.utils.typing import TypeConfig

from ...ct_tabular_classification.modules.tnf_transformer import (
    MLP,
    LinearClassifier,
)


class FeatsClassifier(nn.Module):

    def __init__(
            self,
            in_channels: int,
            out_channels: int,
            backbone_config: Optional[TypeConfig] = None,
            classifier_dropout=0.1,
    ):
        super().__init__()
        backbone_name = backbone_config.pop('name')
        if backbone_name == 'none':
            # Linear classifier
            backbone = nn.Identity()
            classifier = LinearClassifier(
                in_channels, out_channels,
                dropout=classifier_dropout,
            )
        elif backbone_name == 'mlp':
            backbone = MLP(
                in_channels=in_channels,
                **backbone_config,
            )
            backbone_out_channels = backbone_config['out_channels']
            classifier = LinearClassifier(
                backbone_out_channels, out_channels,
                dropout=classifier_dropout,
            )
        else:
            raise NotImplementedError(backbone_name)
        backbone_config['name'] = backbone_name

        self.backbone = backbone
        self.classifier = classifier

    def forward(self, x: Tensor) -> Tensor:
        x = self.backbone(x)
        x = self.classifier(x)
        return x
