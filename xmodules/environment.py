#  Copyright (c) 2024.
#  by Yi GU <yi.gu@sinicx.com>,
#  OMRON SINIC X.
#  All rights reserved.
#  This file can not be copied and/or distributed
#  without the express permission of Yi GU.

from typing import Optional
from pathlib import Path
from dataclasses import dataclass
from xmodules.utils.os_utils import get_max_n_worker
from .distributor import DistributorProtocol

@dataclass
class BasicEnvironment:
    output_dir: Path
    n_workers: int = get_max_n_worker()
    split_fold: int | str = 0


@dataclass
class Environment(BasicEnvironment):
    distributor: Optional[DistributorProtocol] = None

    def to_basic(self) -> BasicEnvironment:
        return BasicEnvironment(
            output_dir=self.output_dir,
            n_workers=self.n_workers,
            split_fold=self.split_fold
        )
