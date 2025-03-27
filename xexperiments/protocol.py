#  Copyright (c) 2024.
#  by Yi GU <yi.gu@sinicx.com>,
#  OMRON SINIC X.
#  All rights reserved.
#  This file can not be copied and/or distributed
#  without the express permission of Yi GU.


from typing import Protocol, runtime_checkable
from abc import abstractmethod
from xmodules.environment import Environment


@runtime_checkable
class ExperimentProtocol(Protocol):
    _xenv: Environment

    @abstractmethod
    def run(self) -> None:
        raise NotImplementedError