#  Copyright (c) 2024.
#  by Yi GU <yi.gu@sinicx.com>,
#  OMRON SINIC X.
#  All rights reserved.
#  This file can not be copied and/or distributed
#  without the express permission of Yi GU.


from abc import ABC
from .protocol import ExperimentProtocol
from xmodules.environment import Environment
import logging
from pathlib import Path
_logger = logging.getLogger(__name__)


class BaseExperiment(ABC, ExperimentProtocol):

    def __init__(self, xenv: Environment, temp_dir: Path):
        self._xenv = xenv
        if self._xenv.distributor.is_main_process():
            output_dir = self._xenv.output_dir
            _logger.info(f'Create experiment root directory at {output_dir}.')
            output_dir.mkdir(
                parents=True, exist_ok=True)
        self._temp_dir = temp_dir
