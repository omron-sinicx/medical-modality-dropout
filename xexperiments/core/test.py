#  Copyright (c) 2024.
#  by Yi GU <yi.gu@sinicx.com>,
#  OMRON SINIC X.
#  All rights reserved.
#  This file can not be copied and/or distributed
#  without the express permission of Yi GU.


from xmodules.environment import Environment
from xmodules.utils import import_utils, os_utils
from xmodules.utils.typing import TypeConfig, TypePathLike
from ..base_experiment import BaseExperiment
from .data.protocol import DataModuleProtocol
from .data.datamodule import DataModule
from .models.protocol import TestModelProtocol
from typing import override, Optional
import logging
from xmodules.logger import Logger
from pathlib import Path
import copy
from typing import Dict

_logger: Logger = logging.getLogger(__name__)


class Test(BaseExperiment):

    @override
    def __init__(
            self,
            xenv: Environment,
            temp_dir: Path,
            model_config: TypeConfig,
            product_load_dir: TypePathLike,
            product_load_prefix: str = 'latest',
            product_load_fold_wise=True,
            datamodule_config: Optional[TypeConfig] = None,
            data_module_config: Optional[TypeConfig] = None,  # renamed to datamodule_config
    ):
        super().__init__(xenv, temp_dir=temp_dir)

        _logger.info('Initialize model.')
        model: TestModelProtocol
        model = self._get_model(model_config)
        _logger.info(f'Model {model.__class__} initialized.')
        model.validate_init()
        self._model = model

        if product_load_dir is not None:
            product_load_dir = os_utils.format_path_string(product_load_dir)
            if product_load_fold_wise:
                product_load_dir = product_load_dir / str(self._xenv.split_fold)
            _logger.info(f'Load product from {product_load_dir}.')
            self._model.load_product(
                load_dir=product_load_dir, prefix=product_load_prefix, strict=True)

        _logger.info('Initialize data module.')
        self._data_module: DataModuleProtocol
        if datamodule_config is None and data_module_config is None:
            raise RuntimeError(
                f'Provide either datamodule_config or data_module_config')
        if datamodule_config is not None and data_module_config is not None:
            raise RuntimeError(
                f'Only accepts either datamodule_config or data_module_config')
        if datamodule_config is None:
            assert data_module_config is not None
            datamodule_config: Dict = data_module_config

        _datamodule_config: Dict = copy.deepcopy(datamodule_config)
        if 'class' not in _datamodule_config:
            _datamodule_config['class'] = 'xexperiments.core.data.datamodule.DataModule'
        self._datamodule = import_utils.get_object_from_config(
            _datamodule_config, xenv=self._xenv)
        del _datamodule_config
        _logger.info('Data module initialized.')

    @override
    def run(self) -> None:
        _logger.info('Start model test.')
        self._model.switch_mode(train=False)
        self._model.test_and_save(
            self._xenv.output_dir,
            self._datamodule,
            )

        _logger.info('Model tesh finished.')

    def _get_model(
            self,
            model_config,
    ) -> TestModelProtocol:
        model_config_ = copy.deepcopy(model_config)
        model_config_['class'] = \
            f'xexperiments.core.models.{model_config["class"]}'

        model = import_utils.get_object_from_config(
            model_config_,
            xenv=self._xenv,
            temp_dir=self._temp_dir / 'model',
        )
        return model
