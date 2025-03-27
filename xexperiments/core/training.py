#  Copyright (c) 2024.
#  by Yi GU <yi.gu@sinicx.com>,
#  OMRON SINIC X.
#  All rights reserved.
#  This file can not be copied and/or distributed
#  without the express permission of Yi GU.
import copy

import torch
from xmodules.environment import Environment
from typing import Union
from xmodules.utils import import_utils
from xmodules.utils.typing import TypeConfig
from ..base_experiment import BaseExperiment
from .data.protocol import DataModuleProtocol
from .models.protocol import TrainingModelProtocol
from .modules.history import TrainingHistory, EpochHistory
from typing import Dict, List
import numpy as np
import imageio.v3 as iio
from typing import override, Optional
import re
import logging
from xmodules.logger import Logger
from pathlib import Path

_logger: Logger = logging.getLogger(__name__)


class Training(BaseExperiment):

    @override
    def __init__(
            self,
            xenv: Environment,
            temp_dir: Path,
            n_epochs: int,
            model_config: TypeConfig,
            checkpoint_every_n_epochs: int = -1,
            checkpoint_epochs: List[int] = None,
            save_product_every_n_epochs: int = -1,
            save_product_epochs: List[int] = None,
            test_every_n_epochs: int = -1,
            test_epochs: List[int] = None,
            validate_every_n_epochs: int = -1,
            validate_epochs: List[int] = None,
            capture_model_lowest_metrics: Optional[Dict[str, Union[str, float]]] = None,
            capture_model_highest_metrics: Optional[Dict[str, Union[str, float]]] = None,
            visualize_every_n_epochs: int = -1,
            visualize_epochs: List[int] = None,
            datamodule_config: Optional[TypeConfig] = None,
            data_module_config: Optional[TypeConfig] = None,  # renamed to datamodule_config
    ):
        super().__init__(xenv, temp_dir=temp_dir)
        distributor = xenv.distributor
        self._checkpoint_every_n_epochs = checkpoint_every_n_epochs
        if checkpoint_epochs is None:
            checkpoint_epochs = set()
        checkpoint_epochs = {int(epoch) for epoch in checkpoint_epochs}
        self._checkpoint_epochs = checkpoint_epochs
        del checkpoint_epochs

        self._save_product_every_n_epochs = int(
            save_product_every_n_epochs)
        if save_product_epochs is None:
            save_product_epochs = set()
        save_product_epochs = {
            int(epoch) for epoch in save_product_epochs}
        self._save_product_epochs = save_product_epochs

        self._test_every_n_epochs = int(test_every_n_epochs)
        if test_epochs is None:
            test_epochs = set()
        test_epochs = {int(epoch) for epoch in test_epochs}
        self._test_epochs = test_epochs
        del test_epochs

        self._validate_every_n_epochs = int(validate_every_n_epochs)
        if validate_epochs is None:
            validate_epochs = set()
        validate_epochs = {int(epoch) for epoch in validate_epochs}
        self._validate_epochs = validate_epochs
        del validate_epochs

        self._visualize_every_n_epochs = int(visualize_every_n_epochs)
        if visualize_epochs is None:
            visualize_epochs = set()
        visualize_epochs = {int(epoch) for epoch in visualize_epochs}
        self._visualize_epochs = visualize_epochs
        del visualize_epochs

        if capture_model_lowest_metrics is not None:
            capture_model_lowest_metrics: Dict[str, Union[str, float]]
            capture_model_lowest_metrics = {
                k: float(v) for k, v in capture_model_lowest_metrics.items()}

        if capture_model_highest_metrics is not None:
            capture_model_highest_metrics: Dict[str, Union[str, float]]
            capture_model_highest_metrics = {
                k: float(v) for k, v in capture_model_highest_metrics.items()}

        if capture_model_lowest_metrics is not None and capture_model_highest_metrics is not None:
            for k in capture_model_lowest_metrics:
                assert k not in capture_model_highest_metrics, f'{k} in both lowest and highest metrics.'
            for k in capture_model_highest_metrics:
                assert k not in capture_model_lowest_metrics, f'{k} in both lowest and highest metrics.'

        self._capture_model_smallest_metrics = capture_model_lowest_metrics
        self._capture_model_largest_metrics = capture_model_highest_metrics

        split_fold = self._xenv.split_fold
        output_dir = self._xenv.output_dir
        fold_output_dir = output_dir / str(split_fold)
        self._fold_output_dir = fold_output_dir
        self._image_output_dir = self._fold_output_dir / 'images'

        _logger.info('Initialize model.')
        model: TrainingModelProtocol
        model = self._get_model(model_config, n_epochs)
        _logger.info(f'Model {model.__class__} initialized.')
        model.validate_init()
        self._model = model

        self._training_history = TrainingHistory()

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

        # find checkpoint
        resume = self._try_load_checkpoint(prefix='latest')

        if not self._fold_output_dir.exists():
            _logger.info('Train from scratch.')
        if distributor.is_main_process():
            self._fold_output_dir.mkdir(exist_ok=resume, parents=False)

        self._tracker = None
        if distributor.is_main_process():
            _logger.info(
                f'Initialize tracker {distributor.tracker_name}.')
        tracker_dir = self._fold_output_dir / 'tracker_log'
        if distributor.is_main_process():
            _logger.info(f'Using Tracker log dir {tracker_dir}.')
        tracker_dir.mkdir(exist_ok=True, parents=True)

        distributor.initialize_tracker(log_dir=tracker_dir.resolve())

    @override
    def run(self) -> None:
        distributor = self._xenv.distributor
        _logger.info(
            f'Start training from epoch {self._model.current_epoch}.')

        stop_signal = False
        signal_file_path = self._fold_output_dir / 'STOP_TRAIN'
        if signal_file_path.exists():
            _logger.info('Stop signal found!')
            stop_signal = True
        trained = False
        while (self._model.current_epoch < (self._model.n_epochs + 1)) and not stop_signal:

            if distributor.is_main_process():
                _logger.info(
                    f'Set datamodule epoch {self._model.current_epoch}.')

            self._datamodule.set_epoch(self._model.current_epoch - 1)

            epoch_history = EpochHistory()
            lrs = self._model.get_current_learning_rates()
            if distributor.is_main_process():
                for i, lr in enumerate(lrs):
                    distributor.tracker_log(
                        f'lr_{i}', lr, self._model.current_epoch)
            if distributor.is_main_process():
                _logger.info(
                    f'Train epoch {self._model.current_epoch} '
                    f'with LRs {lrs}.')
            self._train_epoch(epoch_history)

            if self._epoch_require_validation():
                if distributor.is_main_process():
                    _logger.info(
                        f'Validate epoch {self._model.current_epoch}.')
                val_results: Dict[str, float] = self._validate_epoch(epoch_history)

                if self._capture_model_smallest_metrics is not None:
                    for k, v in val_results.items():
                        if k not in self._capture_model_smallest_metrics:
                            continue
                        best_v = self._capture_model_smallest_metrics[k]
                        if v < best_v:
                            if distributor.is_main_process():
                                _logger.info(
                                    f'Update best {k} from {best_v} to {v}')
                                self._capture_model_smallest_metrics[k] = v
                                _logger.info(
                                    f'Save best product by {k} '
                                    f'(epoch {self._model.current_epoch}).'
                                )
                            self._model.save_product(
                                self._fold_output_dir,
                                prefix=f'best_{k}',
                            )
                if self._capture_model_largest_metrics is not None:
                    for k, v in val_results.items():
                        if k not in self._capture_model_largest_metrics:
                            continue
                        best_v = self._capture_model_largest_metrics[k]
                        if v > best_v:
                            if distributor.is_main_process():
                                _logger.info(
                                    f'Update best {k} from {best_v} to {v}')
                                self._capture_model_largest_metrics[k] = v
                                _logger.info(
                                    f'Save best product by {k} '
                                    f'(epoch {self._model.current_epoch}).'
                                )
                            self._model.save_product(
                                self._fold_output_dir,
                                prefix=f'best_{k}',
                            )

            if self._epoch_require_test():
                if distributor.is_main_process():
                    _logger.info(
                        f'Test epoch {self._model.current_epoch}.')
                self._test_epoch(epoch_history)

            if self._epoch_require_visualization():
                if distributor.is_main_process():
                    _logger.info(
                        f'Visualize epoch {self._model.current_epoch}.')
                self._visualize_epoch()

            if self._epoch_require_save_product():
                if distributor.is_main_process():
                    _logger.info(
                        f'Save product epoch {self._model.current_epoch}.')
                self._model.save_product(
                    self._fold_output_dir,
                    prefix=f'e{self._model.current_epoch}',
                )

            self._training_history.log(
                self._model.current_epoch, epoch_history)

            self._model.epoch_step()  # prepare for the next epoch

            previous_epoch = self._model.current_epoch - 1
            if self._epoch_require_checkpoint(epoch=previous_epoch):
                if distributor.is_main_process():
                    _logger.info(
                        f'Save checkpoint epoch {previous_epoch}.')
                self._save_checkpoint(prefix='latest')

            if signal_file_path.exists():
                _logger.info('Stop signal found!')
                stop_signal = True

            trained = True

        if not trained:
            _logger.info(f'No training was proceeded.')
            return

        # previous_epoch = self._model.current_epoch - 1
        # if not self._epoch_require_checkpoint(epoch=previous_epoch):
        #     if distributor.is_main_process():
        #         _logger.info(
        #             f'Save checkpoint epoch {previous_epoch}.')
        #     self._save_checkpoint(prefix='latest')

        # _logger.info(
        #     f'Save product latest epoch '
        #     f'(epoch {previous_epoch}).')
        # self._model.save_product(
        #     self._fold_output_dir,
        #     prefix=f'latest',
        # )
        _logger.info(f'Training finished.')

    def _train_epoch(self, epoch_history: EpochHistory):
        distributor = self._xenv.distributor

        self._model.train_mode()
        loss_log: Dict[str, float] = self._model.train_epoch(
            self._datamodule.training_dataloader)

        msg = f'Epoch {self._model.current_epoch} loss'
        for tag, value in loss_log.items():
            msg += ' %s: %.8f' % (tag, value)
            if distributor.is_main_process():
                distributor.tracker_log(
                    f'train/{tag}', value, self._model.current_epoch)

        msg += '.'
        if distributor.is_main_process():
            _logger.info(msg)
        if distributor.is_main_process():
            for tag, value in loss_log.items():
                epoch_history.log(
                    f'loss_{tag}', value)

    def _test_epoch(self, epoch_history: EpochHistory):
        distributor = self._xenv.distributor
        self._model.eval_mode()
        eval_log: Dict[str, float] = self._model.test_epoch(
            self._datamodule.test_dataloader)
        msg = f'Epoch {self._model.current_epoch} eval'
        for tag, value in eval_log.items():
            msg += ' %s: %.6f' % (tag, value)
            if distributor.is_main_process():
                distributor.tracker_log(
                    f'test/{tag}', value, self._model.current_epoch)
        msg += '.'
        if distributor.is_main_process():
            _logger.info(msg)
            for tag, value in eval_log.items():
                epoch_history.log(
                    f'test_{tag}', value)

    def _validate_epoch(self, epoch_history: EpochHistory):
        distributor = self._xenv.distributor
        self._model.eval_mode()
        eval_log: Dict[str, float] = self._model.test_epoch(
            self._datamodule.validation_dataloader)
        msg = f'Epoch {self._model.current_epoch} validation'
        for tag, value in eval_log.items():
            msg += ' %s: %.6f' % (tag, value)
            if distributor.is_main_process():
                distributor.tracker_log(
                    f'val/{tag}', value, self._model.current_epoch)
        msg += '.'
        _logger.info(msg)
        if distributor.is_main_process():
            for tag, value in eval_log.items():
                epoch_history.log(
                    f'val_{tag}', value)
        return eval_log

    def _visualize_epoch(self):
        self._model.eval_mode()
        distributor = self._xenv.distributor
        tag_images: Dict[str, torch.Tensor] = self._model.visualize_epoch(
            self._datamodule.visualization_dataloader)

        if distributor.is_main_process():
            current_epoch = self._model.current_epoch
            self._image_output_dir.mkdir(parents=False, exist_ok=True)
            for tag, images in tag_images.items():
                images = (images * 255.)
                images = np.round(make_np(images)).astype(np.uint8)
                image = convert_to_HWC(images, input_format="NHWC")
                save_path = (
                    self._image_output_dir
                    / f'e{current_epoch}_{tag}.jpg'
                )
                # Image.fromarray(image).save(save_path, format='JPEG', quality=100)
                iio.imwrite(save_path, image)
                _logger.info(f'Image {tag} saved to {save_path}.')

    def _try_load_checkpoint(self, prefix='latest') -> bool:
        # find checkpoint
        distributor = self._xenv.distributor
        checkpoint_dir = self._fold_output_dir / f'{prefix}_checkpoint'
        history_path = self._fold_output_dir / f'{prefix}_history.json'
        distributor.barrier()
        if checkpoint_dir.exists():
            _logger.info(f'Found checkpoint at {checkpoint_dir}.')
            self._model.load_checkpoint(checkpoint_dir)
            _logger.info(f'Checkpoint loaded from {checkpoint_dir}.')
        else:
            if self._fold_output_dir.exists():
                _logger.info(
                    'Fold folder was created but no checkpoint found. '
                    'Aboard training.'
                )
                raise RuntimeError(
                    'Fold folder was created but no checkpoint found. '
                    'Aboard training.'
                )

        if history_path.exists():
            assert checkpoint_dir.exists()
            _logger.info(f'Found History file at {history_path}.')
            self._training_history.load_from_json(history_path)
            _logger.info(f'History file loaded from {history_path}.')

        load_path = self._fold_output_dir / f'{prefix}_lowest_metrics.ckpt'
        if load_path.exists():
            assert checkpoint_dir.exists()
            self._capture_model_smallest_metrics = torch.load(
                load_path, weights_only=True)

        load_path = self._fold_output_dir / f'{prefix}_highest_metrics.ckpt'
        if load_path.exists():
            assert load_path.exists()
            assert checkpoint_dir.exists()
            self._capture_model_largest_metrics = torch.load(
                load_path, weights_only=True)
        distributor.barrier()
        return checkpoint_dir.exists()

    def _save_checkpoint(self, prefix='latest') -> None:
        checkpoint_dir = self._fold_output_dir / f'{prefix}_checkpoint'
        _logger.info(f'Saving checkpoint to {checkpoint_dir}.')
        self._model.save_checkpoint(checkpoint_dir)
        _logger.info(f'Checkpoint saved to {checkpoint_dir}.')

        distributor = self._xenv.distributor
        history_path = self._fold_output_dir / f'{prefix}_history.json'
        if distributor.is_main_process():
            _logger.info(f'Saving history file to {history_path}.')
            self._training_history.to_json(history_path)
            _logger.info(f'History file saved to {history_path}.')

        if self._capture_model_smallest_metrics is not None:
            save_path = self._fold_output_dir / f'{prefix}_lowest_metrics.ckpt'
            if distributor.is_main_process():
                _logger.info(f'Saving lowest metrics to {save_path}.')
                torch.save(
                    self._capture_model_smallest_metrics, save_path)
        if self._capture_model_largest_metrics is not None:
            save_path = self._fold_output_dir / f'{prefix}_highest_metrics.ckpt'
            if distributor.is_main_process():
                _logger.info(f'Saving highest metrics to {save_path}.')
                torch.save(
                    self._capture_model_largest_metrics, save_path)

        distributor.barrier()

    def _epoch_require_check(
            self, every_n_epochs=-1, epoch_list=None, epoch=None):
        if epoch_list is None:
            epoch_list = []
        epoch = self._model.current_epoch if epoch is None else epoch

        if epoch in epoch_list:
            return True
        if every_n_epochs > 0 and epoch % every_n_epochs == 0:
            return True
        return False

    def _epoch_require_test(self, epoch=None):
        dataload_available = self._datamodule.test_dataloader is not None
        return dataload_available and self._epoch_require_check(
            self._test_every_n_epochs, self._test_epochs, epoch=epoch)

    def _epoch_require_validation(self, epoch=None):
        dataload_available = self._datamodule.validation_dataloader is not None
        return dataload_available and self._epoch_require_check(
            self._validate_every_n_epochs, self._validate_epochs, epoch=epoch)

    def _epoch_require_visualization(self, epoch=None):
        dataload_available = self._datamodule.visualization_dataloader is not None
        return dataload_available and self._epoch_require_check(
            self._visualize_every_n_epochs,
            self._visualize_epochs,
            epoch=epoch,
        )

    def _epoch_require_save_product(self, epoch=None):
        return self._epoch_require_check(
            self._save_product_every_n_epochs,
            self._save_product_epochs,
            epoch=epoch
        )

    def _epoch_require_checkpoint(self, epoch=None):
        return self._epoch_require_check(
            self._checkpoint_every_n_epochs,
            self._checkpoint_epochs,
            epoch=epoch,
        )

    def _get_model(
            self,
            model_config,
            n_epochs,
    ) -> TrainingModelProtocol:
        model_config_ = copy.deepcopy(model_config)
        model_config_['class'] = \
            f'xexperiments.core.models.{model_config["class"]}'

        model = import_utils.get_object_from_config(
            model_config_,
            xenv=self._xenv,
            temp_dir=self._temp_dir / 'model',
            n_epochs=n_epochs,
        )
        return model


_INVALID_TAG_CHARACTERS = re.compile(r'[^-/\w.]')
def _clean_tag(name):
    # In the past, the first argument to summary ops was a tag, which allowed
    # arbitrary characters. Now we are changing the first argument to be the node
    # name. This has a number of advantages (users of summary ops now can
    # take advantage of the tf name scope system) but risks breaking existing
    # usage, because a much smaller set of characters are allowed in node names.
    # This function replaces all illegal characters with _s, and logs a warning.
    # It also strips leading slashes from the name.
    if name is not None:
        new_name = _INVALID_TAG_CHARACTERS.sub('_', name)
        new_name = new_name.lstrip('/')  # Remove leading slashes
        if new_name != name:
            _logger.info(
                'Summary name %s is illegal; using %s instead.' % (name, new_name))
            name = new_name
    return name


def convert_to_HWC(tensor, input_format):  # tensor: numpy array
    import numpy as np
    assert len(set(input_format)) == len(input_format), "You can not use the same dimension shorthand twice. \
        input_format: {}".format(input_format)
    assert len(tensor.shape) == len(input_format), "size of input tensor and input format are different. \
        tensor shape: {}, input_format: {}".format(tensor.shape, input_format)
    input_format = input_format.upper()

    if len(input_format) == 4:
        index = [input_format.find(c) for c in 'NCHW']
        tensor_NCHW = tensor.transpose(index)
        tensor_CHW = make_grid(tensor_NCHW)
        return tensor_CHW.transpose(1, 2, 0)

    if len(input_format) == 3:
        index = [input_format.find(c) for c in 'HWC']
        tensor_HWC = tensor.transpose(index)
        if tensor_HWC.shape[2] == 1:
            tensor_HWC = np.concatenate([tensor_HWC, tensor_HWC, tensor_HWC], 2)
        return tensor_HWC

    if len(input_format) == 2:
        index = [input_format.find(c) for c in 'HW']
        tensor = tensor.transpose(index)
        tensor = np.stack([tensor, tensor, tensor], 2)
        return tensor


def make_grid(I, ncols=8):
    # I: N1HW or N3HW
    import numpy as np
    assert isinstance(
        I, np.ndarray), 'plugin error, should pass numpy array here'
    if I.shape[1] == 1:
        I = np.concatenate([I, I, I], 1)
    assert I.ndim == 4 and I.shape[1] == 3 or I.shape[1] == 4
    nimg = I.shape[0]
    H = I.shape[2]
    W = I.shape[3]
    ncols = min(nimg, ncols)
    nrows = int(np.ceil(float(nimg) / ncols))
    canvas = np.zeros((I.shape[1], H * nrows, W * ncols), dtype=I.dtype)
    i = 0
    for y in range(nrows):
        for x in range(ncols):
            if i >= nimg:
                break
            canvas[:, y * H:(y + 1) * H, x * W:(x + 1) * W] = I[i]
            i = i + 1
    return canvas


def make_np(x):
    if isinstance(x, list):
        return check_nan(np.array(x))
    if isinstance(x, np.ndarray):
        return check_nan(x)
    if np.isscalar(x):
        return check_nan(np.array([x]))
    if 'torch' in str(type(x)):
        return check_nan(prepare_pytorch(x))
    raise NotImplementedError(
        'Got {}, but expected numpy array or torch tensor.'.format(type(x)))


def check_nan(array):
    tmp = np.sum(array)
    if np.isnan(tmp) or np.isinf(tmp):
        _logger.warning('NaN or Inf found in input tensor.')
    return array


def prepare_pytorch(x):
    import torch
    if isinstance(x, torch.autograd.Variable):
        x = x.data
    x = x.cpu().numpy()
    return