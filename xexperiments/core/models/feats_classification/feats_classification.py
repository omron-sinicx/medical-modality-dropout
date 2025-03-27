#  Copyright (c) 2025.
#  by Yi GU <yi.gu@sinicx.com>,
#  OMRON SINIC X.
#  All rights reserved.
#  This file can not be copied and/or distributed
#  without the express permission of Yi GU.

import torch
from pathlib import Path
from typing import (
    Optional, Union, List, Literal, Dict, Tuple, Sequence, override)
import logging
from contextlib import contextmanager
import polars as pl
from torch.utils.data import DataLoader
from abc import ABC, abstractmethod
import numpy.typing as npt
from collections import defaultdict
import numpy as np
import os

from xmodules.utils.typing import TypeConfig
from xmodules.utils import torch_utils
from xmodules.utils.typing import TypeNPDTypeFloat
from xmodules.environment import Environment
from xmodules.tqdm import tqdm

from .modules.feats_classifier import FeatsClassifier
from ..base_model import BaseTrainingModel, BaseTestModel
from ...modules.epoch_loss_collector import EpochLossCollector
from ..ct_chunk_classification.modules.ema import LitEma
from ..ct_chunk_classification.ct_classification import (
    _calc_binary_confmat_scores,
    _calc_scores_all_thresholds,
    _calibrate_probability,
)
from ..tabular_classification.tabular_classification import (
    _calc_binary_prob_metrics,
)
from ...data.protocol import DataModuleProtocol



_logger = logging.getLogger(__name__)


def _get_classifier(
        in_channels: int,
        out_channels: int,
        classifier_config: TypeConfig,
) -> torch.nn.Module:
    classifier = FeatsClassifier(
        in_channels=in_channels,
        out_channels=out_channels,
        **classifier_config,
    )
    return classifier


class BaseTraining(BaseTrainingModel, ABC):
    @override
    def __init__(
            self,
            xenv: Environment,
            temp_dir: Path,
            n_epochs: int,
            in_channels: int,
            out_channels: int,
            classifier_config: TypeConfig,
            optimizer_config: TypeConfig,
            lr_scheduler_config: TypeConfig,
            data_feats_key: str,
            n_warmup_steps: Optional[int] = None,
            use_param_zd_groups: bool = True,
            use_ema: bool = True,
            use_compiling: bool = False,
            multi_label=False,
            criterion: Literal['bce', 'ce'] = 'bce',
            label_smoothing=0.0,
            tqdm_train_mininterval=300,
            accumulate_grad_steps=1,
    ) -> None:
        super().__init__(
            xenv=xenv,
            temp_dir=temp_dir,
            n_epochs=n_epochs,
            tqdm_train_mininterval=tqdm_train_mininterval,
            accumulate_grad_steps=accumulate_grad_steps,
        )
        distributor = self._xenv.distributor
        if distributor.is_main_process():
            _logger.info(f'Using device: {distributor.device}')

        self._data_feats_key = data_feats_key

        self._use_ema = use_ema

        self._criterion = criterion

        if self._criterion == 'ce':
            assert not multi_label

        self._in_channels = in_channels
        self._out_channels = out_channels
        self._multi_label = multi_label
        self._use_compiling = use_compiling

        if self._criterion == 'bce':
            from ...networks.loss.cross_entropy import BCEWithLogitsLoss
            crit = BCEWithLogitsLoss(
                label_smoothing=label_smoothing,
                is_multi_label=self._multi_label,
            )
            crit = distributor.to_device(crit)
            crit = distributor.compile(
                crit, enabled=self._use_compiling)
            self._crit = crit
        elif self._criterion == 'ce':
            from torch.nn import CrossEntropyLoss
            self._crit = CrossEntropyLoss(
                label_smoothing=label_smoothing)
        else:
            raise NotImplementedError(criterion)

        with distributor.init_model():
            classifier = _get_classifier(
                in_channels=self._in_channels,
                out_channels=self._out_channels,
                classifier_config=classifier_config,
            )

        if distributor.is_main_process():
            n_train, n_fixed, n_total = torch_utils.count_parameters(
                classifier)
            _logger.info(
                f'Model {classifier.__class__.__name__} has '
                f'{n_train} trainable, {n_fixed} fixed, '
                f'and {n_total} total parameters.')
            _logger.info(f"\n{classifier}")

        classifier, g_optimizer, g_scheduler, g_warmupper = (
            self._get_optimization_components(
                model=classifier,
                optimizer_config=optimizer_config,
                lr_scheduler_config=lr_scheduler_config,
                use_compiling=self._use_compiling,
                n_warmup_steps=n_warmup_steps,
                use_param_zd_groups=use_param_zd_groups,
            )
        )

        self._models += [classifier]
        self._optimizers += [g_optimizer]
        self._schedulers += [g_scheduler]
        self._warmuppers += [g_warmupper]
        self._classifier = classifier
        del classifier, g_optimizer, g_scheduler
        self._register_product('classifier', self._classifier)

        if self._use_ema:
            with distributor.init_model():
                self._classifier_ema = LitEma(
                    distributor.unwrap_model(self._classifier))

    def _compute_loss(
            self,
            data: Dict,
            batch_id: int,
            batch_size: int,
            elc: EpochLossCollector,
    ) -> Tuple[int, Sequence[torch.Tensor]]:
        distributor = self._xenv.distributor

        feats, label = distributor.to_device(
            data[self._data_feats_key], data['label'])

        n_samples = len(label)
        pred_logit = self._classifier(feats)  # (B, n_classes)
        loss = self._crit(pred_logit, label)
        elc.log('ce', loss)
        return n_samples, (loss, )

    @torch.no_grad()
    def visualize_epoch(
            self, dataloader: DataLoader
    ) -> Dict[
        str,
        Union[
            torch.Tensor,
            npt.NDArray[TypeNPDTypeFloat],
        ]
    ]:
        raise NotImplementedError

    def _optimization_step(
            self, elc: EpochLossCollector) -> None:
        if self._use_ema:
            self._classifier_ema(
                self._xenv.distributor.unwrap_model(self._classifier))
        pass

    @contextmanager
    def _ema_scope(self):
        if self._use_ema:
            classifier = self._xenv.distributor.unwrap_model(
                self._classifier)
            self._classifier_ema.store(classifier.parameters())
            self._classifier_ema.copy_to(classifier)
        try:
            yield None
        finally:
            if self._use_ema:
                self._classifier_ema.restore(classifier.parameters())

    @override
    def save_product(self, save_dir: Path, prefix='latest') -> None:
        with self._ema_scope():
            super().save_product(save_dir, prefix)


class BinaryClassificationTraining(BaseTraining):
    @override
    def __init__(
            self,
            xenv: Environment,
            temp_dir: Path,
            n_epochs: int,
            in_channels: int,
            classifier_config: TypeConfig,
            optimizer_config: TypeConfig,
            lr_scheduler_config: TypeConfig,
            data_feats_key: str,
            n_warmup_steps: Optional[int] = None,
            use_param_zd_groups: bool = True,
            use_ema: bool = True,
            use_compiling: bool = True,
            label_smoothing=0.0,
            tqdm_train_mininterval=300,
            accumulate_grad_steps=1,
    ) -> None:
        super().__init__(
            xenv=xenv,
            temp_dir=temp_dir,
            n_epochs=n_epochs,
            in_channels=in_channels,
            out_channels=1,
            classifier_config=classifier_config,
            optimizer_config=optimizer_config,
            lr_scheduler_config=lr_scheduler_config,
            data_feats_key=data_feats_key,
            n_warmup_steps=n_warmup_steps,
            use_param_zd_groups=use_param_zd_groups,
            use_ema=use_ema,
            use_compiling=use_compiling,
            multi_label=True,
            criterion='bce',
            label_smoothing=label_smoothing,
            tqdm_train_mininterval=tqdm_train_mininterval,
            accumulate_grad_steps=accumulate_grad_steps,
        )

    def _compute_loss(
            self,
            data: Dict,
            batch_id: int,
            batch_size: int,
            elc: EpochLossCollector,
    ) -> Tuple[int, Sequence[torch.Tensor]]:
        distributor = self._xenv.distributor

        feats, label = distributor.to_device(
            data[self._data_feats_key], data['label'])

        n_samples = len(label)
        pred_logit = self._classifier(feats)  # (B, n_classes)
        label = label.unsqueeze(1).to(pred_logit.dtype)
        loss = self._crit(pred_logit, label)
        elc.log('ce', loss)
        return n_samples, (loss, )

    @torch.no_grad()
    def test_epoch(
            self, dataloader: DataLoader) -> Dict[str, float]:

        val_results_df = self._infer_a_dataloader(
            dataloader,
            distributor=self._xenv.distributor,
            classifier=self._classifier,
            desc='Testing',
        )

        d_pred_probs = torch.from_numpy(val_results_df.select(
            'pred_prob').to_series().to_numpy())
        d_pred_logits = torch.from_numpy(val_results_df.select(
            'pred_logit').to_series().to_numpy())
        d_labels = torch.from_numpy(val_results_df.select(
            'label').to_series().to_numpy())

        d_pred_probs = self._xenv.distributor.to_device(d_pred_probs)
        d_pred_logits = self._xenv.distributor.to_device(d_pred_logits)
        d_labels = self._xenv.distributor.to_device(d_labels)
        probs_evals = _calc_binary_prob_metrics(
            d_pred_probs, d_labels)
        confmat_evals = _calc_binary_confmat_scores(
            d_pred_probs, d_labels, 0.5)
        ce_loss = self._crit(
            d_pred_logits.unsqueeze(1),
            d_labels.unsqueeze(1).to(d_pred_logits.dtype),
        )

        # evals = probs_evals | confmat_evals
        evals = {**probs_evals, **confmat_evals, 'ce': ce_loss}
        for k, v in evals.items():
            if isinstance(v, torch.Tensor):
                evals[k] = v.item()
        return evals

    @staticmethod
    @abstractmethod
    def _infer_a_dataloader(
            dataloader: DataLoader,
            distributor,
            classifier,
            desc='Testing',
    ) -> pl.DataFrame:
        raise NotImplementedError


class NLSTBinaryClassificationTraining(BinaryClassificationTraining):
    @override
    def __init__(
            self,
            xenv: Environment,
            temp_dir: Path,
            n_epochs: int,
            classifier_config: TypeConfig,
            optimizer_config: TypeConfig,
            lr_scheduler_config: TypeConfig,
            data_feats_key: str = 'feat_a',
            n_warmup_steps: Optional[int] = None,
            use_param_zd_groups: bool = True,
            use_ema: bool = True,
            use_compiling: bool = True,
            label_smoothing=0.0,
            tqdm_train_mininterval=300,
            accumulate_grad_steps=1,
    ) -> None:
        super().__init__(
            xenv=xenv,
            temp_dir=temp_dir,
            n_epochs=n_epochs,
            in_channels=1408,
            classifier_config=classifier_config,
            optimizer_config=optimizer_config,
            lr_scheduler_config=lr_scheduler_config,
            data_feats_key=data_feats_key,
            n_warmup_steps=n_warmup_steps,
            use_param_zd_groups=use_param_zd_groups,
            use_ema=use_ema,
            use_compiling=use_compiling,
            label_smoothing=label_smoothing,
            tqdm_train_mininterval=tqdm_train_mininterval,
            accumulate_grad_steps=accumulate_grad_steps,
        )

    @staticmethod
    @torch.no_grad()
    def _infer_a_dataloader(
            dataloader: DataLoader,
            distributor,
            classifier,
            desc='Testing',
            data_feats_key='feat_a',
    ) -> pl.DataFrame:
        if distributor.is_main_process():
            iterator = tqdm(
                dataloader,
                desc=desc,
                mininterval=30,
                maxinterval=60,
                total=(n_iter := len(dataloader)),
            )
        else:
            iterator = dataloader

        res_collectors: Dict[str, Union[List, torch.Tensor]] = defaultdict(list)
        for data in iterator:
            patient_ids = data['patient_id']
            study_ids = data['study_id']
            series_ids = data['series_id']
            feats = distributor.to_device(data[data_feats_key])
            label = data['label']
            duplicated = data['duplicated']

            pred_logit = classifier(feats).to(torch.float64)
            pred_logit = pred_logit.squeeze(1)
            pred_prob = torch.sigmoid(pred_logit)

            res_collectors['patient_id'].append(patient_ids)  # List[str]
            res_collectors['study_id'].append(study_ids)  # List[str]
            res_collectors['series_id'].append(series_ids)  # List[str]
            res_collectors['pred_logit'].append(pred_logit.cpu())  # List[Tensor]
            res_collectors['pred_prob'].append(pred_prob.cpu())  # List[Tensor]
            res_collectors['label'].append(label)  # List[Tensor]
            res_collectors['duplicated'].append(duplicated)  # List[Tensor]
        # dataset aggregation
        for k, v in res_collectors.items():
            if isinstance(v[0], torch.Tensor):
                v = torch.cat(v, dim=0)
            else:
                v = sum(v, [])
            res_collectors[k] = v

        duplicated = res_collectors.pop('duplicated')
        if distributor.is_distributed():
            # Solve duplication
            if torch.any(duplicated):
                take = torch.logical_not(duplicated)
                for k, v in res_collectors.items():
                    if isinstance(v, torch.Tensor):
                        res_collectors[k] = v[take]
                    elif isinstance(v, List):
                        res_collectors[k] = [
                            v[i] for i in range(len(v)) if take[i]]
                    else:
                        raise NotImplementedError(type(v))

            # Rank aggregation
            for k, v in res_collectors.items():
                v = sum(distributor.all_gather_object(v), [])
                if isinstance(v[0], torch.Tensor):
                    v = torch.cat(v, dim=0)
                res_collectors[k] = v

        else:
            assert not torch.any(duplicated)

        df_results = {}
        for k, v in res_collectors.items():
            if isinstance(v, torch.Tensor):
                df_results[k] = v.numpy()
            elif isinstance(v, List):
                df_results[k] = v
            else:
                raise NotImplementedError(type(v))
        del res_collectors

        return pl.DataFrame(data=df_results)


class BaseTest(BaseTestModel, ABC):
    @override
    def __init__(
            self,
            xenv: Environment,
            temp_dir: Path,
            in_channels: int,
            out_channels: int,
            classifier_config: TypeConfig,
            data_feats_key: str,
            use_compiling: bool = False,
            multi_label=False,
            criterion: Literal['bce', 'ce'] = 'bce',
    ) -> None:
        super().__init__(
            xenv=xenv,
            temp_dir=temp_dir,
        )

        distributor = self._xenv.distributor
        if distributor.is_main_process():
            _logger.info(f'Using device: {distributor.device}')

        self._criterion = criterion

        if self._criterion == 'ce':
            assert not multi_label

        self._data_feats_key = data_feats_key

        self._in_channels = in_channels
        self._out_channels = out_channels
        self._multi_label = multi_label
        self._use_compiling = use_compiling

        with distributor.init_model():
            classifier = _get_classifier(
                in_channels=self._in_channels,
                out_channels=self._out_channels,
                classifier_config=classifier_config,
            )

        if distributor.is_main_process():
            n_train, n_fixed, n_total = torch_utils.count_parameters(
                classifier)
            _logger.info(
                f'Model {classifier.__class__.__name__} has '
                f'{n_train} trainable, {n_fixed} fixed, '
                f'and {n_total} total parameters.')
            _logger.info(f"\n{classifier}")
        self._classifier = classifier
        self._classifier.eval()
        self._classifier.requires_grad_(False)
        self._classifier = distributor.compile(
            self._classifier, enabled=self._use_compiling)
        self._register_product('classifier', self._classifier)

    def switch_mode(self, train=True) -> None:
        self._classifier.train(train)

    def validate_init(self) -> None:
        pass


class BaseBinaryClassificationTest(BaseTest, ABC):
    @override
    def __init__(
            self,
            xenv: Environment,
            temp_dir: Path,
            in_channels: int,
            classifier_config: TypeConfig,
            data_feats_key: str,
            use_compiling: bool = False,
    ):
        super().__init__(
            xenv=xenv,
            temp_dir=temp_dir,
            in_channels=in_channels,
            out_channels=1,
            classifier_config=classifier_config,
            data_feats_key=data_feats_key,
            use_compiling=use_compiling,
            multi_label=True,
            criterion='bce',
        )

    @staticmethod
    @torch.no_grad()
    def _calc_th_score(
            results_df: pl.DataFrame, desc: str, n_workers: int,
    ) -> pl.DataFrame:
        pred_probs = torch.from_numpy(results_df.select(
            'pred_prob').to_series().to_numpy().astype(np.float64, copy=False))
        labels = torch.from_numpy(results_df.select(
            'label').to_series().to_numpy().astype(int, copy=False))
        return _calc_scores_all_thresholds(
            pred_probs, labels,
            n_workers=n_workers, desc=desc,
        )

    @staticmethod
    @torch.no_grad()
    def _calibrate(
            target_df: pl.DataFrame, source_df: pl.DataFrame,
    ) -> Tuple[pl.DataFrame, pl.DataFrame]:
        target_probs = target_df.select(
            'pred_prob'
        ).to_series().to_numpy().astype(np.float64, copy=False)
        source_probs = source_df.select(
            'pred_prob'
        ).to_series().to_numpy().astype(np.float64, copy=False)
        source_labels = source_df.select(
            'label'
        ).to_series().to_numpy().astype(np.float64, copy=False)

        calib_target_probs, calib_source_probs = _calibrate_probability(
            target_probs, source_probs, source_labels)
        calib_target_df = target_df.with_columns(
            pred_prob=pl.Series(calib_target_probs))
        calib_source_df = source_df.with_columns(
            pred_prob=pl.Series(calib_source_probs))
        return calib_target_df, calib_source_df


class NLSTBinaryClassificationTest(BaseBinaryClassificationTest):
    @override
    def __init__(
            self,
            xenv: Environment,
            temp_dir: Path,
            classifier_config: TypeConfig,
            use_compiling: bool = False,
            n_workers: int = 8,
    ) -> None:
        super().__init__(
            xenv=xenv,
            temp_dir=temp_dir,
            in_channels=1408,
            classifier_config=classifier_config,
            data_feats_key='feat_a',
            use_compiling=use_compiling,
        )

        self._n_workers = min(n_workers, self._xenv.n_workers)
        os.environ['NUMEXPR_MAX_THREADS'] = str(self._n_workers)

    @torch.no_grad()
    def test_and_save(
            self,
            save_dir: Path,
            datamodule: Optional[DataModuleProtocol] = None,
    ) -> None:
        assert datamodule is not None
        distributor = self._xenv.distributor
        broadcast = distributor.broadcast_object
        split_fold = self._xenv.split_fold
        output_dir = save_dir / 'results'
        output_dir.mkdir(parents=False, exist_ok=True)

        val_df = NLSTBinaryClassificationTraining._infer_a_dataloader(
            datamodule.validation_dataloader,
            distributor=self._xenv.distributor,
            classifier=self._classifier,
            desc='Validating',
        )

        test_df = NLSTBinaryClassificationTraining._infer_a_dataloader(
            datamodule.test_dataloader,
            distributor=self._xenv.distributor,
            classifier=self._classifier,
            desc='Testing',
        )

        val_th_df = None
        if distributor.is_main_process():
            val_th_df = self._calc_th_score(
                val_df,
                desc='Calculating thresholds scores',
                n_workers=self._n_workers,
            )
        if distributor.is_distributed():
            val_th_df = broadcast(val_th_df)

        if distributor.is_main_process():
            val_df.write_excel(
                output_dir / f'val_f{split_fold}.xlsx')
            test_df.write_excel(
                output_dir / f'test_f{split_fold}.xlsx')
            val_th_df.write_excel(
                output_dir / f'val_th_f{split_fold}.xlsx')

        calib_test_df = None
        calib_val_df = None
        calib_val_th_df = None
        if distributor.is_main_process():
            calib_test_df, calib_val_df = self._calibrate(
                test_df, val_df)
            calib_val_th_df = self._calc_th_score(
                calib_val_df,
                desc='Calculating thresholds scores',
                n_workers=self._n_workers,
            )
        if distributor.is_distributed():
            calib_test_df = broadcast(calib_test_df)
            calib_val_df = broadcast(calib_val_df)
            calib_val_th_df = broadcast(calib_val_th_df)

        if distributor.is_main_process():
            calib_test_df.write_excel(
                output_dir
                / f'calib_test_f{split_fold}.xlsx'
            )
            calib_val_df.write_excel(
                output_dir
                / f'calib_val_f{split_fold}.xlsx'
            )
            calib_val_th_df.write_excel(
                output_dir
                / f'calib_val_th_f{split_fold}.xlsx'
            )