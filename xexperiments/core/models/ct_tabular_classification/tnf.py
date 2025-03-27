#  Copyright (c) 2024.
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
from dataclasses import dataclass
import polars as pl
from torch.utils.data import DataLoader
from abc import ABC, abstractmethod
import numpy.typing as npt
from collections import defaultdict
import functools
import dataclasses
import os

from torchmetrics.functional.classification.auroc import binary_auroc
from torchmetrics.functional.classification.average_precision import (
    binary_average_precision)

from xmodules.distributor import DistributorProtocol
from xmodules.utils.typing import TypeConfig
from xmodules.utils import torch_utils, os_utils
from xmodules.utils.eval_utils import torch_eval_utils
from xmodules.utils.typing import TypeNPDTypeFloat
from xmodules.environment import Environment
from xmodules.tqdm import tqdm

from ..base_model import BaseTrainingModel, BaseTestModel
from ...data.protocol import DataModuleProtocol
from ...modules.epoch_loss_collector import EpochLossCollector
from ..ct_chunk_classification.modules.ema import LitEma
from ..ct_chunk_classification.ct_classification import (
    _calc_binary_confmat_scores,
    _calc_scores_all_thresholds,
    _calibrate_probability,

)

_logger = logging.getLogger(__name__)

def _get_classifier(
        in_channels_a: int,
        in_channels_b: int,
        out_channels: int,
        classifier_config: TypeConfig,
        predict_std: bool,
) -> torch.nn.Module:
    from .modules.tnf_transformer import TNF
    classifier_name = classifier_config.pop('name')
    if classifier_name == 'tnf':
        classifier = TNF(
            in_channels_a=in_channels_a,
            in_channels_b=in_channels_b,
            out_channels=out_channels,
            **classifier_config,
            predict_std=predict_std,
        )
    else:
        raise NotImplementedError
    return classifier


class BaseTraining(BaseTrainingModel, ABC):
    @override
    def __init__(
            self,
            xenv: Environment,
            temp_dir: Path,
            n_epochs: int,
            in_channels_a: int,
            in_channels_b: int,
            out_channels: int,
            classifier_config: TypeConfig,
            optimizer_config: TypeConfig,
            lr_scheduler_config: TypeConfig,
            n_warmup_steps: Optional[int] = None,
            use_param_zd_groups: bool = True,
            use_ema: bool = True,
            use_compiling: bool = False,
            multi_label=False,
            criterion: Literal['bce', 'ce'] = 'bce',
            label_smoothing=0.0,
            lambda_single_modal=0,
            rescale_branch_loss=False,
            contrastive_pretrain_dir: Optional[Path] = None,
            contrastive_pretrain_prefix: str = 'latest',
            tqdm_train_mininterval=300,
            accumulate_grad_steps=1,
            predict_std=False,
            n_softmax_sampling: int = 0,  # 100 at least
            n_mc_sampling: int = 0,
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

        distributor = self._xenv.distributor
        split_fold = self._xenv.split_fold

        if contrastive_pretrain_dir is not None:
            contrastive_pretrain_dir = os_utils.format_path_string(
                contrastive_pretrain_dir)
            contrastive_pretrain_dir = (
                    contrastive_pretrain_dir / str(split_fold))

        self._lambda_single_modal = lambda_single_modal

        if predict_std:
            assert n_softmax_sampling > 0, n_softmax_sampling
            assert n_mc_sampling > 0, n_mc_sampling
            _logger.info(
                f'Using softmax_sampling: {n_softmax_sampling}')

        self._predict_std = predict_std
        self._n_softmax_sampling = n_softmax_sampling
        self._n_mc_sampling = n_mc_sampling
        self._rescale_branch_loss = rescale_branch_loss

        self._use_ema = use_ema
        self._criterion = criterion

        if self._criterion == 'ce':
            assert not multi_label

        self._in_channels_a = in_channels_a
        self._in_channels_b = in_channels_b
        self._out_channels = out_channels
        self._multi_label = multi_label
        self._use_compiling = use_compiling

        if self._criterion == 'bce':
            from ...networks.loss.cross_entropy import BCEWithLogitsLoss
            crit = BCEWithLogitsLoss(
                label_smoothing=label_smoothing,
                is_multi_label=self._multi_label,
                reduction='none',
            )
            crit = distributor.to_device(crit)
            self._crit = crit
        elif self._criterion == 'ce':
            from torch.nn import CrossEntropyLoss
            self._crit = CrossEntropyLoss(
                label_smoothing=label_smoothing,
                reduction='none',
            )
        else:
            raise NotImplementedError(criterion)

        with distributor.init_model():
            classifier = _get_classifier(
                in_channels_a=self._in_channels_a,
                in_channels_b=self._in_channels_b,
                out_channels=self._out_channels,
                classifier_config=classifier_config,
                predict_std=self._predict_std,
            )
        if contrastive_pretrain_dir is not None:
            contrastive_load_path = (
                    contrastive_pretrain_dir
                    / f'{contrastive_pretrain_prefix}_classifier.pt'
            )
            _logger.info(
                f'Loading contrastive pretrain '
                f'from {contrastive_load_path}'
            )
            classifier.load_contrastive_state_dict(
                torch.load(contrastive_load_path, weights_only=True))

        if distributor.is_main_process():
            n_train, n_fixed, n_total = torch_utils.count_parameters(
                classifier)
            _logger.info(
                f'Model {classifier.__class__.__name__} has '
                f'{n_train} trainable, {n_fixed} fixed, '
                f'and {n_total} total parameters.')
            _logger.info(f"\n{classifier}")

        if self._n_mc_sampling > 0:
            assert classifier.using_mc_dropout
        if classifier.using_mc_dropout:
            assert self._n_mc_sampling > 0

        from .modules.tnf_transformer import (
            FeatureTokenizer,
            ClassToken,
            EmptyToken,
            PositionalEmbedding,
            DifferentiableChoice,
        )
        classifier, g_optimizer, g_scheduler, g_warmupper = (
            self._get_optimization_components(
                model=classifier,
                optimizer_config=optimizer_config,
                lr_scheduler_config=lr_scheduler_config,
                use_compiling=self._use_compiling,
                n_warmup_steps=n_warmup_steps,
                use_param_zd_groups=use_param_zd_groups,
                param_groups_kwargs=dict(
                    zero_decay_layer_types=[
                        torch.nn.LayerNorm,
                        FeatureTokenizer,
                        ClassToken,
                        EmptyToken,
                        PositionalEmbedding,
                        DifferentiableChoice,
                    ]
                )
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

        self._test_data_collect_keys = [
            'label',
        ]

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

    @staticmethod
    def _prob_n_uncert_mc_n_pred_std(
            model_output: torch.Tensor,
            n_softmax_sampling,
            activation: Literal['sigmoid', 'softmax'],
    ):
        init_kwargs = dict(
            dtype=model_output.dtype, device=model_output.device)

        # (B, C, M) (B, C, M)
        logit_means, logit_logstds = model_output.chunk(2, dim=1)
        logit_stds = torch.exp(logit_logstds)
        del logit_logstds
        logit_vars = torch.square(logit_stds)
        del logit_stds

        # (B, C, M) -> (B, C)
        var_ale = torch.mean(logit_vars, dim=-1)
        var_epi = torch.var(logit_means, dim=-1)
        var_ent = var_ale + var_epi
        del logit_vars

        # Monte carlo aggregation
        # (B, C, M) -> (B, C)
        predictive_logit = torch.mean(logit_means, dim=-1)

        sampling_shape = (
            predictive_logit.shape[0],
            predictive_logit.shape[1],
            n_softmax_sampling,
        )
        factory_kwargs = dict(
            dtype=predictive_logit.dtype,
            device=predictive_logit.device,
        )

        def _sample_to_uncert(var_values):
            # (B, C)
            std_values = torch.zeros_like(var_values)
            valid = var_values > 0.
            std_values[valid] = torch.sqrt(var_values[valid])
            # (B, C, N)
            noise = torch.randn(sampling_shape, **factory_kwargs)

            # (B, C, N)
            sampled_logits = (
                    predictive_logit.unsqueeze(-1)
                    + torch.mul(std_values.unsqueeze(-1), noise)
            )
            match activation:
                case 'sigmoid':
                    assert sampled_logits.shape[1] == 1, f'{sampled_logits.shape}'
                    sampled_probs = torch.sigmoid(sampled_logits)
                case 'softmax':
                    assert sampled_logits.shape[1] > 1, f'{sampled_logits.shape}'
                    sampled_probs = torch.softmax(sampled_logits, dim=-1)
                case _:
                    raise NotImplementedError(activation)
            del sampled_logits
            # (B, C, N) -> (B, C)
            sampled_prob = torch.mean(sampled_probs, dim=-1)
            del sampled_probs

            match activation:
                case 'sigmoid':
                    assert sampled_prob.shape[1] == 1
                    h = torch_eval_utils.binary_entropy(sampled_prob)
                    h_norm = torch.div(
                        h,
                        torch.log(torch.tensor(
                            2., **init_kwargs))
                    )
                case 'softmax':
                    assert sampled_prob.shape[1] > 1
                    # (B, C) -> (B,)
                    h = torch_eval_utils.entropy(sampled_prob, dim=1)
                    h_norm = torch.div(
                        h,
                        torch.log(torch.tensor(
                            sampled_prob.shape[1], **init_kwargs))
                    )
                case _:
                    raise NotImplementedError(activation)
            # log_e to log_2
            h_shannon = torch.div(
                h,
                torch.log(torch.tensor(
                    2., **init_kwargs)),
            )
            return h_shannon, h_norm, sampled_prob

        # (B,)
        h_ale, h_ale_norm, p_ale = _sample_to_uncert(var_ale)
        h_epi, h_epi_norm, p_epi = _sample_to_uncert(var_epi)
        h_ent, h_ent_norm, p_ent = _sample_to_uncert(var_ent)

        match activation:
            case 'sigmoid':
                predictive_prob = torch.sigmoid(predictive_logit)
            case 'softmax':
                predictive_prob = torch.softmax(predictive_logit, dim=1)
            case _:
                raise NotImplementedError(activation)

        result = ProbsAndUncertResult(
            pred_prob=predictive_prob,
            pred_logit=predictive_logit,
            p_ale=p_ale,
            p_epi=p_epi,
            p_ent=p_ent,
            h_ale=h_ale,
            h_epi=h_epi,
            h_ent=h_ent,
            h_ale_norm=h_ale_norm,
            h_epi_norm=h_epi_norm,
            h_ent_norm=h_ent_norm,
        )
        return result

    @staticmethod
    def _prob_n_uncert_mc(
            model_output: torch.Tensor,
            activation: Literal['sigmoid', 'softmax'],
    ):
        init_kwargs = dict(
            dtype=model_output.dtype, device=model_output.device)
        # (B, C, M)
        logits = model_output

        # (B, C, M) -> (B, C)
        predictive_logit = torch.mean(logits, dim=-1, keepdim=False)

        match activation:
            case 'sigmoid':
                assert logits.shape[1] == 1
                probs = torch.sigmoid(logits)
                predictive_prob = torch.sigmoid(predictive_logit)
            case 'softmax':
                assert logits.shape[1] > 1
                probs = torch.softmax(logits, dim=2)
                predictive_prob = torch.softmax(predictive_logit, dim=1)
            case _:
                raise NotImplementedError(activation)
        # (B, C) -> (B, C, M)
        p_epi = torch.mean(probs, dim=-1)

        match activation:
            case 'sigmoid':
                assert p_epi.shape[1] == 1
                # (B,)
                h_epi = torch_eval_utils.binary_entropy(p_epi)
                h_ale = torch_eval_utils.binary_entropy_with_logits(
                    logits=predictive_logit, probs=predictive_prob)
                log_2 = torch.log(torch.tensor(2., **init_kwargs))

                h_epi_norm = torch.div(h_epi, log_2)
                h_ale_norm = torch.div(h_epi, log_2)

            case 'softmax':
                assert p_epi.shape[1] > 1
                # (B, )
                h_epi = torch_eval_utils.entropy(p_epi, dim=1)
                h_ale = torch_eval_utils.entropy_with_logits(
                    logits=predictive_logit,
                    probs=predictive_prob,
                    dim=1,
                )

                log_n = torch.log(torch.tensor(
                    p_epi.shape[1], **init_kwargs))
                h_epi_norm = torch.div(h_epi, log_n)
                h_ale_norm = torch.div(h_epi, log_n)

            case _:
                raise NotImplementedError(activation)
        h_epi = torch.div(
            h_epi,
            torch.log(torch.tensor(
                2., **init_kwargs)),
        )
        h_ale = torch.div(
            h_ale,
            torch.log(torch.tensor(
                2., **init_kwargs)),
        )

        result = ProbsAndUncertResult(
            pred_prob=predictive_prob,
            pred_logit=predictive_logit,
            p_ale=predictive_prob,
            p_epi=p_epi,
            h_ale=h_ale,
            h_epi=h_epi,
            h_epi_norm=h_epi_norm,
            h_ale_norm=h_ale_norm,
        )
        return result

    @staticmethod
    def _prob_n_uncert(
            model_output: torch.Tensor,
            activation: Literal['sigmoid', 'softmax'],
    ):
        init_kwargs = dict(
            dtype=model_output.dtype, device=model_output.device)
        # (B, C)
        predictive_logit = model_output

        match activation:
            case 'sigmoid':
                assert predictive_logit.shape[1] == 1
                predictive_prob = torch.sigmoid(predictive_logit)
                h_ale = torch_eval_utils.binary_entropy_with_logits(
                    logits=predictive_logit, probs=predictive_prob)
                h_ale_norm = torch.div(
                    h_ale,
                    torch.log(torch.tensor(
                        2., **init_kwargs)),
                )
            case 'softmax':
                assert predictive_logit.shape[1] > 1
                predictive_prob = torch.softmax(predictive_logit, dim=1)
                h_ale = torch_eval_utils.entropy_with_logits(
                    logits=predictive_logit,
                    probs=predictive_prob,
                    dim=1,
                )
                h_ale_norm = torch.div(
                    h_ale,
                    torch.log(torch.tensor(
                        predictive_logit.shape[1], **init_kwargs)),
                )

            case _:
                raise NotImplementedError(activation)
        h_ale = torch.div(
            h_ale,
            torch.log(torch.tensor(
                2., **init_kwargs)),
        )

        result = ProbsAndUncertResult(
            pred_prob=predictive_prob,
            pred_logit=predictive_logit,
            p_ale=predictive_prob,
            h_ale=h_ale,
            h_ale_norm=h_ale_norm,
        )
        return result

    def _compute_loss(
            self,
            data: Dict,
            batch_id: int,
            batch_size: int,
            elc: EpochLossCollector,
    ) -> Tuple[int, Sequence[torch.Tensor]]:
        distributor = self._xenv.distributor

        feat_a, feat_b, label = distributor.to_device(
            data['feat_a'], data['feat_b'], data['label'])
        n_samples = len(label)

        logits = self._classifier(feat_a, feat_b)

        if self._criterion == 'bce':
            if label.ndim == 1:
                label = label.unsqueeze(1)
            label = label.to(logits.dtype)
            assert label.ndim == logits.ndim
        else:
            assert self._criterion == 'ce'
            assert label.ndim == logits.ndim - 1
        loss_total = 0

        if self._predict_std:
            crit_fun = self._sampling_loss
        else:
            def crit_fun(x, y):
                return self._crit(x, y).mean()

        branch_loss = 1
        if self._rescale_branch_loss and self._lambda_single_modal > 0:
            branch_loss = 1. / 3.

        loss = crit_fun(logits, label)
        loss_total = loss_total + loss * branch_loss
        elc.log('ce', loss)
        del loss
        if self._lambda_single_modal > 0:
            logits_a = self._classifier(feat_a, action='a')
            logits_b = self._classifier(feat_b, action='b')
            loss_a = crit_fun(logits_a, label)
            loss_b = crit_fun(logits_b, label)
            elc.log('ce_a', loss_a)
            elc.log('ce_b', loss_b)
            loss_total = (
                    loss_total
                    + (loss_a * branch_loss * self._lambda_single_modal
                       + loss_b * branch_loss * self._lambda_single_modal)
            )
            del loss_a, loss_b, logits_a, logits_b

        return n_samples, (loss_total,)


    def _avg_sampling_loss(
            self,
            model_output: torch.Tensor,
            label: torch.Tensor,
    ):
        # model_output (B, C * 2, M)
        # label (B, M) for ce or (B, C, M) for bce
        assert model_output.ndim == 3
        M = model_output.shape[-1]
        with torch.no_grad():
            # (B, C, N * M)
            noise = torch.randn(
                len(model_output),
                self._out_channels,
                self._n_softmax_sampling * M,
                device=model_output.device,
                dtype=model_output.dtype,
            )

        # (B, C, M), (B, C, M)
        logit_mean, logit_logstd = model_output.chunk(2, dim=1)
        logit_std = torch.exp(logit_logstd)

        # (B, C, M * N)
        sampled_logit = (
            logit_mean.repeat(1, 1, self._n_softmax_sampling)
            + torch.mul(
                logit_std.repeat(1, 1, self._n_softmax_sampling),
                noise
            )
        )

        # (B, N) for ce or (B, C, N) for bce
        label = label.repeat(
            *([1] * (label.ndim - 1)), self._n_softmax_sampling)
        ce = self._crit(sampled_logit, label)
        # (B, N) -> (B,) for ce or (B, C, N) -> (B, C) for bce
        loss = -torch.log(torch.mean(torch.exp(-ce), dim=-1))
        return loss.mean()


    def _sampling_loss(
            self,
            model_output: torch.Tensor,
            label: torch.Tensor,
    ) -> torch.Tensor:
        # model_output (B, C * 2)
        # label (B) for ce or (B, C) for bce

        # (B, C * 2) -> (B, C * 2, 1)
        model_output = model_output.unsqueeze(-1)
        label = label.unsqueeze(-1)
        return self._avg_sampling_loss(model_output, label)


class BinaryClassificationTraining(BaseTraining, ABC):
    @override
    def __init__(
            self,
            xenv: Environment,
            temp_dir: Path,
            n_epochs: int,
            in_channels_a: int,
            in_channels_b: int,
            classifier_config: TypeConfig,
            optimizer_config: TypeConfig,
            lr_scheduler_config: TypeConfig,
            n_warmup_steps: Optional[int] = None,
            use_param_zd_groups: bool = True,
            use_ema: bool = True,
            use_compiling: bool = False,
            label_smoothing=0.0,
            lambda_single_modal=0,
            rescale_branch_loss=False,
            contrastive_pretrain_dir: Optional[Path] = None,
            contrastive_pretrain_prefix: str = 'latest',
            tqdm_train_mininterval=300,
            accumulate_grad_steps=1,
            n_mc_sampling: int = 0,
            predict_std=False,
            n_softmax_sampling: int = 0,
            criterion='bce',
    ) -> None:
        multi_label = True
        out_channels = 1
        if criterion == 'ce':
            multi_label = False
            out_channels = 2
        else:
            assert criterion == 'bce'

        super().__init__(
            xenv=xenv,
            temp_dir=temp_dir,
            n_epochs=n_epochs,
            in_channels_a=in_channels_a,
            in_channels_b=in_channels_b,
            out_channels=out_channels,
            classifier_config=classifier_config,
            optimizer_config=optimizer_config,
            lr_scheduler_config=lr_scheduler_config,
            n_warmup_steps=n_warmup_steps,
            use_param_zd_groups=use_param_zd_groups,
            use_ema=use_ema,
            use_compiling=use_compiling,
            multi_label=multi_label,
            criterion=criterion,
            label_smoothing=label_smoothing,
            lambda_single_modal=lambda_single_modal,
            rescale_branch_loss=rescale_branch_loss,
            contrastive_pretrain_dir=contrastive_pretrain_dir,
            contrastive_pretrain_prefix=contrastive_pretrain_prefix,
            tqdm_train_mininterval=tqdm_train_mininterval,
            accumulate_grad_steps=accumulate_grad_steps,
            n_mc_sampling=n_mc_sampling,
            predict_std=predict_std,
            n_softmax_sampling=n_softmax_sampling,
        )

    @classmethod
    @torch.no_grad()
    def _infer_a_dataloader(
            cls,
            distributor: DistributorProtocol,
            dataloader: DataLoader,
            classifier: torch.nn.Module,
            n_mc_sampling: int,
            predict_std: bool,
            n_softmax_sampling: int,
            data_collect_keys: Sequence[str],
            desc='Testing',
            activation: Literal['sigmoid', 'softmax'] = 'sigmoid',
    ):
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

        result_collection: Dict[
            str, Union[List, torch.Tensor]
        ] = defaultdict(list)

        for data in iterator:
            feat_a, feat_b = distributor.to_device(
                data['feat_a'], data['feat_b'])
            result_collection['duplicated'].append(data['duplicated'])
            for k in data_collect_keys:
                result_collection[k].append(data[k])

            if n_mc_sampling > 0:
                tri_lfs = []
                for _ in range(n_mc_sampling):
                    logits = classifier(feat_a, feat_b)
                    tri_lfs.append(logits)
                tri_lfs = torch.stack(tri_lfs, dim=-1)
                tri_las, tri_lbs, = [], []
                for _ in range(n_mc_sampling):
                    logits_a = classifier(feat_a, action='a')
                    logits_b = classifier(feat_b, action='b')
                    tri_las.append(logits_a)
                    tri_lbs.append(logits_b)
                tri_las = torch.stack(tri_las, dim=-1)  # (B, C, M)
                tri_lbs = torch.stack(tri_lbs, dim=-1)

                if predict_std:
                    calc_fun = functools.partial(
                        cls._prob_n_uncert_mc_n_pred_std,
                        n_softmax_sampling=n_softmax_sampling,
                        activation=activation,
                    )
                else:
                    calc_fun = functools.partial(
                        cls._prob_n_uncert_mc,
                        activation=activation,
                    )
            else:
                tri_lfs = classifier(feat_a, feat_b)
                tri_las = classifier(feat_a, action='a')
                tri_lbs = classifier(feat_b, action='b')
                calc_fun = functools.partial(
                    cls._prob_n_uncert,
                    activation=activation,
                )

            tri_f_result = calc_fun(
                model_output=tri_lfs.to(torch.float64))
            del tri_lfs

            tri_a_result = calc_fun(
                model_output=tri_las.to(torch.float64))
            tri_b_result = calc_fun(
                model_output=tri_lbs.to(torch.float64))
            del tri_las, tri_lbs

            iterator = zip(
                ['f', 'a', 'b'],
                [tri_f_result, tri_a_result, tri_b_result],
            )

            for tag, result in iterator:
                result: ProbsAndUncertResult
                for field in dataclasses.fields(result):
                    value = getattr(result, field.name)
                    if value is None:
                        continue
                    result_collection[f'{tag}_{field.name}'].append(
                        value.cpu())

        # Remove duplicated samples here
        duplicated_flags: List[torch.Tensor] = result_collection.pop(
            'duplicated')
        take_flags = torch.logical_not(torch.cat(duplicated_flags))
        if not torch.all(take_flags):
            del duplicated_flags
            for k, v in result_collection.items():
                if isinstance(v, torch.Tensor):
                    result_collection[k] = v[take_flags]
                else:
                    assert isinstance(v, list)
                    result_collection[k] = [
                        x for x, take in zip(v, take_flags) if take]

        for k, v in result_collection.items():
            if distributor.is_distributed():
                v = sum(distributor.all_gather_object(v), [])
            if isinstance(v[0], torch.Tensor):
                result_collection[k] = torch.cat(v, dim=0)
            else:
                assert isinstance(v[0], list)
                result_collection[k] = sum(v, [])
        return result_collection

    def test_epoch(
            self, dataloader: DataLoader) -> Dict[str, float]:
        distributor = self._xenv.distributor
        activation: Literal['sigmoid', 'softmax'] = (
            'sigmoid' if self._criterion == 'bce' else 'softmax')
        test_results = self._infer_a_dataloader(
            distributor,
            dataloader,
            self._classifier,
            n_mc_sampling=self._n_mc_sampling,
            predict_std=self._predict_std,
            n_softmax_sampling=self._n_softmax_sampling,
            data_collect_keys=self._test_data_collect_keys,
            desc='Testing',
            activation=activation,
        )

        eval_results = None

        def _sigmoid_aggre_fun(probs):
            # (N, 1) -> (N,)
            assert probs.ndim == 2
            assert probs.shape[1] == 1
            return probs.squeeze(1)

        def _softmax_aggre_fun(probs):
            # (N, C) -> (N,)
            assert probs.ndim == 2
            assert probs.shape[1] == 2
            return probs[:, 1]

        if self._criterion == 'bce':
            prob_aggre_fun = _sigmoid_aggre_fun
        else:
            assert self._criterion == 'ce'
            prob_aggre_fun = _softmax_aggre_fun

        if distributor.is_main_process():
            eval_results = {}
            labels: torch.Tensor = test_results['label']
            branch_tags = ['f', 'a', 'b']
            # h_tags = ['ale', 'epi', 'ent']

            for tag in branch_tags:
                k = f'{tag}_pred_prob'
                if k not in test_results:
                    continue
                # (N, C) or (N,)
                pred_probs: torch.Tensor = prob_aggre_fun(
                    test_results[k])
                for k, v in _calc_binary_prob_metrics(
                        preds=pred_probs, target=labels).items():
                    eval_results[f'{tag}_{k}'] = v

            for k, v in eval_results.items():
                if isinstance(v, torch.Tensor):
                    eval_results[k] = v.item()

        if distributor.is_distributed():
            eval_results = distributor.broadcast_object(eval_results)

        return eval_results

class SAIMIBinaryClassificationTraining(BinaryClassificationTraining):
    @override
    def __init__(
            self,
            xenv: Environment,
            temp_dir: Path,
            n_epochs: int,
            in_channels_a: int,
            in_channels_b: int,
            classifier_config: TypeConfig,
            optimizer_config: TypeConfig,
            lr_scheduler_config: TypeConfig,
            n_warmup_steps: Optional[int] = None,
            use_param_zd_groups: bool = True,
            use_ema: bool = True,
            use_compiling: bool = False,
            label_smoothing=0.0,
            lambda_single_modal=0,
            rescale_branch_loss=False,
            contrastive_pretrain_dir: Optional[Path] = None,
            contrastive_pretrain_prefix: str = 'latest',
            tqdm_train_mininterval=300,
            accumulate_grad_steps=1,
            n_mc_sampling: int = 0,
            predict_std=False,
            n_softmax_sampling: int = 0,
            criterion='bce',
    ) -> None:
        super().__init__(
            xenv=xenv,
            temp_dir=temp_dir,
            n_epochs=n_epochs,
            in_channels_a=in_channels_a,
            in_channels_b=in_channels_b,
            classifier_config=classifier_config,
            optimizer_config=optimizer_config,
            lr_scheduler_config=lr_scheduler_config,
            n_warmup_steps=n_warmup_steps,
            use_param_zd_groups=use_param_zd_groups,
            use_ema=use_ema,
            use_compiling=use_compiling,
            label_smoothing=label_smoothing,
            lambda_single_modal=lambda_single_modal,
            rescale_branch_loss=rescale_branch_loss,
            contrastive_pretrain_dir=contrastive_pretrain_dir,
            contrastive_pretrain_prefix=contrastive_pretrain_prefix,
            tqdm_train_mininterval=tqdm_train_mininterval,
            accumulate_grad_steps=accumulate_grad_steps,
            n_mc_sampling=n_mc_sampling,
            predict_std=predict_std,
            n_softmax_sampling=n_softmax_sampling,
            criterion=criterion,
        )

        self._test_data_collect_keys = [
            'study_num',
            'label',
            'ct_label',
            'patient_label',
        ]


class NLSTBinaryClassificationTraining(BinaryClassificationTraining):
    @override
    def __init__(
            self,
            xenv: Environment,
            temp_dir: Path,
            n_epochs: int,
            in_channels_a: int,
            in_channels_b: int,
            classifier_config: TypeConfig,
            optimizer_config: TypeConfig,
            lr_scheduler_config: TypeConfig,
            n_warmup_steps: Optional[int] = None,
            use_param_zd_groups: bool = True,
            use_ema: bool = True,
            use_compiling: bool = False,
            label_smoothing=0.0,
            lambda_single_modal=0,
            rescale_branch_loss=False,
            contrastive_pretrain_dir: Optional[Path] = None,
            contrastive_pretrain_prefix: str = 'latest',
            tqdm_train_mininterval=300,
            accumulate_grad_steps=1,
            n_mc_sampling: int = 0,
            predict_std=False,
            n_softmax_sampling: int = 0,
            criterion='bce',
    ) -> None:
        super().__init__(
            xenv=xenv,
            temp_dir=temp_dir,
            n_epochs=n_epochs,
            in_channels_a=in_channels_a,
            in_channels_b=in_channels_b,
            classifier_config=classifier_config,
            optimizer_config=optimizer_config,
            lr_scheduler_config=lr_scheduler_config,
            n_warmup_steps=n_warmup_steps,
            use_param_zd_groups=use_param_zd_groups,
            use_ema=use_ema,
            use_compiling=use_compiling,
            label_smoothing=label_smoothing,
            lambda_single_modal=lambda_single_modal,
            rescale_branch_loss=rescale_branch_loss,
            contrastive_pretrain_dir=contrastive_pretrain_dir,
            contrastive_pretrain_prefix=contrastive_pretrain_prefix,
            tqdm_train_mininterval=tqdm_train_mininterval,
            accumulate_grad_steps=accumulate_grad_steps,
            n_mc_sampling=n_mc_sampling,
            predict_std=predict_std,
            n_softmax_sampling=n_softmax_sampling,
            criterion=criterion,
        )

        self._test_data_collect_keys = [
            'patient_id',
            'study_id',
            'series_id',
            'label',
        ]

class BaseTest(BaseTestModel,  ABC):
    @override
    def __init__(
            self,
            xenv: Environment,
            temp_dir: Path,
            in_channels_a: int,
            in_channels_b: int,
            out_channels: int,
            classifier_config: TypeConfig,
            use_compiling: bool = False,
            multi_label=False,
            criterion: Literal['bce', 'ce'] = 'bce',
            predict_std=False,
            n_softmax_sampling: int = 0,  # 100 at least
            n_mc_sampling: int = 0,
    ) -> None:
        super().__init__(
            xenv=xenv,
            temp_dir=temp_dir,
        )
        distributor = self._xenv.distributor
        if distributor.is_main_process():
            _logger.info(f'Using device: {distributor.device}')
        distributor = self._xenv.distributor
        if predict_std:
            assert n_softmax_sampling > 0, n_softmax_sampling
            assert n_mc_sampling > 0, n_mc_sampling
            _logger.info(
                f'Using softmax_sampling: {n_softmax_sampling}')

        self._predict_std = predict_std
        self._n_softmax_sampling = n_softmax_sampling
        self._n_mc_sampling = n_mc_sampling
        self._criterion = criterion

        if self._criterion == 'ce':
            assert not multi_label

        self._in_channels_a = in_channels_a
        self._in_channels_b = in_channels_b
        self._out_channels = out_channels
        self._multi_label = multi_label

        with distributor.init_model():
            classifier = _get_classifier(
                in_channels_a=self._in_channels_a,
                in_channels_b=self._in_channels_b,
                out_channels=self._out_channels,
                classifier_config=classifier_config,
                predict_std=predict_std,
            )

        if distributor.is_main_process():
            n_train, n_fixed, n_total = torch_utils.count_parameters(
                classifier)
            _logger.info(
                f'Model {classifier.__class__.__name__} has '
                f'{n_train} trainable, {n_fixed} fixed, '
                f'and {n_total} total parameters.')
            _logger.info(f"\n{classifier}")

        if self._n_mc_sampling > 0:
            assert classifier.using_mc_dropout
        if classifier.using_mc_dropout:
            assert self._n_mc_sampling > 0
        classifier.eval()
        classifier.requires_grad_(False)
        classifier = distributor.compile(
            classifier, enabled=use_compiling)
        self._classifier = classifier
        del classifier
        self._register_product(
            'classifier', self._classifier)

    def switch_mode(self, train=True) -> None:
        self._classifier.train(train)

    def validate_init(self) -> None:
        pass


class BinaryClassificationTest(BaseTest, ABC):
    @override
    def __init__(
            self,
            xenv: Environment,
            temp_dir: Path,
            in_channels_a: int,
            in_channels_b: int,
            classifier_config: TypeConfig,
            use_compiling: bool = False,
            predict_std=False,
            n_softmax_sampling: int = 0,  # 100 at least
            n_mc_sampling: int = 0,
            criterion='bce',
            n_workers: int = 8,
    ) -> None:
        multi_label = True
        out_channels = 1
        if criterion == 'ce':
            multi_label = False
            out_channels = 2
        else:
            assert criterion == 'bce'
        super().__init__(
            xenv=xenv,
            temp_dir=temp_dir,
            in_channels_a=in_channels_a,
            in_channels_b=in_channels_b,
            out_channels=out_channels,
            classifier_config=classifier_config,
            use_compiling=use_compiling,
            multi_label=multi_label,
            criterion=criterion,
            predict_std=predict_std,
            n_softmax_sampling=n_softmax_sampling,
            n_mc_sampling=n_mc_sampling,
        )

        self._data_collect_keys = ['label']
        self._info_tags = [
            'a_h_ale_norm',
            'a_h_epi_norm',
            'a_h_ent_norm',
            'b_h_ale_norm',
            'b_h_epi_norm',
            'b_h_ent_norm',
            'f_h_ale_norm',
            'f_h_epi_norm',
            'f_h_ent_norm',
        ]
        self._n_workers = min(n_workers, self._xenv.n_workers)
        os.environ['NUMEXPR_MAX_THREADS'] = str(self._n_workers)

    @torch.no_grad()
    def test_and_save(
            self,
            save_dir: Path,
            datamodule: Optional[DataModuleProtocol] = None,
    ) -> None:
        assert datamodule is not None
        assert datamodule.test_dataloader is not None
        assert datamodule.validation_dataloader is not None
        output_dir = save_dir / f'results'
        output_dir.mkdir(parents=False, exist_ok=True)
        split_fold = self._xenv.split_fold

        distributor = self._xenv.distributor
        activation: Literal['sigmoid', 'softmax'] = (
            'sigmoid' if self._criterion == 'bce' else 'softmax')

        def _sigmoid_prob_aggre_fun(probs):
            # (N, 1) -> (N,)
            assert probs.ndim == 2
            assert probs.shape[1] == 1
            return probs.squeeze(1)

        def _softmax_prob_aggre_fun(probs):
            # (N, C) -> (N,)
            assert probs.ndim == 2
            assert probs.shape[1] == 2
            return probs[:, 1]

        def _bce_h_aggre_fun(hs):
            assert hs.ndim == 2, f'{hs.shape}'
            return hs.squeeze(1)

        def _ce_h_aggre_func(hs):
            assert hs.ndim == 1, f'{hs.shape}'
            return hs

        if self._criterion == 'bce':
            prob_aggre_fun = _sigmoid_prob_aggre_fun
            h_aggre_fun = _bce_h_aggre_fun
        else:
            assert self._criterion == 'ce'
            prob_aggre_fun = _softmax_prob_aggre_fun
            h_aggre_fun = _ce_h_aggre_func

        infer_func = functools.partial(
            BinaryClassificationTraining._infer_a_dataloader,
            distributor=distributor,
            classifier=self._classifier,
            n_mc_sampling=self._n_mc_sampling,
            predict_std=self._predict_std,
            n_softmax_sampling=self._n_softmax_sampling,
            data_collect_keys=self._data_collect_keys,
            activation=activation,
        )

        val_results: Dict[str, Union[List, torch.Tensor]] = infer_func(
            dataloader=datamodule.validation_dataloader,
            desc='Validating',
        )
        test_results: Dict[str, Union[List, torch.Tensor]] = infer_func(
            dataloader=datamodule.test_dataloader,
            desc='Testing',
        )

        prob_tags = [
            'a',
            'b',
            'f',
        ]

        h_tags = [
            'ale',
            'epi',
            'ent',
        ]

        if distributor.is_main_process():
            val_labels: torch.Tensor = val_results['label']
            test_labels: torch.Tensor = test_results['label']
            for prob_tag in prob_tags:
                k = f'{prob_tag}_pred_prob'
                if k not in val_results:
                    assert k not in test_results, \
                        f'{k} in {test_results.keys()}'
                    continue
                assert k in test_results, \
                    f'{k} not in {test_results.keys()}'
                val_probs: torch.Tensor = prob_aggre_fun(
                    val_results[k])
                _calc_scores_all_thresholds(
                    val_probs,
                    val_labels,
                    n_workers=self._n_workers,
                    progress_bar=True,
                ).write_excel(
                    output_dir / f'val_{prob_tag}_th_f{split_fold}.xlsx')

                test_probs: torch.Tensor = prob_aggre_fun(
                    test_results[k])
                del k

                test_uncert_confidences = {}
                val_uncert_confidences = {}
                for h_tag in h_tags:
                    k = f'{prob_tag}_h_{h_tag}_norm'
                    if k not in val_results:
                        assert k not in test_results
                        continue
                    if k not in test_results:
                        assert k not in val_results
                        continue
                    hs = h_aggre_fun(test_results[k])
                    test_uncert_confidences[f'{h_tag}_confs'] = 1 - hs
                    hs = h_aggre_fun(val_results[k])
                    val_uncert_confidences[f'{h_tag}_confs'] = 1 - hs
                    del hs, k

                self._collect_results_to_df(
                    test_probs,
                    test_labels,
                    test_results,
                    self._info_tags,
                    **test_uncert_confidences,
                ).write_excel(
                    output_dir / f'test_{prob_tag}_f{split_fold}.xlsx')
                self._collect_results_to_df(
                    val_probs,
                    val_labels,
                    val_results,
                    self._info_tags,
                    **val_uncert_confidences,
                ).write_excel(
                    output_dir / f'val_{prob_tag}_f{split_fold}.xlsx')

                continue

    @staticmethod
    def _collect_results_to_df(
            pred_probs,
            labels,
            results: Dict[
                str, Union[torch.Tensor, Sequence]],
            info_tags: Sequence[str],
            ale_confs: Optional[Union[torch.Tensor, Sequence]] = None,
            epi_confs: Optional[Union[torch.Tensor, Sequence]] = None,
            ent_confs: Optional[Union[torch.Tensor, Sequence]] = None,
    ):
        df_data = {
            'pred_prob': pred_probs,
            'label': labels,
        }
        if ale_confs is not None:
            df_data['ale_conf'] = ale_confs
        if epi_confs is not None:
            df_data['epi_conf'] = epi_confs
        if ent_confs is not None:
            df_data['ent_conf'] = ent_confs
        for info_tag in info_tags:
            if info_tag not in results:
                continue
            df_data[info_tag] = results[info_tag]

        df_data = {
            k: v.cpu().numpy() if isinstance(v, torch.Tensor) else v
            for k, v in df_data.items()
        }
        return pl.DataFrame(df_data)


class SAIMIBinaryClassificationTest(BinaryClassificationTest):

    @override
    def __init__(
            self,
            xenv: Environment,
            temp_dir: Path,
            in_channels_a: int,
            in_channels_b: int,
            classifier_config: TypeConfig,
            use_compiling: bool = False,
            predict_std=False,
            n_softmax_sampling: int = 0,  # 100 at least
            n_mc_sampling: int = 0,
            criterion='bce',
            n_workers: int = 8,
    ) -> None:
        super().__init__(
            xenv=xenv,
            temp_dir=temp_dir,
            in_channels_a=in_channels_a,
            in_channels_b=in_channels_b,
            classifier_config=classifier_config,
            use_compiling=use_compiling,
            predict_std=predict_std,
            n_softmax_sampling=n_softmax_sampling,
            n_mc_sampling=n_mc_sampling,
            criterion=criterion,
            n_workers=n_workers,
        )

        self._data_collect_keys = [
            'study_num',
            'label',
            'ct_label',
            'patient_label',
        ]
        self._info_tags = [
            'study_num', 'ct_label', 'patient_label']


class NLSTBinaryClassificationTest(BinaryClassificationTest):
    @override
    def __init__(
            self,
            xenv: Environment,
            temp_dir: Path,
            in_channels_a: int,
            in_channels_b: int,
            classifier_config: TypeConfig,
            use_compiling: bool = False,
            predict_std=False,
            n_softmax_sampling: int = 0,  # 100 at least
            n_mc_sampling: int = 0,
            criterion='bce',
            n_workers: int = 8,
    ) -> None:
        super().__init__(
            xenv=xenv,
            temp_dir=temp_dir,
            in_channels_a=in_channels_a,
            in_channels_b=in_channels_b,
            classifier_config=classifier_config,
            use_compiling=use_compiling,
            predict_std=predict_std,
            n_softmax_sampling=n_softmax_sampling,
            n_mc_sampling=n_mc_sampling,
            criterion=criterion,
            n_workers=n_workers,
        )

        self._data_collect_keys = [
            'patient_id',
            'study_id',
            'series_id',
            'label',
        ]
        self._info_tags = [
            'patient_id',
            'study_id',
            'series_id',
            'label',
        ]



def _calc_binary_prob_metrics(
        preds: torch.Tensor, target: torch.Tensor):
    auroc = binary_auroc(preds, target)
    ap = binary_average_precision(preds, target)
    return {
        'auroc': auroc,
        'ap': ap,
    }


@dataclass
class ProbsAndUncertResult:
    pred_prob: torch.Tensor
    pred_logit: torch.Tensor

    p_ale: Optional[torch.Tensor] = None
    p_epi: Optional[torch.Tensor] = None
    p_ent: Optional[torch.Tensor] = None
    h_ale: Optional[torch.Tensor] = None
    h_epi: Optional[torch.Tensor] = None
    h_ent: Optional[torch.Tensor] = None
    h_ale_norm: Optional[torch.Tensor] = None
    h_epi_norm: Optional[torch.Tensor] = None
    h_ent_norm: Optional[torch.Tensor] = None