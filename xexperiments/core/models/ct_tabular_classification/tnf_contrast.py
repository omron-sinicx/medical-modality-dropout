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
from torch.utils.data import DataLoader
from abc import ABC, abstractmethod
import numpy.typing as npt
from collections import defaultdict
import functools
from einops import rearrange

from xmodules.utils.typing import TypeConfig
from xmodules.utils import torch_utils
from xmodules.utils.typing import TypeNPDTypeFloat
from xmodules.environment import Environment
from xmodules.tqdm import tqdm

from ..base_model import BaseTrainingModel, BaseTestModel
from ...networks.loss.contrastive_loss import ContrastiveLoss, MemoryBank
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
) -> torch.nn.Module:
    from .modules.tnf_transformer import TNF
    classifier_name = classifier_config.pop('name')
    if classifier_name == 'tnf':
        classifier = TNF(
            in_channels_a=in_channels_a,
            in_channels_b=in_channels_b,
            out_channels=1,
            **classifier_config,
            learnable_empty_token=True,
        )
        classifier.to_contrastive(out_channels)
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
            classifier_config: TypeConfig,
            optimizer_config: TypeConfig,
            lr_scheduler_config: TypeConfig,
            out_channels: int = 128,
            n_warmup_steps: Optional[int] = None,
            use_param_zd_groups: bool = True,
            use_compiling: bool = False,
            memory_size: int = 65536,
            use_fusion_representation = True,
            criterion: Literal['bce', 'ce'] = 'ce',
            supervised: bool = False,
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

        distributor = self._xenv.distributor
        self._use_ema = True
        self._criterion = criterion

        self._in_channels_a = in_channels_a
        self._in_channels_b = in_channels_b
        self._out_channels = out_channels
        self._use_compiling = use_compiling
        self._supervised = supervised
        self._use_fusion_representation = use_fusion_representation

        with distributor.init_model():
            classifier = _get_classifier(
                in_channels_a=self._in_channels_a,
                in_channels_b=self._in_channels_b,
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
        del classifier, g_optimizer, g_scheduler, g_warmupper
        self._register_product('classifier', self._classifier)

        with distributor.init_model():
            crit = ContrastiveLoss(criterion=criterion)
            crit, ce_optimizer, ce_scheduler, ce_warmupper = (
                self._get_optimization_components(
                    model=crit,
                    optimizer_config=optimizer_config,
                    lr_scheduler_config=lr_scheduler_config,
                    use_compiling=False,
                    n_warmup_steps=n_warmup_steps,
                    use_param_zd_groups=use_param_zd_groups,
                )
            )
        self._models += [crit]
        self._optimizers += [ce_optimizer]
        self._schedulers += [ce_scheduler]
        self._warmuppers += [ce_warmupper]
        self._crit = crit
        del crit, ce_optimizer, ce_scheduler, ce_warmupper

        if self._use_ema:
            with distributor.init_model():
                self._classifier_ema = LitEma(
                    distributor.unwrap_model(self._classifier))

        self._test_data_collect_keys = [
            'label',
        ]

        if distributor.is_distributed():
            memory_size = memory_size // distributor.world_size
        m_bank = MemoryBank(memory_size, out_channels)
        m_bank = distributor.to_device(m_bank)
        self._memory_bank = m_bank

        if distributor.is_distributed():
            self._memory_agg = self._memory_ddp_agg
        else:
            self._memory_agg = self._memory_dummy_agg

    def _memory_ddp_agg(
            self, memory: torch.Tensor) -> torch.Tensor:
        memory = self._xenv.distributor.all_gather(memory)
        memory = rearrange(
            memory, 'r b ... -> (r b) ...')
        return memory

    def _memory_dummy_agg(self, memory: torch.Tensor) -> torch.Tensor:
        return memory

    def _memory_agg(self, memory: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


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

    def save_checkpoint(self, save_dir: Path, prefix='latest') -> None:
        super().save_checkpoint(save_dir, prefix)
        rank = self._xenv.distributor.global_rank
        memory_bank_save_path = save_dir / f'{prefix}_memory_bank_r{rank}.pt'
        torch.save(self._memory_bank.state_dict(), memory_bank_save_path)

    def load_checkpoint(self, load_dir: Path, prefix='latest') -> None:
        super().load_checkpoint(load_dir, prefix)
        rank = self._xenv.distributor.global_rank
        memory_bank_load_path = load_dir / f'{prefix}_memory_bank_r{rank}.pt'
        self._memory_bank.load_state_dict(
            torch.load(memory_bank_load_path, weights_only=True))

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

        self._classifier.eval()
        with self._ema_scope(), torch.no_grad():
            logits_a_ema = self._classifier(feat_a, action='a')
            logits_b_ema = self._classifier(feat_b, action='b')

            logits = [logits_a_ema, logits_b_ema]
            if self._use_fusion_representation:
                logits_f_ema = self._classifier(feat_a, feat_b)
                logits.append(logits_f_ema)
            memory = self._memory_bank(torch.cat(logits, dim=0))
            del logits
            memory = self._memory_agg(memory)
        self._classifier.train()

        if self._supervised:
            loss_calc_fun = functools.partial(
                self._crit,
                label=label,
            )
        else:
            loss_calc_fun = self._crit

        logits_a = self._classifier(feat_a, action='a')
        logits_b = self._classifier(feat_b, action='b')

        self._crit.requires_grad_(False)
        self._crit.eval()

        loss_ab = loss_calc_fun(
            query=logits_a, key=logits_b_ema, memory_key=memory)
        loss_ba = loss_calc_fun(
            query=logits_b, key=logits_a_ema, memory_key=memory)
        elc.log('ce_ab', loss_ab)
        elc.log('ce_ba', loss_ba)
        losses = [loss_ab, loss_ba]
        del loss_ab, loss_ba
        if self._use_fusion_representation:
            logits_f = self._classifier(feat_a, feat_b)

            loss_af = loss_calc_fun(
                query=logits_a, key=logits_f_ema, memory_key=memory)
            loss_bf = loss_calc_fun(
                query=logits_b, key=logits_f_ema, memory_key=memory)
            loss_fa = loss_calc_fun(
                query=logits_f, key=logits_a_ema, memory_key=memory)
            loss_fb = loss_calc_fun(
                query=logits_f, key=logits_b_ema, memory_key=memory)

            elc.log('ce_af', loss_af)
            elc.log('ce_bf', loss_bf)
            elc.log('ce_fa', loss_fa)
            elc.log('ce_fb', loss_fb)
            losses += [loss_af, loss_bf, loss_fa, loss_fb]
            del loss_af, loss_bf, loss_fa, loss_fb
        loss = sum(losses)
        elc.log('ce_avg', loss / len(losses))
        elc.log('ce_scale', torch.exp(self._crit.log_scale))
        elc.log('ce_bias', self._crit.bias)
        del losses

        logits_a = logits_a.detach()
        logits_b = logits_b.detach()

        self._crit.requires_grad_(True)
        self._crit.train()
        loss_ab = loss_calc_fun(
            query=logits_a, key=logits_b_ema, memory_key=memory)
        loss_ba = loss_calc_fun(
            query=logits_b, key=logits_a_ema, memory_key=memory)
        ce_losses = [loss_ab, loss_ba]
        if self._use_fusion_representation:
            logits_f = logits_f.detach()
            loss_af = loss_calc_fun(
                query=logits_a, key=logits_f_ema, memory_key=memory)
            loss_bf = loss_calc_fun(
                query=logits_b, key=logits_f_ema, memory_key=memory)
            loss_fa = loss_calc_fun(
                query=logits_f, key=logits_a_ema, memory_key=memory)
            loss_fb = loss_calc_fun(
                query=logits_f, key=logits_b_ema, memory_key=memory)
            ce_losses += [loss_af, loss_bf, loss_fa, loss_fb]
        ce_loss = sum(ce_losses)

        return n_samples, (loss, ce_loss)

    def test_epoch(
            self, dataloader: DataLoader) -> Dict[str, float]:
        distributor = self._xenv.distributor
        if distributor.is_main_process():
            iterator = tqdm(
                dataloader,
                desc='Testing',
                mininterval=30,
                maxinterval=60,
                total=(n_iter := len(dataloader)),
            )
        else:
            iterator = dataloader

        memory = self._memory_bank()
        memory = self._memory_agg(memory)

        total_samples = torch.tensor(
            0., device=distributor.device, dtype=torch.float64)
        dataset_losses: Dict[
            str, Union[torch.Tensor, float]] = defaultdict(
            lambda: torch.tensor(
                0., device=distributor.device, dtype=torch.float64
            )
        )
        with self._ema_scope():
            for data in iterator:
                feat_a, feat_b, label = distributor.to_device(
                    data['feat_a'], data['feat_b'], data['label'])
                duplicated = distributor.to_device(data['duplicated'])
                if torch.any(duplicated):
                    take = torch.logical_not(duplicated)
                    feat_a = feat_a[take]
                    feat_b = feat_b[take]
                    label = label[take]
                    del take
                del duplicated

                n_samples = len(label)
                if self._supervised:
                    loss_calc_fun = functools.partial(
                        self._crit,
                        label=label,
                    )
                else:
                    loss_calc_fun = self._crit

                logits_a = self._classifier(feat_a, action='a')
                logits_b = self._classifier(feat_b, action='b')


                loss_ab = loss_calc_fun(
                    query=logits_a, key=logits_b, memory_key=memory)
                loss_ba = loss_calc_fun(
                    query=logits_b, key=logits_a, memory_key=memory)

                losses = [loss_ab, loss_ba]

                if self._use_fusion_representation:
                    logits_f = self._classifier(feat_a, feat_b)

                    loss_af = loss_calc_fun(
                        query=logits_a, key=logits_f, memory_key=memory)
                    loss_bf = loss_calc_fun(
                        query=logits_b, key=logits_f, memory_key=memory)
                    loss_fa = loss_calc_fun(
                        query=logits_f, key=logits_a, memory_key=memory)
                    loss_fb = loss_calc_fun(
                        query=logits_f, key=logits_b, memory_key=memory)
                    losses += [loss_af, loss_bf, loss_fa, loss_fb]
                weight = 1. / len(losses)
                loss_avg = sum(loss * weight for loss in losses)
                del losses

                # Running average
                total_samples_next = total_samples + n_samples
                weight0 = total_samples / total_samples_next
                weight1 = n_samples / total_samples_next
                tags = ['ce_avg', 'ce_ab', 'ce_ba']
                losses = [loss_avg, loss_ab, loss_ba]
                if self._use_fusion_representation:
                    tags += ['ce_af', 'ce_bf', 'ce_fa', 'ce_fb']
                    losses += [loss_af, loss_bf, loss_fa, loss_fb]
                #
                # tags = [
                #     'ce_avg', 'ce_ab', 'ce_af', 'ce_ba',
                #     'ce_bf', 'ce_fa', 'ce_fb',
                # ]
                # losses = [
                #     loss_avg, loss_ab, loss_af, loss_ba,
                #     loss_bf, loss_fa, loss_fb,
                # ]
                for tag, loss in zip(tags, losses):
                    dataset_losses[tag] = (
                        weight0 * dataset_losses[tag]
                        + weight1 * loss
                    )
                total_samples = total_samples_next

        if distributor.is_distributed():
            # (r, )
            total_samples = distributor.all_gather(total_samples)
            # (r, )
            weights = torch.div(total_samples, torch.sum(total_samples))
            for k in dataset_losses:
                loss = distributor.all_gather(dataset_losses[k])
                loss = torch.sum(torch.mul(loss, weights))
                dataset_losses[k] = loss

        for k, v in dataset_losses.items():
            dataset_losses[k] = v.item()

        return dataset_losses


class SAIMITraining(BaseTraining):
    def test_epoch(
            self, dataloader: DataLoader) -> Dict[str, float]:
        raise NotImplementedError('Deprecated.')
        distributor = self._xenv.distributor
        if distributor.is_main_process():
            iterator = tqdm(
                dataloader,
                desc='Testing',
                mininterval=30,
                maxinterval=60,
                total=(n_iter := len(dataloader)),
            )
        else:
            iterator = dataloader

        d_logits_a = []
        d_logits_b = []
        d_logits_f = []
        d_labels = []
        with self._ema_scope():

            for data in iterator:
                feat_a, feat_b, label = distributor.to_device(
                    data['feat_a'], data['feat_b'], data['label'])
                duplicated = distributor.to_device(data['duplicated'])
                if torch.any(duplicated):
                    take = torch.logical_not(duplicated)
                    feat_a = feat_a[take]
                    feat_b = feat_b[take]
                    label = label[take]
                    del take
                del duplicated

                logits_a = self._classifier(feat_a, action='a')
                logits_b = self._classifier(feat_b, action='b')
                d_logits_a.append(logits_a.cpu())
                d_logits_b.append(logits_b.cpu())
                d_labels.append(label.cpu())
                if self._use_fusion_representation:
                    logits_f = self._classifier(feat_a, feat_b)
                    d_logits_f.append(logits_f.cpu())

        if distributor.is_distributed():
            d_logits_a = sum(
                distributor.all_gather_object(d_logits_a), [])
            d_logits_b = sum(
                distributor.all_gather_object(d_logits_b), [])
            d_labels = sum(
                distributor.all_gather_object(d_labels), [])
            if self._use_fusion_representation:
                d_logits_f = sum(
                    distributor.all_gather_object(d_logits_f), [])
        d_logits_a = torch.cat(d_logits_a, dim=0)
        d_logits_b = torch.cat(d_logits_b, dim=0)
        d_labels = torch.cat(d_labels, dim=0)
        if self._use_fusion_representation:
            d_logits_f = torch.cat(d_logits_f, dim=0)

        memory = self._memory_bank()
        memory = self._memory_agg(memory).cpu()

        loss_ab = None
        loss_af = None
        loss_ba = None
        loss_bf = None
        loss_fa = None
        loss_fb = None

        if self._supervised:
            loss_calc_fun = functools.partial(
                self._crit,
                label=d_labels,
            )
        else:
            loss_calc_fun = self._crit

        if distributor.is_main_process():
            loss_ab = loss_calc_fun(
                query=d_logits_a, key=d_logits_b, memory_key=memory)
            loss_ba = loss_calc_fun(
                query=d_logits_b, key=d_logits_a, memory_key=memory)
            if self._use_fusion_representation:
                loss_af = loss_calc_fun(
                    query=d_logits_a, key=d_logits_f, memory_key=memory)
                loss_bf = loss_calc_fun(
                    query=d_logits_b, key=d_logits_f, memory_key=memory)
                loss_fa = loss_calc_fun(
                    query=d_logits_f, key=d_logits_a, memory_key=memory)
                loss_fb = loss_calc_fun(
                    query=d_logits_f, key=d_logits_b, memory_key=memory)
        if distributor.is_distributed():
            loss_ab = distributor.broadcast_object(loss_ab)
            loss_ba = distributor.broadcast_object(loss_ba)
            if self._use_fusion_representation:
                loss_af = distributor.broadcast_object(loss_af)
                loss_bf = distributor.broadcast_object(loss_bf)
                loss_fa = distributor.broadcast_object(loss_fa)
                loss_fb = distributor.broadcast_object(loss_fb)

        losses = [loss_ab, loss_ba]
        if self._use_fusion_representation:
            losses += [loss_af, loss_bf, loss_fa, loss_fb]
        weight = 1. / len(losses)
        loss_avg = sum(loss * weight for loss in losses)

        tags = ['ce_avg', 'ce_ab', 'ce_ba']
        losses = [loss_avg, loss_ab, loss_ba]
        if self._use_fusion_representation:
            tags += ['ce_af', 'ce_bf', 'ce_fa', 'ce_fb']
            losses += [loss_af, loss_bf, loss_fa, loss_fb]
        # tags = [
        #     'ce_avg', 'ce_ab', 'ce_af', 'ce_ba',
        #     'ce_bf', 'ce_fa', 'ce_fb',
        # ]
        # losses = [
        #     loss_avg, loss_ab, loss_af, loss_ba,
        #     loss_bf, loss_fa, loss_fb,
        # ]
        res = {}
        for tag, loss in zip(tags, losses):
            res[tag] = loss.item()
        return res

class DefaultTraining(BaseTraining):
    pass


class NLSTTraining(BaseTraining):
    def test_epoch(
            self, dataloader: DataLoader) -> Dict[str, float]:
        distributor = self._xenv.distributor
        if distributor.is_main_process():
            iterator = tqdm(
                dataloader,
                desc='Testing',
                mininterval=30,
                maxinterval=60,
                total=(n_iter := len(dataloader)),
            )
        else:
            iterator = dataloader

        d_logits_a = []
        d_logits_b = []
        d_logits_f = []
        d_labels = []
        with self._ema_scope():

            for data in iterator:
                feat_a, feat_b, label = distributor.to_device(
                    data['feat_a'], data['feat_b'], data['label'])
                duplicated = distributor.to_device(data['duplicated'])
                if torch.any(duplicated):
                    take = torch.logical_not(duplicated)
                    feat_a = feat_a[take]
                    feat_b = feat_b[take]
                    label = label[take]
                    del take
                del duplicated

                logits_a = self._classifier(feat_a, action='a')
                logits_b = self._classifier(feat_b, action='b')
                d_logits_a.append(logits_a.cpu())
                d_logits_b.append(logits_b.cpu())
                d_labels.append(label.cpu())
                if self._use_fusion_representation:
                    logits_f = self._classifier(feat_a, feat_b)
                    d_logits_f.append(logits_f.cpu())

        if distributor.is_distributed():
            d_logits_a = sum(
                distributor.all_gather_object(d_logits_a), [])
            d_logits_b = sum(
                distributor.all_gather_object(d_logits_b), [])
            d_labels = sum(
                distributor.all_gather_object(d_labels), [])
            if self._use_fusion_representation:
                d_logits_f = sum(
                    distributor.all_gather_object(d_logits_f), [])

        d_logits_a = torch.cat(d_logits_a, dim=0)
        d_logits_b = torch.cat(d_logits_b, dim=0)
        d_labels = torch.cat(d_labels, dim=0)
        if self._use_fusion_representation:
            d_logits_f = torch.cat(d_logits_f, dim=0)

        # memory = self._memory_bank()
        # memory = self._memory_agg(memory).cpu()

        loss_ab = None
        loss_af = None
        loss_ba = None
        loss_bf = None
        loss_fa = None
        loss_fb = None

        if self._supervised:
            loss_calc_fun = functools.partial(
                self._crit,
                label=d_labels,
            )
        else:
            loss_calc_fun = self._crit

        if distributor.is_main_process():
            loss_ab = loss_calc_fun(
                query=d_logits_a, key=d_logits_b)
            loss_ba = loss_calc_fun(
                query=d_logits_b, key=d_logits_a)
            if self._use_fusion_representation:
                loss_af = loss_calc_fun(
                    query=d_logits_a, key=d_logits_f)
                loss_bf = loss_calc_fun(
                    query=d_logits_b, key=d_logits_f)
                loss_fa = loss_calc_fun(
                    query=d_logits_f, key=d_logits_a)
                loss_fb = loss_calc_fun(
                    query=d_logits_f, key=d_logits_b)
        if distributor.is_distributed():
            loss_ab = distributor.broadcast_object(loss_ab)
            loss_ba = distributor.broadcast_object(loss_ba)
            if self._use_fusion_representation:
                loss_af = distributor.broadcast_object(loss_af)
                loss_bf = distributor.broadcast_object(loss_bf)
                loss_fa = distributor.broadcast_object(loss_fa)
                loss_fb = distributor.broadcast_object(loss_fb)

        losses = [loss_ab, loss_ba]
        if self._use_fusion_representation:
            losses += [loss_af, loss_bf, loss_fa, loss_fb]
        weight = 1. / len(losses)
        loss_avg = sum(loss * weight for loss in losses)

        tags = ['ce_avg', 'ce_ab', 'ce_ba']
        losses = [loss_avg, loss_ab, loss_ba]
        if self._use_fusion_representation:
            tags += ['ce_af', 'ce_bf', 'ce_fa', 'ce_fb']
            losses += [loss_af, loss_bf, loss_fa, loss_fb]
        # tags = [
        #     'ce_avg', 'ce_ab', 'ce_af', 'ce_ba',
        #     'ce_bf', 'ce_fa', 'ce_fb',
        # ]
        # losses = [
        #     loss_avg, loss_ab, loss_af, loss_ba,
        #     loss_bf, loss_fa, loss_fb,
        # ]
        res = {}
        for tag, loss in zip(tags, losses):
            res[tag] = loss.item()
        return res