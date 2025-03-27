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
import polars as pl
import functools
import numpy as np
import os
from contextlib import contextmanager, nullcontext

from torch.utils.data import DataLoader
from abc import ABC
import numpy.typing as npt
from collections import defaultdict

from torchmetrics.functional.classification.confusion_matrix import (
    binary_confusion_matrix)
from torchmetrics.classification.matthews_corrcoef import (
    _matthews_corrcoef_reduce)
from torchmetrics.classification.f_beta import _fbeta_reduce
from torchmetrics.classification.jaccard import _jaccard_index_reduce
from torchmetrics.classification.cohen_kappa import _cohen_kappa_reduce
from torchmetrics.classification.accuracy import _accuracy_reduce
from torchmetrics.classification.precision_recall import (
    _precision_recall_reduce)

from xmodules.distributor import DistributorProtocol
from xmodules.utils.typing import TypeConfig
from xmodules.utils import torch_utils, container_utils
from xmodules.utils.typing import TypeNPDTypeFloat
from xmodules.environment import Environment
from xmodules.tqdm import tqdm
from xmodules.multiprocessing_agent import MultiProcessingAgent
from .modules.third_party.penet import PENetClassifier

from ..base_model import BaseTrainingModel, BaseTestModel
from ...data.protocol import DataModuleProtocol
from ...modules.epoch_loss_collector import EpochLossCollector
from .modules.ema import LitEma


_logger = logging.getLogger(__name__)


def _get_classifier(
        in_channels: int,
        out_channels: int,
        image_size: Tuple[int, int],
        classifier_config: TypeConfig,
):
    classifier_name = classifier_config.pop('name')

    if classifier_name == 'penet':
        from .modules.third_party.penet.penet_classifier import PENetClassifier
        classifier = PENetClassifier(
            model_depth=50,
            num_channels=in_channels,
            num_classes=out_channels,
            **classifier_config,
        )
    elif classifier_name == 'restabattn':
        from .modules.third_party.tabattention.resnet_tabattention import ResNetTabAttention
        assert in_channels == 1, in_channels
        classifier = ResNetTabAttention(
            input_size=image_size,
            num_classes=out_channels,
            **classifier_config,
        )
    elif classifier_name == 'daft':
        from .modules.third_party.daft.vol_networks import DAFT
        classifier = DAFT(
            in_channels=in_channels, n_outputs=out_channels,
            **classifier_config
        )
    else:
        raise NotImplementedError(
            f'Invalid classifier name: {classifier_name}')

    classifier_config['name'] = classifier_name
    return classifier


class BaseTraining(BaseTrainingModel, ABC):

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
            image_size = None,
            n_warmup_steps: Optional[int] = None,
            use_param_zd_groups = False,
            use_ema: bool = False,
            use_compiling: bool = True,
            multi_label=False,
            criterion: Literal['bce', 'ce'] = 'bce',
            label_smoothing=0.0,
            tqdm_train_mininterval=300,
            accumulate_grad_steps=1,
    ):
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

        self._use_ema = use_ema

        self._criterion = criterion

        if self._criterion == 'ce':
            assert not multi_label

        self._in_channels = in_channels
        self._use_compiling = use_compiling
        self._multi_label = multi_label
        self._out_channels = out_channels
        if image_size is None:
            self._image_size = (256, 256)
        else:
            self._image_size = container_utils.to_2tuple(
                image_size)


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
                self._in_channels,
                self._out_channels,
                image_size=self._image_size,
                classifier_config=classifier_config,
            )
        self._classifier_name = classifier_config['name']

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
        # (B, C, H, W), (B,) LongTensor
        image, label = distributor.to_device(
            data['image'], data['label'])
        tab_feats = self._get_tab_attributes(data, distributor)
        n_samples = len(image)

        pred_logit = self._classifier_forward_process(
            classifier=self._classifier,
            classifier_name=self._classifier_name,
            image=image,
            tab_feats=tab_feats,
        )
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

    @classmethod
    @torch.no_grad()
    def _robust_inference(
            cls,
            classifier,
            classifier_name: str,
            image: torch.Tensor,
            device,
            tab_feats: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        assert image.ndim == 5, image.shape  # (B, C, D, H, W)
        bs = len(image)
        if tab_feats is not None:
            tab_feats = tab_feats.to(device)

        forward_fun = functools.partial(
            cls._classifier_forward_process,
            classifier=classifier,
            classifier_name=classifier_name,
            tab_feats=tab_feats,
        )

        logit = forward_fun(image=image.to(device))
        logits = torch.empty(
            5, bs, logit.shape[1],
            device=device, dtype=torch.float64,
        )
        logits[0] = logit
        del logit
        for i in range(1, 4):
            logits[i] = forward_fun(
                image=torch.flip(image, dims=(i + 1,)).to(device))
        logits[4] = forward_fun(
            image=torch.flip(image, dims=(2, 3, 4)).to(device))
        return torch.mean(logits, dim=0)  # (B, C)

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
    def _get_tab_attributes(
            data: Dict, distributor=None, n_seqs=1) -> torch.Tensor:
        cont_feats = data['cont_feats']
        cat_feats = data['cat_feats']
        tab_feats = torch.cat(
            [cont_feats, cat_feats.to(cont_feats.dtype)],
            dim=-1,
        )
        if n_seqs > 0:
            tab_feats = tab_feats.unsqueeze(1).repeat(1, n_seqs, 1)
        if distributor is None:
            return tab_feats
        return distributor.to_device(tab_feats)

    @staticmethod
    def _classifier_forward_process(
            classifier, classifier_name, image, tab_feats=None):
        if classifier_name == 'penet':
            pred_logit = classifier(image)
        elif classifier_name in ['restabattn', 'daft']:
            assert tab_feats is not None
            pred_logit = classifier(image, tab_feats)
        else:
            raise NotImplementedError(classifier_name)
        return pred_logit

class BinaryClassificationTraining(BaseTraining):
    def __init__(
            self,
            xenv: Environment,
            temp_dir: Path,
            n_epochs: int,
            in_channels: int,
            classifier_config: TypeConfig,
            optimizer_config: TypeConfig,
            lr_scheduler_config: TypeConfig,
            image_size=None,
            n_warmup_steps: Optional[int] = None,
            use_compiling: bool = True,
            use_param_zd_groups=False,
            use_ema: bool = False,
            label_smoothing=0.0,
            tqdm_train_mininterval=300,
            accumulate_grad_steps=1,
    ):
        super().__init__(
            xenv=xenv,
            temp_dir=temp_dir,
            n_epochs=n_epochs,
            in_channels=in_channels,
            out_channels=1,
            classifier_config=classifier_config,
            optimizer_config=optimizer_config,
            lr_scheduler_config=lr_scheduler_config,
            image_size=image_size,
            n_warmup_steps=n_warmup_steps,
            use_compiling=use_compiling,
            use_param_zd_groups=use_param_zd_groups,
            use_ema=use_ema,
            multi_label=True,
            criterion='bce',
            label_smoothing=label_smoothing,
            tqdm_train_mininterval=tqdm_train_mininterval,
            accumulate_grad_steps=accumulate_grad_steps,
        )
        from torchmetrics.classification import (
            BinaryAUROC,
            BinaryStatScores,
            BinaryAveragePrecision,
        )
        self._calc_auroc = BinaryAUROC()
        self._calc_state_scores = BinaryStatScores()
        self._calc_ap = BinaryAveragePrecision()

    def _compute_loss(
            self,
            data: Dict,
            batch_id: int,
            batch_size: int,
            elc: EpochLossCollector,
    ) -> Tuple[int, Sequence[torch.Tensor]]:
        distributor = self._xenv.distributor
        # (B, C, D, H, W), (B,) LongTensor
        image, label = distributor.to_device(
            data['image'], data['label'])
        tab_feats = self._get_tab_attributes(data, distributor)

        n_samples = len(image)

        pred_logit = self._classifier_forward_process(
            classifier=self._classifier,
            classifier_name=self._classifier_name,
            image=image,
            tab_feats=tab_feats,
        )

        # (B,) -> (B, 1)
        label = label.unsqueeze(1).to(pred_logit.dtype)
        loss = self._crit(pred_logit, label)
        elc.log('ce', loss)
        return n_samples, (loss, )

    @torch.no_grad()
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

        d_pred_probs = []
        d_labels = []
        with self._ema_scope():
            for data in iterator:
                # (B, C, H, W), (B,) LongTensor
                image, label = distributor.to_device(
                    data['image'], data['label'])
                tab_feats = self._get_tab_attributes(data, distributor)
                if distributor.world_size > 1:
                    duplicated = distributor.to_device(
                        data['duplicated'])  # (B,) BoolTensor
                    if torch.any(duplicated):
                        take = torch.logical_not(duplicated)
                        image = image[take]
                        label = label[take]
                        tab_feats = tab_feats[take]
                        del take
                    del duplicated

                # (B, 1)
                pred_logit = self._classifier_forward_process(
                    classifier=self._classifier,
                    classifier_name=self._classifier_name,
                    image=image,
                    tab_feats=tab_feats,
                )
                pred_probs = torch.sigmoid(pred_logit)
                del pred_logit
                d_pred_probs.append(pred_probs.cpu())
                d_labels.append(label.cpu())

        if distributor.world_size > 1:
            d_pred_probs = sum(
                distributor.all_gather_object(d_pred_probs), [])
            d_labels = sum(
                distributor.all_gather_object(d_labels), [])

        d_pred_probs = torch.cat(d_pred_probs).squeeze(1)  # (N, 1)
        d_labels = torch.cat(d_labels)  # (N,)

        evals = self._eval_probs(d_pred_probs, d_labels)
        del d_pred_probs, d_labels

        for k, v in evals.items():
            if isinstance(v, torch.Tensor):
                evals[k] = v.item()
        return evals

    def _eval_probs(self, probs, labels, prefix=''):
        distributor = self._xenv.distributor
        auc, ap, state_scores = None, None, None
        if distributor.is_main_process():
            auc = self._calc_auroc(probs, labels)
            ap = self._calc_ap(probs, labels)
            state_scores = self._calc_state_scores(
                probs, labels)
        if distributor.world_size > 1:
            auc = distributor.broadcast_object(auc)
            ap = distributor.broadcast_object(ap)
            state_scores = distributor.broadcast_object(
                state_scores)

        tp, fp, tn, fn, sup = state_scores
        tp_fp = tp + fp
        tp_fn = tp + fn
        tn_fp = tn + fp
        tn_fn = tn + fn
        tp_fp_zero = tp_fp == 0
        tp_fn_zero = tp_fn == 0
        tn_fp_zero = tn_fp == 0
        tn_fn_zero = tn_fn == 0
        mcc_zero = tp_fp_zero or tp_fn_zero or tn_fp_zero or tn_fn_zero
        f1_zero = tp_fp_zero or tp_fn_zero

        mcc = 0
        if not mcc_zero:
            mcc = (
                    (tp * tn - fp * fn)
                    / torch.sqrt(tp_fp * tp_fn * tn_fp * tn_fn)
            )
        evals = {
            f'{prefix}auroc': auc,
            f'{prefix}ap': ap,
            f'{prefix}f1': 0 if f1_zero else 2 * tp / (2 * tp + fp + fn),
            f'{prefix}mcc': mcc,
            f'{prefix}acc': (tp + tn) / (tp + tn + fp + fn),
            f'{prefix}prec': 0 if tp_fp_zero else tp / tp_fp,
            f'{prefix}recall': 0 if tp_fn_zero else tp / tp_fn,
            f'{prefix}tp': tp,
            f'{prefix}fp': fp,
            f'{prefix}tn': tn,
            f'{prefix}fn': fn,
            f'{prefix}sup': sup,
        }
        return evals


class PENetBinaryClassificationTraining(BinaryClassificationTraining):

    def __init__(
            self,
            xenv: Environment,
            temp_dir: Path,
            n_epochs: int,
            in_channels: int,
            classifier_config: TypeConfig,
            optimizer_config: TypeConfig,
            lr_scheduler_config: TypeConfig,
            image_size=None,
            n_warmup_steps: Optional[int] = None,
            use_compiling: bool = True,
            use_param_zd_groups=False,
            use_ema: bool = False,
            label_smoothing=0.0,
            tqdm_train_mininterval=300,
            accumulate_grad_steps=1,
            eval_modes: Optional[List[Literal['window', 'whole']]] = None,
    ) -> None:
        if eval_modes is None:
            eval_modes = ['window', 'whole']
        self._eval_modes = eval_modes
        super().__init__(
            xenv=xenv,
            temp_dir=temp_dir,
            n_epochs=n_epochs,
            in_channels=in_channels,
            classifier_config=classifier_config,
            optimizer_config=optimizer_config,
            lr_scheduler_config=lr_scheduler_config,
            image_size=image_size,
            n_warmup_steps=n_warmup_steps,
            use_compiling=use_compiling,
            use_param_zd_groups=use_param_zd_groups,
            use_ema=use_ema,
            label_smoothing=label_smoothing,
            tqdm_train_mininterval=tqdm_train_mininterval,
            accumulate_grad_steps=accumulate_grad_steps,
        )

    @classmethod
    @torch.no_grad()
    def _infer_a_ct_dataset(
            cls,
            distributor: DistributorProtocol,
            classifier: torch.nn.Module,
            classifier_name: str,
            dataloader: DataLoader,
            desc='Testing',
            ignore_study_nums: Optional[List[int]] = None,
            use_robust_inference=False,
    ):
        if ignore_study_nums is None:
            ignore_study_nums = []
        assert dataloader.batch_size == 1, dataloader.batch_size
        if distributor.is_main_process():
            iterator = tqdm(
                dataloader,
                desc=desc,
                mininterval=30,
                maxinterval=60,
                total=len(dataloader),
            )
        else:
            iterator = dataloader

        test_results: Dict[
            str, Union[Union[List, torch.Tensor], npt.NDArray]]
        test_results = defaultdict(list)

        for data in iterator:
            # (B, C, H, W), (B,) LongTensor
            study_num = data['study_num']
            if study_num.item() in ignore_study_nums:
                _logger.info(f'Ignoring study_num: {study_num.item()}')
                continue

            ct_label = data['ct_label']
            patient_label = data['patient_label']
            label = data['label']
            image = data['image']
            tab_feats = cls._get_tab_attributes(data)


            if distributor.world_size > 1:
                # (B,) BoolTensor
                duplicated = data['duplicated']
                if torch.any(duplicated):
                    take = torch.logical_not(duplicated)
                    image = image[take]
                    study_num = study_num[take]
                    ct_label = ct_label[take]
                    patient_label = patient_label[take]
                    label = label[take]
                    tab_feats = tab_feats[take]
                    del take
                del duplicated

            # (B, 1)
            try:
                if use_robust_inference:
                    pred_logit: torch.Tensor = cls._robust_inference(
                        classifier,
                        classifier_name,
                        image,
                        distributor.device,
                        tab_feats=tab_feats,
                    ).to(torch.float64)
                else:
                    pred_logit = cls._classifier_forward_process(
                        classifier=classifier,
                        classifier_name=classifier_name,
                        image=image.to(distributor.device),
                        tab_feats=tab_feats.to(distributor.device),
                    ).to(torch.float64)

            except RuntimeError as e:
                _logger.info(
                    f'{e}\nSkipping study_num: {study_num.item()}')
                continue
            finally:
                del image
            assert pred_logit.shape[-1] == 1
            pred_prob = torch.sigmoid(pred_logit).squeeze(1)  # (B,)
            del pred_logit

            test_results['study_num'].append(study_num)
            test_results['pred_prob'].append(pred_prob.cpu())
            test_results['label'].append(label)
            test_results['patient_label'].append(patient_label)
            test_results['ct_label'].append(ct_label)

        if distributor.world_size > 1:
            for k, v in test_results.items():
                test_results[k] = sum(
                    distributor.all_gather_object(v), [])
        for k, v in test_results.items():
            test_results[k] = torch.cat(v).numpy()

        test_results_df = pl.from_dict(test_results).sort(
            by=['study_num'], descending=False)
        del test_results
        test_results_df = test_results_df.filter(
            pl.col('ct_label') == pl.col('patient_label'))

        return test_results_df


    @classmethod
    @torch.no_grad()
    def _infer_a_chunk_dataset(
            cls,
            distributor: DistributorProtocol,
            classifier: torch.nn.Module,
            classifier_name: str,
            dataloader: DataLoader,
            desc='Testing',
            use_robust_inference=False,
    ):
        if distributor.is_main_process():
            iterator = tqdm(
                dataloader,
                desc=desc,
                mininterval=30,
                maxinterval=60,
                total=len(dataloader),
            )
        else:
            iterator = dataloader

        test_results: Dict[
            str, Union[Union[List, torch.Tensor], npt.NDArray]]
        test_results = defaultdict(list)
        for data in iterator:
            # (B, C, H, W), (B,) LongTensor
            study_num = data['study_num']
            chunk_id = data['chunk_id']
            start_index = data['start_index']
            end_index = data['end_index']
            patient_label = data['patient_label']
            ct_label = data['ct_label']
            label = data['label']
            image = distributor.to_device(data['image'])
            tab_feats = cls._get_tab_attributes(data, distributor)

            if distributor.world_size > 1:
                duplicated = distributor.to_device(data['duplicated'])  # (B,) BoolTensor
                if torch.any(duplicated):
                    take = torch.logical_not(duplicated)
                    image = image[take]

                    take = take.cpu()
                    study_num = study_num[take]
                    chunk_id = chunk_id[take]
                    start_index = start_index[take]
                    end_index = end_index[take]
                    patient_label = patient_label[take]
                    ct_label = ct_label[take]
                    label = label[take]
                    tab_feats = tab_feats[take]
                    del take
                del duplicated

            # (B, 1)
            if use_robust_inference:
                pred_logit: torch.Tensor = cls._robust_inference(
                    classifier,
                    classifier_name,
                    image,
                    distributor.device,
                    tab_feats=tab_feats,
                ).to(torch.float64)
            else:
                pred_logit: torch.Tensor = cls._classifier_forward_process(
                    classifier,
                    classifier_name,
                    image,
                    tab_feats=tab_feats
                ).to(torch.float64)
            assert pred_logit.shape[-1] == 1
            pred_prob = torch.sigmoid(pred_logit).squeeze(1)  # (B,)
            del pred_logit

            test_results['study_num'].append(study_num)
            test_results['chunk_id'].append(chunk_id)
            test_results['start_index'].append(start_index)
            test_results['end_index'].append(end_index)
            test_results['pred_prob'].append(pred_prob.cpu())
            test_results['label'].append(label)
            test_results['patient_label'].append(patient_label)
            test_results['ct_label'].append(ct_label)

        if distributor.world_size > 1:
            for k, v in test_results.items():
                test_results[k] = sum(
                    distributor.all_gather_object(v), [])
        for k, v in test_results.items():
            test_results[k] = torch.cat(v).numpy()

        return pl.from_dict(test_results).sort(
            by=['study_num', 'chunk_id'], descending=False)

    @torch.no_grad()
    def test_epoch(
            self, dataloader: Union[DataLoader, List[DataLoader]]
    ) -> Dict[str, float]:
        distributor = self._xenv.distributor

        if len(self._eval_modes) > 1:
            assert len(self._eval_modes) == 2, self._eval_modes
            assert isinstance(dataloader, list)
        else:
            assert len(self._eval_modes) == 1, self._eval_modes
            assert not isinstance(dataloader, list)
            if not isinstance(dataloader, list):
                dataloader = [dataloader]
        assert len(dataloader) == len(self._eval_modes), \
            f'{len(dataloader)} != {len(self._eval_modes)}'

        p_max_evals = {}
        p_avg_evals = {}
        p_direct_evals = {}
        evals = {}
        for eval_mode, dl in zip(self._eval_modes, dataloader):
            if eval_mode == 'window':
                with self._ema_scope():
                    window_test_result_df = self._infer_a_chunk_dataset(
                        distributor,
                        self._classifier,
                        self._classifier_name,
                        dl,
                    )
                d_pred_probs = torch.from_numpy(window_test_result_df.select(
                    'pred_prob').to_series().to_numpy())
                d_labels = torch.from_numpy(window_test_result_df.select(
                    'label').to_series().to_numpy())
                evals = self._eval_probs(d_pred_probs, d_labels)
                del d_pred_probs, d_labels

                p_max_pool_df, p_avg_pool_df = self._patient_aggregate(
                    window_test_result_df)

                d_pred_probs = torch.from_numpy(p_max_pool_df.select(
                    'pred_prob').to_series().to_numpy())
                d_labels = torch.from_numpy(p_max_pool_df.select(
                    'label').to_series().to_numpy())
                p_max_evals = self._eval_probs(
                    d_pred_probs,
                    d_labels,
                    prefix='p_max_',
                )
                del d_pred_probs, d_labels

                d_pred_probs = torch.from_numpy(p_avg_pool_df.select(
                    'pred_prob').to_series().to_numpy())
                d_labels = torch.from_numpy(p_avg_pool_df.select(
                    'label').to_series().to_numpy())
                p_avg_evals = self._eval_probs(
                    d_pred_probs,
                    d_labels,
                    prefix='p_avg_',
                )
                del d_pred_probs, d_labels
                del window_test_result_df, p_max_pool_df, p_avg_pool_df
            elif eval_mode == 'whole':
                with self._ema_scope():
                    ct_test_result_df = self._infer_a_ct_dataset(
                        distributor,
                        self._classifier,
                        self._classifier_name,
                        dl)
                d_pred_probs = torch.from_numpy(ct_test_result_df.select(
                    'pred_prob').to_series().to_numpy())
                d_labels = torch.from_numpy(ct_test_result_df.select(
                    'label').to_series().to_numpy())
                p_direct_evals = self._eval_probs(
                    d_pred_probs,
                    d_labels,
                    prefix='p_direct_',
                )
                del d_pred_probs, d_labels
                del ct_test_result_df
            else:
                raise NotImplementedError(eval_mode)

        # Py3.10 compatible
        evals = {
            **evals,
            **p_max_evals,
            **p_avg_evals,
            **p_direct_evals,
        }
        # Py3.11+
        # evals = evals | p_max_evals | p_avg_evals | p_direct_evals

        for k, v in evals.items():
            if isinstance(v, torch.Tensor):
                evals[k] = v.item()
        return evals
        #
        #
        # assert isinstance(dataloader, list)
        # with self._ema_scope():
        #     window_test_result_df = self._infer_a_chunk_dataset(
        #         distributor, self._classifier, dataloader[0])
        #
        # d_pred_probs = torch.from_numpy(window_test_result_df.select(
        #     'pred_prob').to_series().to_numpy())
        # d_labels = torch.from_numpy(window_test_result_df.select(
        #     'label').to_series().to_numpy())
        # evals = self._eval_probs(d_pred_probs, d_labels)
        # del d_pred_probs, d_labels
        #
        # p_max_pool_df, p_avg_pool_df = self._patient_aggregate(
        #     window_test_result_df)
        #
        # d_pred_probs = torch.from_numpy(p_max_pool_df.select(
        #     'pred_prob').to_series().to_numpy())
        # d_labels = torch.from_numpy(p_max_pool_df.select(
        #     'label').to_series().to_numpy())
        # p_max_evals = self._eval_probs(
        #     d_pred_probs,
        #     d_labels,
        #     prefix='p_max_',
        # )
        # del d_pred_probs, d_labels
        #
        # d_pred_probs = torch.from_numpy(p_avg_pool_df.select(
        #     'pred_prob').to_series().to_numpy())
        # d_labels = torch.from_numpy(p_avg_pool_df.select(
        #     'label').to_series().to_numpy())
        # p_avg_evals = self._eval_probs(
        #     d_pred_probs,
        #     d_labels,
        #     prefix='p_avg_',
        # )
        # del d_pred_probs, d_labels
        # del window_test_result_df, p_max_pool_df, p_avg_pool_df
        #
        # with self._ema_scope():
        #     ct_test_result_df = self._infer_a_ct_dataset(
        #         distributor, self._classifier, dataloader[1])
        # d_pred_probs = torch.from_numpy(ct_test_result_df.select(
        #     'pred_prob').to_series().to_numpy())
        # d_labels = torch.from_numpy(ct_test_result_df.select(
        #     'label').to_series().to_numpy())
        # p_direct_evals = self._eval_probs(
        #     d_pred_probs,
        #     d_labels,
        #     prefix='p_direct_',
        # )
        # del d_pred_probs, d_labels
        # del ct_test_result_df
        #
        # # Py3.10 compatible
        # evals = {
        #     **evals,
        #     **p_max_evals,
        #     **p_avg_evals,
        #     **p_direct_evals,
        # }
        # # Py3.11+
        # # evals = evals | p_max_evals | p_avg_evals | p_direct_evals
        #
        # for k, v in evals.items():
        #     if isinstance(v, torch.Tensor):
        #         evals[k] = v.item()
        # return evals

    @staticmethod
    def _patient_aggregate(
            window_result_df: pl.DataFrame,
            aggregation_ignore_study_nums: Optional[List[int]] = None,
    ) -> Tuple[pl.DataFrame, pl.DataFrame]:
        if aggregation_ignore_study_nums is None:
            aggregation_ignore_study_nums = []
        patient_max_pool_result_data = []
        patient_avg_pool_result_data = []

        valid_window_result_df = window_result_df.filter(
            pl.col('ct_label') == pl.col('patient_label')
        ).filter(
            ~pl.col('study_num').is_in(aggregation_ignore_study_nums)
        )
        del window_result_df
        valid_window_result_df = valid_window_result_df.sort(
            by=['study_num', 'pred_prob'], descending=[False, True])
        unique_study_nums = valid_window_result_df.select(
            'study_num').to_series().unique().to_numpy()
        for study_num in unique_study_nums:
            study_df = valid_window_result_df.filter(
                pl.col('study_num') == study_num)

            pred_probs = study_df.select(
                'pred_prob').to_series().to_numpy().astype(np.float64, copy=False)
            labels = study_df.select(
                'ct_label').to_series().to_numpy().astype(int, copy=False)

            if len(pred_probs > 1):
                assert np.all(pred_probs[:-1] >= pred_probs[1:])

            patient_max_pool_result_data.append({
                'study_num': study_num,
                'pred_prob': pred_probs[0],
                'label': labels[0],
                'patient_label': labels[0],
                'ct_label': labels[0],
            })
            patient_avg_pool_result_data.append({
                'study_num': study_num,
                'pred_prob': pred_probs.mean(),
                'label': labels[0],
                'patient_label': labels[0],
                'ct_label': labels[0],
            })

        patient_max_pool_result_df = pl.DataFrame(
            patient_max_pool_result_data)
        patient_avg_pool_result_df = pl.DataFrame(
            patient_avg_pool_result_data)
        return patient_max_pool_result_df, patient_avg_pool_result_df


class BaseTest(BaseTestModel, ABC):
    def __init__(
            self,
            xenv: Environment,
            temp_dir: Path,
            in_channels: int,
            out_channels: int,
            classifier_config: TypeConfig,
            image_size=None,
            use_compiling: bool = False,
            multi_label=False,
            criterion: Literal['bce', 'ce'] = 'bce',
    ):
        super().__init__(
            xenv=xenv,
            temp_dir=temp_dir,
        )
        os.environ['NUMEXPR_MAX_THREADS'] = str(self._xenv.n_workers)

        distributor = self._xenv.distributor
        if distributor.is_main_process():
            _logger.info(f'Using device: {distributor.device}')

        self._criterion = criterion

        if self._criterion == 'ce':
            assert not multi_label

        self._in_channels = in_channels
        self._use_compiling = use_compiling
        self._multi_label = multi_label
        self._out_channels = out_channels
        if image_size is None:
            self._image_size = (256, 256)
        else:
            self._image_size = container_utils.to_2tuple(
                image_size)

        with distributor.init_model():
            classifier = _get_classifier(
                self._in_channels,
                self._out_channels,
                self._image_size,
                classifier_config
            )
        self._classifier_name = classifier_config['name']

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
    def __init__(
            self,
            xenv: Environment,
            temp_dir: Path,
            in_channels: int,
            classifier_config: TypeConfig,
            image_size=None,
            use_compiling: bool = False,
    ):
        super().__init__(
            xenv=xenv,
            temp_dir=temp_dir,
            in_channels=in_channels,
            out_channels=1,
            classifier_config=classifier_config,
            image_size=image_size,
            use_compiling=use_compiling,
            multi_label=True,
            criterion='bce',
        )


class PENetBinaryClassificationTest(BaseBinaryClassificationTest):

    def __init__(
            self,
            xenv: Environment,
            temp_dir: Path,
            in_channels: int,
            classifier_config: TypeConfig,
            image_size=None,
            use_compiling: bool = False,
            n_workers: int = 1,
            test_modes: Optional[List[Literal['window', 'whole']]] = None,
            aggregation_ignore_study_nums: Optional[List[int]] = None,  # [4, 291]
    ):
        super().__init__(
            xenv=xenv,
            temp_dir=temp_dir,
            in_channels=in_channels,
            classifier_config=classifier_config,
            image_size=image_size,
            use_compiling=use_compiling,
        )
        if test_modes is None:
            test_modes = ['window', 'whole']
        test_modes = set(test_modes)
        assert len(test_modes) > 0, test_modes
        self._test_modes = test_modes
        if aggregation_ignore_study_nums is None:
            aggregation_ignore_study_nums = []
        self._aggregation_ignore_study_nums = aggregation_ignore_study_nums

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
        assert isinstance(datamodule.test_dataloader, list), \
            f'{type(datamodule.test_dataloader)}'
        assert isinstance(datamodule.validation_dataloader, list), \
            f'{type(datamodule.validation_dataloader)}'
        assert len(datamodule.test_dataloader) == 2, \
            f'{len(datamodule.test_dataloader)}'
        assert len(datamodule.validation_dataloader) == 2, \
            f'{len(datamodule.validation_dataloader)}'

        window_test_dl, volume_test_dl = datamodule.test_dataloader
        window_val_dl, volume_val_dl = datamodule.validation_dataloader
        output_dir = save_dir / 'results'
        output_dir.mkdir(parents=False, exist_ok=True)

        if 'window' in self._test_modes:
            _logger.info('Start testing window.')
            self._test_window(
                window_test_dl, window_val_dl, output_dir)
        if 'whole' in self._test_modes:
            _logger.info('Start testing whole CT.')
            self._test_whole_volume(
                volume_test_dl, volume_val_dl, output_dir)

    @torch.no_grad()
    def _test_window(
            self,
            test_dl: DataLoader,
            val_dl: DataLoader,
            output_dir: Path,
    ):
        distributor = self._xenv.distributor
        dl_infer_fun = functools.partial(
            PENetBinaryClassificationTraining._infer_a_chunk_dataset,
            distributor=distributor,
            classifier=self._classifier,
            classifier_name=self._classifier_name,
            use_robust_inference=True,
        )

        aggregate_fun = functools.partial(
            PENetBinaryClassificationTraining._patient_aggregate,
            aggregation_ignore_study_nums=self._aggregation_ignore_study_nums
        )

        broadcast = distributor.broadcast_object

        split_fold = self._xenv.split_fold

        val_df = dl_infer_fun(
            dataloader=val_dl, desc='Validating window')
        val_patient_max_df, val_patient_avg_df = None, None
        val_th_df = None,
        val_patient_max_th_df, val_patient_avg_th_df = None, None
        if distributor.is_main_process():
            val_patient_max_df, val_patient_avg_df = aggregate_fun(val_df)
            val_th_df = self._calc_th_score(
                val_df,
                desc='Calculating thresholds scores of '
                     'validation data (window)',
                n_workers=self._n_workers,
            )
            val_patient_max_th_df = self._calc_th_score(
                val_patient_max_df,
                desc='Calculating thresholds scores of '
                     'validation data (patient max pool)',
                n_workers=self._n_workers,
            )
            val_patient_avg_th_df = self._calc_th_score(
                val_patient_avg_df,
                desc='Calculating thresholds scores of '
                     'validation data (patient avg pool)',
                n_workers=self._n_workers,
            )
        if distributor.is_distributed():
            val_patient_max_df = broadcast(
                val_patient_max_df)
            val_patient_avg_df = broadcast(
                val_patient_avg_df)
            val_th_df = broadcast(
                val_th_df)
            val_patient_max_th_df = broadcast(
                val_patient_max_th_df)
            val_patient_avg_th_df = broadcast(
                val_patient_avg_th_df)

        if distributor.is_main_process():
            val_df.write_excel(output_dir / f'val_f{split_fold}.xlsx')
            val_patient_max_df.write_excel(
                output_dir / f'val_patient_max_f{split_fold}.xlsx')
            val_patient_avg_df.write_excel(
                output_dir / f'val_patient_avg_f{split_fold}.xlsx')
            val_th_df.write_excel(output_dir /f'val_th_f{split_fold}.xlsx')
            val_patient_max_th_df.write_excel(
                output_dir / f'val_patient_max_th_f{split_fold}.xlsx')
            val_patient_avg_th_df.write_excel(
                output_dir /f'val_patient_avg_th_f{split_fold}.xlsx')

        test_df = dl_infer_fun(
            dataloader=test_dl, desc='Testing window')
        test_patient_max_df, test_patient_avg_df = None, None
        if distributor.is_main_process():
            test_patient_max_df, test_patient_avg_df = aggregate_fun(
                test_df)
        if distributor.is_distributed():
            test_patient_max_df = broadcast(test_patient_max_df)
            test_patient_avg_df = broadcast(test_patient_avg_df)

        if distributor.is_main_process():
            test_df.write_excel(output_dir / f'test_f{split_fold}.xlsx')
            test_patient_max_df.write_excel(
                output_dir / f'test_patient_max_f{split_fold}.xlsx')
            test_patient_avg_df.write_excel(
                output_dir / f'test_patient_avg_f{split_fold}.xlsx')

        calib_test_df = None
        calib_test_patient_max_df = None
        calib_test_patient_avg_df = None
        calib_val_df = None
        calib_val_patient_max_df = None
        calib_val_patient_avg_df = None
        calib_val_th_df = None
        calib_val_patient_max_th_df = None
        calib_val_patient_avg_th_df = None
        if distributor.is_main_process():
            calib_test_df, calib_val_df = self._calibrate(
                test_df, val_df)
            pack = self._calibrate(
                test_patient_max_df, val_patient_max_df)
            calib_test_patient_max_df, calib_val_patient_max_df = pack
            del pack
            pack = self._calibrate(
                test_patient_avg_df, val_patient_avg_df)
            calib_test_patient_avg_df, calib_val_patient_avg_df = pack
            del pack

            calib_val_th_df = self._calc_th_score(
                calib_val_df,
                desc='Calculating thresholds scores of '
                     'calibrated validation data (window)',
                n_workers=self._n_workers,
            )
            calib_val_patient_max_th_df = self._calc_th_score(
                calib_val_patient_max_df,
                desc='Calculating thresholds scores of '
                     'calibrated validation data (patient max)',
                n_workers=self._n_workers,
            )
            calib_val_patient_avg_th_df = self._calc_th_score(
                calib_val_patient_avg_df,
                desc='Calculating thresholds scores of '
                     'calibrated validation data (patient avg)',
                n_workers=self._n_workers,
            )
        if distributor.is_distributed():
            calib_test_df = broadcast(calib_test_df)
            calib_test_patient_max_df = broadcast(
                calib_test_patient_max_df)
            calib_test_patient_avg_df = broadcast(
                calib_test_patient_avg_df)
            calib_val_df = broadcast(calib_val_df)
            calib_val_patient_max_df = broadcast(
                calib_val_patient_max_df)
            calib_val_patient_avg_df = broadcast(
                calib_val_patient_avg_df)
            calib_val_th_df = broadcast(calib_val_th_df)
            calib_val_patient_max_th_df = broadcast(
                calib_val_patient_max_th_df)
            calib_val_patient_avg_th_df = broadcast(
                calib_val_patient_avg_th_df)

        if distributor.is_main_process():
            calib_test_df.write_excel(
                output_dir
                / f'calib_test_f{split_fold}.xlsx'
            )
            calib_test_patient_max_df.write_excel(
                output_dir
                / f'calib_test_patient_max_f{split_fold}.xlsx'
            )
            calib_test_patient_avg_df.write_excel(
                output_dir
                / f'calib_test_patient_avg_f{split_fold}.xlsx'
            )

            calib_val_th_df.write_excel(
                output_dir
                / f'calib_val_th_f{split_fold}.xlsx'
            )
            calib_val_patient_max_th_df.write_excel(
                output_dir
                / f'calib_val_patient_max_th_f{split_fold}.xlsx'
            )
            calib_val_patient_avg_th_df.write_excel(
                output_dir
                / f'calib_val_patient_avg_th_f{split_fold}.xlsx'
            )

    @torch.no_grad()
    def _test_whole_volume(
            self,
            test_dl: DataLoader,
            val_dl: DataLoader,
            output_dir: Path,
    ):
        distributor = self._xenv.distributor
        dl_infer_fun = functools.partial(
            PENetBinaryClassificationTraining._infer_a_ct_dataset,
            distributor=distributor,
            classifier=self._classifier,
            classifier_name=self._classifier_name,
            ignore_study_nums=self._aggregation_ignore_study_nums,
            use_robust_inference=True,
        )

        val_patient_whole_df = dl_infer_fun(
            dataloader=val_dl, desc='Validating whole CT')

        broadcast = distributor.broadcast_object

        split_fold = self._xenv.split_fold

        val_patient_whole_th_df = None
        if distributor.is_main_process():
            val_patient_whole_th_df = self._calc_th_score(
                val_patient_whole_df,
                desc='Calculating thresholds scores of '
                     'validation data (patient whole CT)',
                n_workers=self._n_workers,
            )
        if distributor.is_distributed():
            val_patient_whole_th_df = broadcast(
                val_patient_whole_th_df)
        if distributor.is_main_process():
            val_patient_whole_df.write_excel(
                output_dir / f'val_patient_whole_f{split_fold}.xlsx')
            return

            val_patient_whole_th_df.write_excel(
                output_dir / f'val_patient_whole_th_f{split_fold}.xlsx')
        return

        test_patient_whole_df = dl_infer_fun(
            dataloader=test_dl, desc='Testing whole CT')
        if distributor.is_main_process():
            test_patient_whole_df.write_excel(
                output_dir / f'test_patient_whole_f{split_fold}.xlsx')

        calib_test_patient_whole_df = None
        calib_val_patient_whole_df = None
        calib_val_patient_whole_th_df = None
        if distributor.is_main_process():
            pack = self._calibrate(
                test_patient_whole_df, val_patient_whole_df)
            calib_test_patient_whole_df, calib_val_patient_whole_df = pack
            del pack
            calib_val_patient_whole_th_df = self._calc_th_score(
                calib_val_patient_whole_df,
                desc='Calculating thresholds scores of '
                     'calibrated validation data (patient whole CT)',
                n_workers=self._n_workers,
            )
        if distributor.is_distributed():
            calib_test_patient_whole_df = broadcast(
                calib_test_patient_whole_df)
            calib_val_patient_whole_df = broadcast(
                calib_val_patient_whole_df)
            calib_val_patient_whole_th_df = broadcast(
                calib_val_patient_whole_th_df)
        if distributor.is_main_process():
            calib_test_patient_whole_df.write_excel(
                output_dir / f'calib_test_patient_whole_f{split_fold}.xlsx')
            calib_val_patient_whole_th_df.write_excel(
                output_dir / f'calib_val_patient_whole_th_f{split_fold}.xlsx')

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


class PENetFeatTest(BaseBinaryClassificationTest):
    @override
    def __init__(
            self,
            xenv: Environment,
            temp_dir: Path,
            in_channels: int,
            classifier_config: TypeConfig,
    ) -> None:
        super().__init__(
            xenv=xenv,
            temp_dir=temp_dir,
            in_channels=in_channels,
            classifier_config=classifier_config,
            use_compiling=False,
        )

    def load_product(
            self, load_dir: Path, prefix='latest', strict=True) -> None:
        super().load_product(
            load_dir=load_dir, prefix=prefix, strict=strict)
        self._classifier: PENetClassifier
        self._classifier.classifier.fc = torch.nn.Identity()

    @torch.no_grad()
    def test_and_save(
            self,
            save_dir: Path,
            datamodule: Optional[DataModuleProtocol] = None,
    ) -> None:
        assert datamodule is not None
        assert datamodule.test_dataloader is not None
        assert isinstance(datamodule.test_dataloader, list), \
            f'{type(datamodule.test_dataloader)}'
        assert len(datamodule.test_dataloader) == 2, \
            f'{len(datamodule.test_dataloader)}'

        window_dl, volume_dl = datamodule.test_dataloader

        window_save_dir = save_dir / 'window'
        volume_save_dir = save_dir / 'whole_volume'
        window_save_dir.mkdir(parents=False, exist_ok=True)
        volume_save_dir.mkdir(parents=False, exist_ok=True)

        self._test_window(
            window_dl, window_save_dir)
        self._test_whole_volume(
            volume_dl, volume_save_dir)

    @torch.no_grad()
    def _test_window(
            self,
            dataloader: DataLoader,
            save_dir: Path,
    ):
        distributor = self._xenv.distributor
        save_path = save_dir / f'feats_f{self._xenv.split_fold}.npz'

        if distributor.is_main_process():
            iterator = tqdm(
                dataloader,
                desc='Testing window',
                mininterval=30,
                maxinterval=60,
                total=len(dataloader),
            )
        else:
            iterator = dataloader

        result_collections: Dict[
            str, Union[npt.NDArray, List]] = defaultdict(list)

        for data in iterator:
            study_num = data['study_num']
            chunk_id = data['chunk_id']
            start_index = data['start_index']
            end_index = data['end_index']
            patient_label = data['patient_label']
            ct_label = data['ct_label']
            label = data['label']
            image = distributor.to_device(data['image'])
            tab_feats = PENetBinaryClassificationTraining._get_tab_attributes(data, distributor)
            if distributor.is_distributed():
                duplicated = distributor.to_device(data['duplicated'])  # (B,) BoolTensor
                if torch.any(duplicated):
                    take = torch.logical_not(duplicated)
                    image = image[take]
                    take = take.cpu()
                    study_num = study_num[take]
                    chunk_id = chunk_id[take]
                    start_index = start_index[take]
                    end_index = end_index[take]
                    patient_label = patient_label[take]
                    ct_label = ct_label[take]
                    label = label[take]
                    del take
                del duplicated

            pred_feat = PENetBinaryClassificationTraining._robust_inference(
                self._classifier,
                self._classifier_name,
                image,
                distributor.device,
                tab_feats=tab_feats,
            ).to(torch.float64).cpu()

            result_collections['study_num'].append(study_num)
            result_collections['chunk_id'].append(chunk_id)
            result_collections['start_index'].append(start_index)
            result_collections['end_index'].append(end_index)
            result_collections['patient_label'].append(patient_label)
            result_collections['ct_label'].append(ct_label)
            result_collections['label'].append(label)
            result_collections['pred_feat'].append(pred_feat)

        for k, v in result_collections.items():
            if distributor.is_distributed():
                v = sum(
                    distributor.all_gather_object(v), [])
            v = torch.cat(v).numpy()
            result_collections[k] = v
        if distributor.is_main_process():
            _logger.info(f'Save features to {save_path}')
            save_path.parent.mkdir(parents=False, exist_ok=True)
            np.savez(save_path, **result_collections)

    @torch.no_grad()
    def _test_whole_volume(
            self,
            dataloader: DataLoader,
            save_dir: Path,
    ):
        distributor = self._xenv.distributor
        save_path = save_dir / f'feats_f{self._xenv.split_fold}.npz'

        if distributor.is_main_process():
            iterator = tqdm(
                dataloader,
                desc='Testing whole volume',
                mininterval=30,
                maxinterval=60,
                total=len(dataloader),
            )
        else:
            iterator = dataloader

        result_collections: Dict[
            str, Union[npt.NDArray, List]] = defaultdict(list)
        for data in iterator:
            study_num = data['study_num']
            ct_label = data['ct_label']
            patient_label = data['patient_label']
            label = data['label']
            image = data['image']
            tab_feats = PENetBinaryClassificationTraining._get_tab_attributes(data)
            if distributor.world_size > 1:
                # (B,) BoolTensor
                duplicated = data['duplicated']
                if torch.any(duplicated):
                    take = torch.logical_not(duplicated)
                    image = image[take]
                    study_num = study_num[take]
                    ct_label = ct_label[take]
                    patient_label = patient_label[take]
                    label = label[take]
                    del take
                del duplicated

            pred_feat = PENetBinaryClassificationTraining._robust_inference(
                self._classifier,
                self._classifier_name,
                image,
                distributor.device,
                tab_feats=tab_feats,
            ).to(torch.float64).cpu()

            result_collections['study_num'].append(study_num)
            result_collections['patient_label'].append(patient_label)
            result_collections['ct_label'].append(ct_label)
            result_collections['label'].append(label)
            result_collections['pred_feat'].append(pred_feat)

        for k, v in result_collections.items():
            if distributor.is_distributed():
                v = sum(
                    distributor.all_gather_object(v), [])
            v = torch.cat(v).numpy()
            result_collections[k] = v
        if distributor.is_main_process():
            _logger.info(f'Save features to {save_path}')
            save_path.parent.mkdir(parents=False, exist_ok=True)
            np.savez(save_path, **result_collections)


@torch.no_grad()
def _calibrate_probability(
        test_probs: npt.NDArray[TypeNPDTypeFloat],
        val_probs: npt.NDArray[TypeNPDTypeFloat],
        val_labels: npt.NDArray,
) -> Tuple[
    npt.NDArray[TypeNPDTypeFloat],
    npt.NDArray[TypeNPDTypeFloat],
]:
    from sklearn.isotonic import IsotonicRegression

    # Calibrate probability
    # Isotonic regression
    ir = IsotonicRegression(y_min=0, y_max=1, out_of_bounds='clip')
    ir.fit(val_probs, val_labels.astype(val_probs.dtype))
    calibrated_test_probs = ir.transform(test_probs)
    calibrated_val_probs = ir.transform(val_probs)

    return calibrated_test_probs, calibrated_val_probs


def _calc_binary_confmat_scores(
        pred_probs: torch.Tensor,
        labels: torch.Tensor,
        threshold: Union[torch.Tensor, float],
):
    pred_labels = (pred_probs >= threshold).to(torch.long)

    zero_division = 0
    multidim_average: Literal['global'] = 'global'

    confmat = binary_confusion_matrix(
        pred_labels, labels)
    tn, fp = confmat[0]
    fn, tp = confmat[1]

    mcc = _matthews_corrcoef_reduce(confmat)
    f1 = _fbeta_reduce(
            tp,
            fp,
            tn,
            fn,
            1.0,
            average="binary",
            multidim_average=multidim_average,
            zero_division=zero_division,
        )
    jaccard = _jaccard_index_reduce(
        confmat, average='binary', zero_division=0)
    ck = _cohen_kappa_reduce(confmat, None)
    acc = _accuracy_reduce(
        tp, fp, tn, fn, average="binary", multidim_average=multidim_average)
    precision = _precision_recall_reduce(
        "precision",
        tp,
        fp,
        tn,
        fn,
        average="binary",
        multidim_average=multidim_average,
        zero_division=zero_division,
    )
    recall = _precision_recall_reduce(
        "recall",
        tp,
        fp,
        tn,
        fn,
        average="binary",
        multidim_average=multidim_average,
        zero_division=zero_division,
    )

    return {
        'mcc': mcc,
        'f1': f1,
        'jaccard': jaccard,
        'ck': ck,
        'acc': acc,
        'precision': precision,
        'recall': recall,
        'tp': tp,
        'fp': fp,
        'tn': tn,
        'fn': fn,
    }

def _calc_scores_all_thresholds(
        probs: torch.Tensor,
        labels: torch.Tensor,
        n_workers: int = 8,
        progress_bar=True,
        n_thresholds=1001,
        desc='Calculating scores of all thresholds',
):
    args = []
    thresholds = torch.linspace(
        0, 1, n_thresholds,
        dtype=torch.float64,
    )
    for threshold in thresholds:
        args.append((probs, labels, threshold,))

    iterator = MultiProcessingAgent().run(
        args=args,
        func=_calc_binary_confmat_scores,
        desc=desc,
        n_workers=n_workers,
        progress_bar=progress_bar,
        mininterval=30,
        maxinterval=60,
    )

    threshold_scores_data = []
    for th, scores in zip(thresholds, iterator):
        record = {'th': th.item()}
        for k, v in scores.items():
            if isinstance(v, torch.Tensor):
                v = v.item()
            record[k] = v
        threshold_scores_data.append(record)
    threshold_scores_df = pl.DataFrame(
        threshold_scores_data).sort(
        by='th', descending=False
    ).with_columns(
        sup=pl.col('tp') + pl.col('fn'),
        total=pl.col('tp') + pl.col('fp') + pl.col('tn') + pl.col('fn'),
    )

    # threshold_scores_df = pl.DataFrame(iterator).sort(
    #     by='th', descending=False)
    return threshold_scores_df