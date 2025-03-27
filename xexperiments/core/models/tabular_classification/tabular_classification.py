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
import polars as pl
from torch.utils.data import DataLoader
from abc import ABC, abstractmethod
import numpy.typing as npt
import numpy as np
import os
import copy
from collections import defaultdict

from torchmetrics.functional.classification.auroc import binary_auroc
from torchmetrics.functional.classification.average_precision import (
    binary_average_precision)
from torchmetrics.functional.classification.calibration_error import (
    binary_calibration_error)

from xmodules.utils.typing import TypeConfig
from xmodules.utils import torch_utils
from xmodules.utils.typing import TypeNPDTypeFloat
from xmodules.environment import Environment
from xmodules.tqdm import tqdm
from .modules.third_party.ft_transformer import FTTransformer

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
        n_cont_features: int,
        cat_cardinalities: List[int],
        out_channels: int,
        classifier_config: TypeConfig,
) -> torch.nn.Module:
    from .modules.third_party.ft_transformer import FTTransformer
    classifier_name = classifier_config.pop('name')
    if classifier_name == 'ft_transformer':
        if 'n_blocks' in classifier_config:
            n_blocks = classifier_config.pop('n_blocks')
            default_kwargs = FTTransformer.get_default_kwargs(
                n_blocks)
            classifier_config['n_blocks'] = n_blocks
        else:
            default_kwargs = FTTransformer.get_default_kwargs()

        for k in default_kwargs:
            if k in classifier_config:
                default_kwargs[k] = copy.deepcopy(classifier_config[k])
                default_kwargs['_is_default'] = False

        model = FTTransformer(
            n_cont_features=n_cont_features,
            cat_cardinalities=cat_cardinalities,
            d_out=out_channels,
            **default_kwargs,
        )
    else:
        raise ValueError(f"Unknown classifier name: {classifier_name}.")
    classifier_config['name'] = classifier_name

    return model


class BaseTraining(BaseTrainingModel, ABC):
    @override
    def __init__(
            self,
            xenv: Environment,
            temp_dir: Path,
            n_epochs: int,
            n_cont_features: int,
            cat_cardinalities: List[int],
            out_channels: int,
            classifier_config: TypeConfig,
            optimizer_config: TypeConfig,
            lr_scheduler_config: TypeConfig,
            n_warmup_steps: Optional[int] = None,
            use_param_zd_groups: bool = True,
            use_ema: bool = True,
            use_compiling: bool = True,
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

        self._use_ema = use_ema

        self._criterion = criterion

        if self._criterion == 'ce':
            assert not multi_label

        self._n_cont_features = n_cont_features
        self._cat_cardinalities = cat_cardinalities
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
                n_cont_features=self._n_cont_features,
                cat_cardinalities=self._cat_cardinalities,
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

        from .modules.third_party.ft_transformer import (
            _CLSEmbedding,
            LinearEmbeddings,
            CategoricalEmbeddings,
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
                        _CLSEmbedding,
                        LinearEmbeddings,
                        CategoricalEmbeddings,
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

    def _compute_loss(
            self,
            data: Dict,
            batch_id: int,
            batch_size: int,
            elc: EpochLossCollector,
    ) -> Tuple[int, Sequence[torch.Tensor]]:
        distributor = self._xenv.distributor
        # (B, C, H, W), (B,) LongTensor

        label = distributor.to_device(data['label'])
        cont_feats = None
        cat_feats = None

        if 'cont_feats' in data:
            cont_feats = distributor.to_device(data['cont_feats'])
        if 'cat_feats' in data:
            cat_feats = distributor.to_device(data['cat_feats'])

        n_samples = len(label)
        pred_logit = self._classifier(
            x_cont=cont_feats, x_cat=cat_feats)  # (B, n_classes)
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
            n_cont_features: int,
            cat_cardinalities: List[int],
            classifier_config: TypeConfig,
            optimizer_config: TypeConfig,
            lr_scheduler_config: TypeConfig,
            n_warmup_steps: Optional[int] = None,
            use_param_zd_groups: bool = True,
            use_ema: bool = False,
            use_compiling: bool = True,
            label_smoothing=0.0,
            tqdm_train_mininterval=300,
            accumulate_grad_steps=1,
    ) -> None:
        super().__init__(
            xenv=xenv,
            temp_dir=temp_dir,
            n_epochs=n_epochs,
            n_cont_features=n_cont_features,
            cat_cardinalities=cat_cardinalities,
            out_channels=1,
            classifier_config=classifier_config,
            optimizer_config=optimizer_config,
            lr_scheduler_config=lr_scheduler_config,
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

    @override
    def _compute_loss(
            self,
            data: Dict,
            batch_id: int,
            batch_size: int,
            elc: EpochLossCollector,
    ) -> Tuple[int, Sequence[torch.Tensor]]:
        distributor = self._xenv.distributor

        label = distributor.to_device(data['label'])
        cont_feats = None
        cat_feats = None

        if 'cont_feats' in data:
            cont_feats = distributor.to_device(data['cont_feats'])
        if 'cat_feats' in data:
            cat_feats = distributor.to_device(data['cat_feats'])

        n_samples = len(label)
        pred_logit = self._classifier(
            cont_feats, cat_feats)  # (B, n_classes)
        label = label.unsqueeze(1).to(pred_logit.dtype)
        loss = self._crit(pred_logit, label)
        elc.log('ce', loss)
        return n_samples, (loss,)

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


class SAIMITabularBinaryClassificationTraining(BinaryClassificationTraining):
    @override
    def __init__(
            self,
            xenv: Environment,
            temp_dir: Path,
            n_epochs: int,
            top_k_feats: int,
            classifier_config: TypeConfig,
            optimizer_config: TypeConfig,
            lr_scheduler_config: TypeConfig,
            n_warmup_steps: Optional[int] = None,
            use_param_zd_groups: bool = True,
            use_ema: bool = True,
            use_compiling: bool = True,
            label_smoothing=0.0,
            tqdm_train_mininterval=300,
            accumulate_grad_steps=1,
    ) -> None:

        assert top_k_feats > 1

        info_dir = Path('/data/docker_home/gu/data/stanford_aimi')
        tabular_dir = info_dir / 'tabular_data'
        tabular_key_table_path = (
                tabular_dir / 'clean_tabular_keys_with_shap.xlsx')

        n_cont_features, cat_cardinalities = self._load_n_of_feats(
            tabular_key_table_path, top_k_feats
        )

        super().__init__(
            xenv=xenv,
            temp_dir=temp_dir,
            n_epochs=n_epochs,
            n_cont_features=n_cont_features,
            cat_cardinalities=cat_cardinalities,
            classifier_config=classifier_config,
            optimizer_config=optimizer_config,
            lr_scheduler_config=lr_scheduler_config,
            n_warmup_steps=n_warmup_steps,
            use_param_zd_groups=use_param_zd_groups,
            use_ema=use_ema,
            use_compiling=use_compiling,
            label_smoothing=label_smoothing,
            tqdm_train_mininterval=tqdm_train_mininterval,
            accumulate_grad_steps=accumulate_grad_steps,
        )

    @staticmethod
    def _load_n_of_feats(
            tabular_key_table_path: Path,
            top_k_feats: int
    ) -> Tuple[int, List[int]]:
        tabular_key_df = pl.read_excel(tabular_key_table_path).sort(
            by='shap_value', descending=True)
        top_k_tabular_key_df = tabular_key_df.top_k(
            top_k_feats, by='shap_value')
        cont_tabular_key_df = top_k_tabular_key_df.filter(
            pl.col('is_categorical') == False
        ).sort(by='key_id', descending=False)
        cat_tabular_key_df = top_k_tabular_key_df.filter(
            pl.col('is_categorical') == True
        ).sort(by='key_id', descending=False)

        n_cont_features = len(cont_tabular_key_df)
        cat_cardinalities = cat_tabular_key_df.select(
            'n_uniques').to_series().to_list()
        return n_cont_features, cat_cardinalities

    @staticmethod
    @torch.no_grad()
    def _infer_a_dataloader(
            dataloader: DataLoader,
            distributor,
            classifier,
            desc='Testing',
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

        d_study_nums = []
        d_pred_probs = []
        d_pred_logits = []
        d_labels = []
        for data in iterator:
            study_num = data['study_num']
            cont_feats, cat_feats = distributor.to_device(
                data['cont_feats'], data['cat_feats'])
            label = data['label']

            if distributor.is_distributed():
                duplicated = distributor.to_device(data['duplicated'])
                if torch.any(duplicated):
                    take = torch.logical_not(duplicated)
                    cont_feats = cont_feats[take]
                    cat_feats = cat_feats[take]
                    take = take.cpu()
                    study_num = study_num[take]
                    label = label[take]
                    del take
                del duplicated

            pred_logit = classifier(
                cont_feats, cat_feats).to(torch.float64)  # (B, n_classes)
            pred_logit = pred_logit.squeeze(1)
            pred_prob = torch.sigmoid(pred_logit)
            d_study_nums.append(study_num.cpu())
            d_pred_probs.append(pred_prob.cpu())
            d_pred_logits.append(pred_logit.cpu())
            d_labels.append(label.cpu())

        if distributor.is_distributed():
            def dist_agg_fun(agg_data: List) -> List:
                return sum(distributor.all_gather_object(agg_data), [])

            d_study_nums = dist_agg_fun(d_study_nums)
            d_pred_probs = dist_agg_fun(d_pred_probs)
            d_pred_logits = dist_agg_fun(d_pred_logits)
            d_labels = dist_agg_fun(d_labels)

        d_study_nums = torch.cat(d_study_nums).numpy()
        d_pred_probs = torch.cat(d_pred_probs).numpy()
        d_pred_logits = torch.cat(d_pred_logits).numpy()
        d_labels = torch.cat(d_labels).numpy()

        test_result_df = pl.DataFrame({
            'study_num': d_study_nums,
            'pred_prob': d_pred_probs,
            'pred_logit': d_pred_logits,
            'label': d_labels,
        })
        return test_result_df


class BaseTest(BaseTestModel, ABC):
    @override
    def __init__(
            self,
            xenv: Environment,
            temp_dir: Path,
            n_cont_features: int,
            cat_cardinalities: List[int],
            out_channels: int,
            classifier_config: TypeConfig,
            use_compiling: bool = False,
            multi_label=False,
            criterion: Literal['bce', 'ce'] = 'bce',
    ) -> None:
        super().__init__(xenv=xenv, temp_dir=temp_dir)
        distributor = self._xenv.distributor

        self._criterion = criterion

        if self._criterion == 'ce':
            assert not multi_label
        self._n_cont_features = n_cont_features
        self._cat_cardinalities = cat_cardinalities
        self._out_channels = out_channels
        self._multi_label = multi_label
        self._use_compiling = use_compiling

        with distributor.init_model():
            classifier = _get_classifier(
                n_cont_features=self._n_cont_features,
                cat_cardinalities=self._cat_cardinalities,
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
            n_cont_features: int,
            cat_cardinalities: List[int],
            classifier_config: TypeConfig,
            use_compiling: bool = False,
    ) -> None:
        super().__init__(
            xenv=xenv,
            temp_dir=temp_dir,
            n_cont_features=n_cont_features,
            cat_cardinalities=cat_cardinalities,
            out_channels=1,
            classifier_config=classifier_config,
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


class SAIMITabularBinaryClassificationTest(BaseBinaryClassificationTest):
    @override
    def __init__(
            self,
            xenv: Environment,
            temp_dir: Path,
            top_k_feats: int,
            classifier_config: TypeConfig,
            use_compiling: bool = False,
            n_workers: int = 8,
    ) -> None:
        assert top_k_feats > 1

        info_dir = Path('/data/docker_home/gu/data/stanford_aimi')
        tabular_dir = info_dir / 'tabular_data'
        tabular_key_table_path = (
                tabular_dir / 'clean_tabular_keys_with_shap.xlsx')
        load_fun = SAIMITabularBinaryClassificationTraining._load_n_of_feats
        n_cont_features, cat_cardinalities = load_fun(
            tabular_key_table_path, top_k_feats
        )
        super().__init__(
            xenv=xenv,
            temp_dir=temp_dir,
            n_cont_features=n_cont_features,
            cat_cardinalities=cat_cardinalities,
            classifier_config=classifier_config,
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

        val_df = SAIMITabularBinaryClassificationTraining._infer_a_dataloader(
            datamodule.validation_dataloader,
            distributor=self._xenv.distributor,
            classifier=self._classifier,
            desc='Validating',
        )

        test_df = SAIMITabularBinaryClassificationTraining._infer_a_dataloader(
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
            calib_val_th_df.write_excel(
                output_dir
                / f'calib_val_th_f{split_fold}.xlsx'
            )


class SAIMITabularFeatTest(BaseBinaryClassificationTest):
    @override
    def __init__(
            self,
            xenv: Environment,
            temp_dir: Path,
            top_k_feats: int,
            classifier_config: TypeConfig,
            use_compiling: bool = False,
    ) -> None:
        assert top_k_feats > 1

        info_dir = Path('/data/docker_home/gu/data/stanford_aimi')
        tabular_dir = info_dir / 'tabular_data'
        tabular_key_table_path = (
                tabular_dir / 'clean_tabular_keys_with_shap.xlsx')
        load_fun = SAIMITabularBinaryClassificationTraining._load_n_of_feats
        n_cont_features, cat_cardinalities = load_fun(
            tabular_key_table_path, top_k_feats
        )
        super().__init__(
            xenv=xenv,
            temp_dir=temp_dir,
            n_cont_features=n_cont_features,
            cat_cardinalities=cat_cardinalities,
            classifier_config=classifier_config,
            use_compiling=use_compiling,
        )

    @override
    def load_product(
            self, load_dir: Path, prefix='latest', strict=True) -> None:
        super().load_product(
            load_dir=load_dir, prefix=prefix, strict=strict)

        self._classifier: FTTransformer
        # norm act linear
        # remove act and linear
        self._classifier.backbone.output[-2] = torch.nn.Identity()
        self._classifier.backbone.output[-1] = torch.nn.Identity()

    @torch.no_grad()
    def test_and_save(
            self,
            save_dir: Path,
            datamodule: Optional[DataModuleProtocol] = None,
    ) -> None:
        assert datamodule is not None
        distributor = self._xenv.distributor
        save_path = (
                save_dir
                / 'results'
                / f'feats_f{self._xenv.split_fold}.npz')


        dataloader = datamodule.test_dataloader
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

        result_collections: Dict[
            str, Union[npt.NDArray, List]] = defaultdict(list)
        for data in iterator:
            study_num = data['study_num']
            cont_feats, cat_feats = distributor.to_device(
                data['cont_feats'], data['cat_feats'])
            label = data['label']

            if distributor.is_distributed():
                duplicated = distributor.to_device(data['duplicated'])
                if torch.any(duplicated):
                    take = torch.logical_not(duplicated)
                    cont_feats = cont_feats[take]
                    cat_feats = cat_feats[take]
                    take = take.cpu()
                    study_num = study_num[take]
                    label = label[take]
                    del take
                del duplicated

            pred_feat = self._classifier(
                cont_feats, cat_feats).to(torch.float32).cpu()
            result_collections['study_num'].append(study_num)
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


def _calc_binary_prob_metrics(
        preds: torch.Tensor, target: torch.Tensor):
    auroc = binary_auroc(preds, target)
    ap = binary_average_precision(preds, target)
    ece = binary_calibration_error(preds, target)
    return {
        'auroc': auroc,
        'ap': ap,
        'ece': ece,
    }
