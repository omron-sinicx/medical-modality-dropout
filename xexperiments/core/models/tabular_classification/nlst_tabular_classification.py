#  Copyright (c) 2025.
#  by Yi GU <yi.gu@sinicx.com>,
#  OMRON SINIC X.
#  All rights reserved.
#  This file can not be copied and/or distributed
#  without the express permission of Yi GU.

from typing import override, List, Optional, Tuple, Union, Dict
from pathlib import Path
import polars as pl
import torch
from torch.utils.data import DataLoader
import os
import numpy.typing as npt
from collections import defaultdict
import numpy as np
import logging

from xmodules.environment import Environment
from xmodules.utils.typing import TypeConfig, TypePathLike
from xmodules.utils import os_utils
from xmodules.tqdm import tqdm


from ...data.protocol import DataModuleProtocol
from .modules.third_party.ft_transformer import FTTransformer
from .tabular_classification import BinaryClassificationTraining, BaseBinaryClassificationTest


_logger = logging.getLogger(__name__)


class NLSTTabularBinaryClassificationTraining(
    BinaryClassificationTraining):

    @override
    def __init__(
            self,
            xenv: Environment,
            temp_dir: Path,
            n_epochs: int,
            top_k_feats: int,
            data_root: TypePathLike,
            classifier_config: TypeConfig,
            optimizer_config: TypeConfig,
            lr_scheduler_config: TypeConfig,
            n_warmup_steps: Optional[int] = None,
            use_param_zd_groups: bool = True,
            use_ema: bool = True,
            use_compiling: bool = False,
            label_smoothing=0.0,
            tqdm_train_mininterval=300,
            accumulate_grad_steps=1,
    ):
        assert top_k_feats > 1
        data_root = os_utils.format_path_string(data_root)
        tabular_key_table_path = data_root / 'tabular_key_table_with_shap.xlsx'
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
    ) -> Tuple[Optional[int], Optional[List[int]]]:
        assert top_k_feats > 1
        tabular_key_df = pl.read_excel(tabular_key_table_path).sort(
            by='shap_value', descending=True)
        top_k_tabular_key_df = tabular_key_df.top_k(
            top_k_feats, by='shap_value')
        cont_tabular_key_df = top_k_tabular_key_df.filter(
            pl.col('is_cat') == False
        ).sort(by='key_id', descending=False)
        cat_tabular_key_df = top_k_tabular_key_df.filter(
            pl.col('is_cat') == True
        ).sort(by='key_id', descending=False)

        n_cont_features = None
        cat_cardinalities = None
        if len(cont_tabular_key_df) > 0:
            n_cont_features = len(cont_tabular_key_df)
        if len(cat_tabular_key_df) > 0:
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

        d_patient_ids: List[Union[str, List[str]]] = []
        d_study_ids: List[Union[str, List[str]]] = []
        d_series_ids: List[Union[str, List[str]]] = []
        d_pred_probs = []
        d_pred_logits = []
        d_labels = []
        for data in iterator:
            patient_id: List[str] = data['patient_id']
            study_id: List[str] = data['study_id']
            series_id: List[str] = data['series_id']

            cont_feats = None
            cat_feats = None
            if 'cont_feats' in data:
                cont_feats = distributor.to_device(data['cont_feats'])
            if 'cat_feats' in data:
                cat_feats = distributor.to_device(data['cat_feats'])

            label = data['label']

            if distributor.is_distributed():
                duplicated = distributor.to_device(data['duplicated'])
                if torch.any(duplicated):
                    take = torch.logical_not(duplicated)
                    if cont_feats is not None:
                        cont_feats = cont_feats[take]
                    if cat_feats is not None:
                        cat_feats = cat_feats[take]
                    take = take.cpu()
                    label = label[take]
                    patient_id_ = []
                    study_id_ = []
                    series_id_ = []
                    for i, t in enumerate(take):
                        if t:
                            patient_id_.append(patient_id[i])
                            study_id_.append(study_id[i])
                            series_id_.append(series_id[i])
                    patient_id = patient_id_
                    study_id = study_id_
                    series_id = series_id_
                    del take, patient_id_, study_id_, series_id_
                del duplicated

            pred_logit = classifier(
                cont_feats, cat_feats).to(torch.float64)  # (B, n_classes)
            pred_logit = pred_logit.squeeze(1)
            pred_prob = torch.sigmoid(pred_logit)
            d_patient_ids.append(patient_id)
            d_study_ids.append(study_id)
            d_series_ids.append(series_id)
            d_pred_probs.append(pred_prob.cpu())
            d_pred_logits.append(pred_logit.cpu())
            d_labels.append(label.cpu())

        if distributor.is_distributed():
            def dist_agg_fun(agg_data: List) -> List:
                return sum(distributor.all_gather_object(agg_data), [])
            d_patient_ids = dist_agg_fun(d_patient_ids)
            d_study_ids = dist_agg_fun(d_study_ids)
            d_series_ids = dist_agg_fun(d_series_ids)
            d_pred_probs = dist_agg_fun(d_pred_probs)
            d_pred_logits = dist_agg_fun(d_pred_logits)
            d_labels = dist_agg_fun(d_labels)

        d_patient_ids = sum(d_patient_ids, [])
        d_study_ids = sum(d_study_ids, [])
        d_series_ids = sum(d_series_ids, [])

        d_pred_probs = torch.cat(d_pred_probs).numpy()
        d_pred_logits = torch.cat(d_pred_logits).numpy()
        d_labels = torch.cat(d_labels).numpy()

        test_result_df = pl.DataFrame({
            'patient_id': d_patient_ids,
            'study_id': d_study_ids,
            'series_id': d_series_ids,
            'pred_prob': d_pred_probs,
            'pred_logit': d_pred_logits,
            'label': d_labels,
        })
        return test_result_df


class NLSTTabularBinaryClassificationTest(BaseBinaryClassificationTest):
    @override
    def __init__(
            self,
            xenv: Environment,
            temp_dir: Path,
            top_k_feats: int,
            data_root: TypePathLike,
            classifier_config: TypeConfig,
            use_compiling: bool = False,
            n_workers: int = 8,
    ) -> None:
        assert top_k_feats > 1
        data_root = os_utils.format_path_string(data_root)
        tabular_key_table_path = data_root / 'tabular_key_table_with_shap.xlsx'
        load_fun = NLSTTabularBinaryClassificationTraining._load_n_of_feats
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

        val_df = NLSTTabularBinaryClassificationTraining._infer_a_dataloader(
            datamodule.validation_dataloader,
            distributor=self._xenv.distributor,
            classifier=self._classifier,
            desc='Validating',
        )

        test_df = NLSTTabularBinaryClassificationTraining._infer_a_dataloader(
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
            test_df.write_excel(
                output_dir / f'test_f{split_fold}.xlsx')
            val_df.write_excel(
                output_dir / f'val_f{split_fold}.xlsx')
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


class NLSTTabularFeatTest(BaseBinaryClassificationTest):
    @override
    def __init__(
            self,
            xenv: Environment,
            temp_dir: Path,
            top_k_feats: int,
            data_root: TypePathLike,
            classifier_config: TypeConfig,
            use_compiling: bool = False,
    ) -> None:
        assert top_k_feats > 1
        data_root = os_utils.format_path_string(data_root)
        tabular_key_table_path = data_root / 'tabular_key_table_with_shap.xlsx'
        load_fun = NLSTTabularBinaryClassificationTraining._load_n_of_feats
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
            patient_id: List[str] = data['patient_id']
            study_id: List[str] = data['study_id']
            series_id: List[str] = data['series_id']

            cont_feats = None
            cat_feats = None
            if 'cont_feats' in data:
                cont_feats = distributor.to_device(data['cont_feats'])
            if 'cat_feats' in data:
                cat_feats = distributor.to_device(data['cat_feats'])

            label = data['label']

            if distributor.is_distributed():
                duplicated = distributor.to_device(data['duplicated'])
                if torch.any(duplicated):
                    take = torch.logical_not(duplicated)
                    if cont_feats is not None:
                        cont_feats = cont_feats[take]
                    if cat_feats is not None:
                        cat_feats = cat_feats[take]
                    take = take.cpu()
                    label = label[take]
                    patient_id_ = []
                    study_id_ = []
                    series_id_ = []
                    for i, t in enumerate(take):
                        if t:
                            patient_id_.append(patient_id[i])
                            study_id_.append(study_id[i])
                            series_id_.append(series_id[i])
                    patient_id = patient_id_
                    study_id = study_id_
                    series_id = series_id_
                    del take, patient_id_, study_id_, series_id_
                del duplicated

            pred_feat = self._classifier(
                cont_feats, cat_feats).to(torch.float32).cpu()
            result_collections['patient_ids'].append(patient_id)
            result_collections['study_ids'].append(study_id)
            result_collections['series_ids'].append(series_id)
            result_collections['labels'].append(label)
            result_collections['pred_feats'].append(pred_feat)

        for k, v in result_collections.items():
            if distributor.is_distributed():
                v = sum(
                    distributor.all_gather_object(v), [])
            if isinstance(v[0], torch.Tensor):
                v = torch.cat(v).numpy()
            elif isinstance(v[0], list):
                v = sum(v, [])
            else:
                raise NotImplementedError(type(v[0]))
            result_collections[k] = v

        if distributor.is_main_process():
            _logger.info(f'Save features to {save_path}')
            save_path.parent.mkdir(parents=False, exist_ok=True)
            np.savez(save_path, **result_collections)