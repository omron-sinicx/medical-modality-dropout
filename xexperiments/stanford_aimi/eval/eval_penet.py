#  Copyright (c) 2024.
#  by Yi GU <yi.gu@sinicx.com>,
#  OMRON SINIC X.
#  All rights reserved.
#  This file can not be copied and/or distributed
#  without the express permission of Yi GU.

import logging
from typing import override, Tuple, Optional, List, Literal, Union
import polars as pl
from pathlib import Path
import torch
import numpy as np
from collections import defaultdict

from dataclasses import dataclass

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

from torchmetrics.functional.classification.auroc import binary_auroc
from torchmetrics.functional.classification.average_precision import (
    binary_average_precision)
from torchmetrics.functional.classification.calibration_error import (
    binary_calibration_error)
from xmodules.torch_uncertainty.metrics.classification.risk_coverage import (
    area_under_risk_coverage_curve)

from xmodules.environment import Environment
from xmodules.utils import os_utils
from xmodules.multiprocessing_agent import MultiProcessingAgent

from ...base_experiment import BaseExperiment

_logger = logging.getLogger(__name__)


@dataclass
class BinaryConfMatMetricsData:
    mcc: Union[float, torch.Tensor]
    f1: Union[float, torch.Tensor]
    jaccard: Union[float, torch.Tensor]
    ck: Union[float, torch.Tensor]
    acc: Union[float, torch.Tensor]
    precision: Union[float, torch.Tensor]
    recall: Union[float, torch.Tensor]
    tn: Union[int, torch.Tensor]
    fp: Union[int, torch.Tensor]
    fn: Union[int, torch.Tensor]
    tp: Union[int, torch.Tensor]
    sup: Union[int, torch.Tensor]
    total: Union[int, torch.Tensor]


@dataclass
class BinaryProbMetricsData:
    auroc: Union[float, torch.Tensor]
    ap: Union[float, torch.Tensor]
    ece: Union[float, torch.Tensor]
    aurc: Union[float, torch.Tensor]
    augrc: Union[float, torch.Tensor]


def _compute_binary_confmat_metrics(
        preds: torch.Tensor, target: torch.Tensor):
    assert isinstance(preds, torch.LongTensor), type(preds)

    zero_division = 0
    multidim_average: Literal['global'] = 'global'

    confmat = binary_confusion_matrix(
        preds, target)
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

    data = BinaryConfMatMetricsData(
        mcc=mcc,
        f1=f1,
        jaccard=jaccard,
        ck=ck,
        acc=acc,
        precision=precision,
        recall=recall,
        tn=tn,
        fp=fp,
        fn=fn,
        tp=tp,
        sup=tp + fn,
        total=tn + fp + fn + tp,
    )
    return data


def _compute_binary_prob_metrics(
        preds: torch.Tensor, target: torch.Tensor):
    auroc = binary_auroc(preds, target)
    ap = binary_average_precision(preds, target)
    ece = binary_calibration_error(preds, target)
    aurc = area_under_risk_coverage_curve(
        preds, 1 - target, False)
    augrc = area_under_risk_coverage_curve(
        preds, 1 - target, True)
    data = BinaryProbMetricsData(
        auroc=auroc,
        ap=ap,
        ece=ece,
        aurc=aurc,
        augrc=augrc,
    )
    return data

class EvalPENet(BaseExperiment):
    @override
    def __init__(
            self,
            xenv: Environment,
            temp_dir: Path,
            method_test_dir: Path,
            n_workers: int = 8,
            ignore_study_nums: Optional[List[int]] = None,  # [4, 291, 1122,]
            scan_file_keys: Optional[List[str]] = None,
    ) -> None:
        super().__init__(xenv=xenv, temp_dir=temp_dir)
        self._method_test_dir = os_utils.format_path_string(
            method_test_dir)
        self._n_workers = min(n_workers, self._xenv.n_workers)
        if scan_file_keys is None:
            scan_file_keys = [
                '',
                'patient_max',
                'patient_avg',
                'patient_whole',
            ]
        self._scan_file_keys = scan_file_keys

        if ignore_study_nums is None:
            ignore_study_nums = []

        series_list_path = Path(
            '/data/docker_home/gu/data/stanford_aimi/series_list.csv')
        series_df = pl.read_csv(series_list_path)
        series_df = series_df.with_columns(
            study_num=pl.col('study_num').cast(pl.Int64),
            patient_label=pl.col('is_positive').cast(pl.Int64),
            ct_label=(pl.col('n_pe_idxs') >= 4).cast(pl.Int64),
        ).filter(
            ~pl.col('study_num').is_in(ignore_study_nums)
        ).filter(pl.col('ct_label') == pl.col('patient_label'))
        self._valid_study_nums = series_df.select(
            'study_num').to_series().to_numpy()

        setting_mode_table_path = (
                self._method_test_dir / 'setting_mode_table.csv')

        setting_modes_table = None
        if setting_mode_table_path.exists():
            setting_modes_table = defaultdict(set)
            _logger.info(
                f'Found setting_mode_table at '
                f'{setting_mode_table_path}.'
            )
            setting_mode_df = pl.read_csv(setting_mode_table_path)
            for row in setting_mode_df.iter_rows(named=True):
                setting_modes_table[row['setting']].add(row['mode'])
        self._setting_modes_table = setting_modes_table



    def run(self) -> None:
        folds = [0, 1, 2, 3]
        mp_args = []
        method_table_data = []

        _logger.info('Scan results.')
        for run_name, setting_name, results_dir in self._scan_results(
                self._method_test_dir):
            iter_scan_a_method = self._scan_a_method(
                results_dir, folds, self._scan_file_keys)
            for data in iter_scan_a_method:
                mode, calib, test_file_prefix, th_file_prefix = data
                if self._setting_modes_table is not None:
                    if mode not in self._setting_modes_table[setting_name]:
                        continue
                m_id = (
                    f'{run_name}_'
                    f'{setting_name}_'
                    f'{mode}_'
                    f'calib{int(calib)}'
                )
                method_table_data.append({
                    'm_id': m_id,
                    'run': run_name,
                    'setting': setting_name,
                    'mode': mode,
                    'calib': calib,
                    'results_dir': results_dir,
                })
                mp_args.append((
                    m_id,
                    results_dir,
                    test_file_prefix,
                    th_file_prefix,
                    folds,
                    self._valid_study_nums,
                ))
        method_table_df = pl.DataFrame(method_table_data)
        method_table_df = method_table_df.sort(by='m_id')
        del method_table_data
        _logger.info(f'\nMethod table\n{method_table_df}')

        prob_metric_results_dfs = []
        confmat_metric_results_dfs = []
        iterator = MultiProcessingAgent(contex='spawn').run(
            args=mp_args,
            func=self._load_and_evaluate_a_mode,
            n_workers=self._n_workers,
            desc='Evaluating',
            mininterval=30,
            maxinterval=60,
        )
        for prob_metric_df, confmat_metric_df in iterator:
            prob_metric_results_dfs.append(prob_metric_df)
            confmat_metric_results_dfs.append(confmat_metric_df)
        prob_metric_results_df = pl.concat(
            prob_metric_results_dfs, how='diagonal')
        confmat_metric_results_df = pl.concat(
            confmat_metric_results_dfs)
        del prob_metric_results_dfs, confmat_metric_results_dfs

        n1 = len(prob_metric_results_df)
        prob_metric_results_df = method_table_df.join(
            prob_metric_results_df, on='m_id',
        ).drop('m_id').drop('results_dir')
        n2 = len(prob_metric_results_df)
        assert n1 == n2, f'{n1} != {n2}'

        n1 = len(confmat_metric_results_df)
        confmat_metric_results_df = method_table_df.join(
            confmat_metric_results_df, on='m_id',
        ).drop('m_id').drop('results_dir')
        n2 = len(confmat_metric_results_df)
        assert n1 == n2, f'{n1} != {n2}'

        output_dir = self._xenv.output_dir

        run_explain_path = self._method_test_dir / 'run_explain.xlsx'
        if run_explain_path.exists():
            run_explain_table = pl.read_excel(run_explain_path)
            _logger.info(run_explain_table)
            prob_metric_results_df = prob_metric_results_df.join(
                run_explain_table, on='run', how='left')
            confmat_metric_results_df = confmat_metric_results_df.join(
                run_explain_table, on='run', how='left')

        prob_metric_results_df.write_excel(
            output_dir / 'prob_metrics.xlsx')
        confmat_metric_results_df.write_excel(
            output_dir / 'confmat_metrics.xlsx')

    @staticmethod
    def _scan_results(
            method_test_dir: Path
    ) -> Tuple[str, str, Path]:
        for run_entry in os_utils.scan_dirs_for_folder(
                method_test_dir):
            run_name = run_entry.name  # penet_e150
            for setting_entry in os_utils.scan_dirs_for_folder(
                    run_entry.path):
                setting_name = setting_entry.name  # best_p_direct_auroc
                results_dir = (
                        Path(setting_entry.path)
                        / 'output'
                        / 'results'
                )
                if not results_dir.exists():
                    continue
                yield run_name, setting_name, results_dir

    @staticmethod
    def _scan_a_method(
            results_dir: Path,
            folds: List[int],
            file_keys: Optional[List[str]] = None,
    ) -> Tuple[str, bool, str, str]:

        if file_keys is None:
            file_keys = [
                '',
                'patient_max',
                'patient_avg',
                'patient_whole',
            ]
        for key in file_keys:
            mode = f'test' if len(key) == 0 else f'test_{key}'
            mode_val = f'val' if len(key) == 0 else f'val_{key}'
            for calib in [False]:
            # for calib in [False, True]:
                prefix = 'calib_' if calib else ''
                test_df_file_prefix = f'{prefix}{mode}'
                th_df_file_prefix = f'{prefix}{mode_val}'
                inference_found = True
                for fold in folds:
                    test_fold_path = (
                            results_dir
                            / f'{test_df_file_prefix}_f{fold}.xlsx'
                    )
                    th_fold_path = (
                            results_dir
                            / f'{th_df_file_prefix}_th_f{fold}.xlsx'
                    )
                    if not test_fold_path.exists():
                        inference_found = False
                        _logger.info(f'Found no data at {test_fold_path}.')
                        break
                    if not th_fold_path.exists():
                        inference_found = False
                        _logger.info(f'Found no data at {th_fold_path}.')
                        break

                if not inference_found:
                    continue
                yield mode, calib, test_df_file_prefix, th_df_file_prefix

    @classmethod
    def _load_and_evaluate_a_mode(
            cls,
            m_id: str,
            results_dir: Path,
            test_file_prefix: str,
            th_file_prefix: str,
            folds: List[int],
            valid_study_nums: np.ndarray,
    ) -> Tuple[pl.DataFrame, pl.DataFrame]:
        test_dfs = []
        th_dfs= []
        for fold in folds:
            test_df_load_path = (
                    results_dir / f'{test_file_prefix}_f{fold}.xlsx')
            assert test_df_load_path.exists(), test_df_load_path
            th_df_load_path = (
                    results_dir / f'{th_file_prefix}_th_f{fold}.xlsx')
            assert th_df_load_path.exists(), th_df_load_path
            fold_test_df = pl.read_excel(
                test_df_load_path).with_columns(test_fold=fold)
            fold_th_df = pl.read_excel(
                th_df_load_path).with_columns(test_fold=fold)

            for key in [
                'th', 'mcc', 'f1', 'jaccard', 'ck', 'acc',
                'precision', 'recall',
            ]:
                fold_th_df = fold_th_df.with_columns(
                    pl.col(key).cast(pl.Float64).alias(key)
                )
            for key in [
                'tp', 'fp', 'fn', 'tn', 'sup', 'total', 'test_fold']:
                fold_th_df = fold_th_df.with_columns(
                    pl.col(key).cast(pl.Int64).alias(key)
                )
            test_dfs.append(fold_test_df)
            th_dfs.append(fold_th_df)

        test_df = pl.concat(
            test_dfs,
        ).filter(pl.col('study_num').is_in(valid_study_nums))

        if len(test_df) != len(valid_study_nums):
            assert len(test_df) == 28164, \
                f'{len(test_df)} != 28164, {len(valid_study_nums)}, {m_id}'
        th_df = pl.concat(th_dfs)
        del test_dfs, th_dfs

        pack = cls._evaluate_a_mode(test_df, th_df)
        prob_metric_results_df, confmat_metric_results_df = pack
        prob_metric_results_df = prob_metric_results_df.with_columns(
            m_id=pl.lit(m_id), folds_agg=pl.lit('all'))
        confmat_metric_results_df = confmat_metric_results_df.with_columns(
            m_id=pl.lit(m_id), folds_agg=pl.lit('all'))

        folds_prob_metrics_df = []
        folds_confmat_metrics_df = []
        for fold in folds:
            fold_test_df = test_df.filter(pl.col('test_fold') == fold)
            fold_th_df = th_df.filter(pl.col('test_fold') == fold)
            pack = cls._evaluate_a_mode(fold_test_df, fold_th_df)
            fold_prob_metrics_df, fold_confmat_metrics_df = pack
            fold_prob_metrics_df = fold_prob_metrics_df.with_columns(
                m_id=pl.lit(m_id), folds_agg=pl.lit(f'f{fold}'))
            fold_confmat_metrics_df = fold_confmat_metrics_df.with_columns(
                m_id=pl.lit(m_id), folds_agg=pl.lit(f'f{fold}'))

            prob_metric_results_df = pl.concat([
                prob_metric_results_df, fold_prob_metrics_df])
            confmat_metric_results_df = pl.concat([
                confmat_metric_results_df, fold_confmat_metrics_df])
            folds_prob_metrics_df.append(fold_prob_metrics_df)
            folds_confmat_metrics_df.append(fold_confmat_metrics_df)

            del fold_prob_metrics_df, fold_confmat_metrics_df

        folds_prob_metrics_df = pl.concat(folds_prob_metrics_df)
        folds_confmat_metrics_df = pl.concat(folds_confmat_metrics_df)

        avg_prob_metrics_data = {}
        for key in [
            'auroc', 'ap', 'ece', 'aurc', 'augrc',
            'ece_ale', 'ece_epi', 'ece_ent',
            'aurc_ale', 'aurc_epi', 'aurc_ent',
            'augrc_ale', 'augrc_epi', 'augrc_ent',
        ]:
            if key in folds_prob_metrics_df.columns:
                avg_prob_metrics_data[key] = folds_prob_metrics_df.select(
                    key).to_series().to_numpy().mean()
        avg_prob_metrics_data['m_id'] = m_id
        avg_prob_metrics_data['folds_agg'] = 'avg'

        avg_prob_metrics_df = pl.DataFrame([avg_prob_metrics_data])
        del avg_prob_metrics_data
        prob_metric_results_df = pl.concat(
            [prob_metric_results_df, avg_prob_metrics_df],
            how='diagonal'
        )
        del avg_prob_metrics_df

        avg_confmat_metrics_data = []
        for th_key in ['default', 'mcc', 'f1', 'jaccard', 'ck', 'acc']:
            folds_key_df = folds_confmat_metrics_df.filter(
                pl.col('th_key') == th_key)
            record = {'th_key': th_key}
            for key in [
                'mcc', 'f1', 'jaccard', 'ck', 'acc',
                'precision', 'recall', 'tn', 'fp', 'fn', 'tp', 'sup','total'
            ]:
                record[key] = folds_key_df.select(
                    key).to_series().to_numpy().mean()
            record['m_id'] = m_id
            record['folds_agg'] = 'avg'
            avg_confmat_metrics_data.append(record)
            del record
        avg_confmat_metrics_df = pl.DataFrame(avg_confmat_metrics_data)

        for key in [
            'tp', 'fp', 'fn', 'tn', 'sup', 'total']:
            confmat_metric_results_df = confmat_metric_results_df.with_columns(
                pl.col(key).cast(pl.Float64).alias(key)
            )
        confmat_metric_results_df = pl.concat(
            [confmat_metric_results_df, avg_confmat_metrics_df],
            how='diagonal',
        )

        return prob_metric_results_df, confmat_metric_results_df


    @classmethod
    def _evaluate_a_mode(
            cls, test_df: pl.DataFrame, th_df: pl.DataFrame):
        pred_probs = torch.from_numpy(test_df.select(
            'pred_prob').to_series().to_numpy().astype(float, copy=False))
        labels = torch.from_numpy(test_df.select(
            'label').to_series().to_numpy().astype(int, copy=False))

        prob_metrics = _compute_binary_prob_metrics(
            pred_probs, labels)
        prob_metric_results_data = {
            'auroc': prob_metrics.auroc.item(),
            'ap': prob_metrics.ap.item(),
            'ece': prob_metrics.ece.item(),
            'aurc': prob_metrics.aurc.item(),
            'augrc': prob_metrics.augrc.item(),
        }

        if 'ale_conf' in test_df.columns:
            confidences = torch.from_numpy(test_df.select(
                'ale_conf').to_series().to_numpy().astype(float, copy=False))
        else:
            from xmodules.utils.eval_utils import torch_eval_utils
            hs = torch_eval_utils.binary_entropy(pred_probs)
            h_norms = torch.div(hs, torch.log(torch.tensor(2.0)))
            confidences = 1 - h_norms
            del hs, h_norms

        accuracies = ((pred_probs >= 0.5) == labels).to(torch.long)
        errors = 1 - accuracies
        ece = binary_calibration_error(confidences, accuracies)
        aurc = area_under_risk_coverage_curve(
            confidences, errors, False)
        augrc = area_under_risk_coverage_curve(
            confidences, errors, True)
        prob_metric_results_data['ece_ale'] = ece.item()
        prob_metric_results_data['aurc_ale'] = aurc.item()
        prob_metric_results_data['augrc_ale'] = augrc.item()
        del ece, confidences, augrc

        for h_tag in ['epi', 'ent']:
            k = f'{h_tag}_conf'
            if k not in test_df.columns:
                continue
            confidences = torch.from_numpy(test_df.select(
                k).to_series().to_numpy().astype(float, copy=False))
            del k
            ece = binary_calibration_error(confidences, accuracies)
            aurc = area_under_risk_coverage_curve(
                confidences, errors, False)
            augrc = area_under_risk_coverage_curve(
                confidences, errors, True)
            prob_metric_results_data[f'ece_{h_tag}'] = ece.item()
            prob_metric_results_data[f'aurc_{h_tag}'] = aurc.item()
            prob_metric_results_data[f'augrc_{h_tag}'] = augrc.item()
            del ece, confidences
        del accuracies, errors

        prob_metric_results_df = pl.DataFrame([
            prob_metric_results_data])
        del prob_metrics

        confmat_metric_results_data = []
        for key in ['default', 'mcc', 'f1',  'jaccard',  'ck', 'acc']:
            key: Literal['default', 'f1', 'mcc', 'acc']
            pred_label_df = cls._pred_label_by_best_thresholds(
                test_df, th_df, key)
            pred_labels = torch.from_numpy(pred_label_df.select(
                'pred_label'
            ).to_series().to_numpy().astype(int, copy=False))
            labels = torch.from_numpy(pred_label_df.select(
                'label'
            ).to_series().to_numpy().astype(int, copy=False))
            confmat_metrics = _compute_binary_confmat_metrics(
                pred_labels, labels)
            confmat_metric_results_data.append({
                'th_key': key,
                'mcc': confmat_metrics.mcc.item(),
                'f1': confmat_metrics.f1.item(),
                'jaccard': confmat_metrics.jaccard.item(),
                'ck': confmat_metrics.ck.item(),
                'acc': confmat_metrics.acc.item(),
                'precision': confmat_metrics.precision.item(),
                'recall': confmat_metrics.recall.item(),
                'tn': confmat_metrics.tn.item(),
                'fp': confmat_metrics.fp.item(),
                'fn': confmat_metrics.fn.item(),
                'tp': confmat_metrics.tp.item(),
                'sup': confmat_metrics.sup.item(),
                'total': confmat_metrics.total.item(),
            })
        confmat_metric_results_df = pl.DataFrame(confmat_metric_results_data)
        del confmat_metric_results_data
        return prob_metric_results_df, confmat_metric_results_df

    @staticmethod
    def _pred_label_by_best_thresholds(
            test_df: pl.DataFrame,
            th_df: pl.DataFrame,
            key: Literal['default', 'f1', 'mcc', 'acc'],
    ):
        folds = np.sort(test_df.select(
            'test_fold').to_series().unique().to_numpy())
        folds_ = np.sort(th_df.select(
            'test_fold').to_series().unique().to_numpy())
        assert len(folds) == len(folds_), f'{folds} != {folds_}'
        assert np.all(folds_ == folds), f'{folds} != {folds_}'

        if key == 'default':
            res_test_df = test_df.with_columns(
                pred_label=pl.col('pred_prob') >= 0.5)
        else:

            pred_probs = test_df.select(
                'pred_prob'
            ).to_series().to_numpy().astype(float, copy=False)
            sample_folds = test_df.select(
                'test_fold'
            ).to_series().to_numpy().astype(int, copy=False)
            pred_labels = np.empty(len(pred_probs), dtype=int)

            sorted_th_df = th_df.sort(key, descending=True)
            for fold in folds:
                fold_th: float = sorted_th_df.filter(
                    pl.col('test_fold') == fold
                ).row(0, named=True)['th']

                fold_indices = sample_folds == fold
                pred_labels[fold_indices] = (
                        pred_probs[fold_indices] >= fold_th
                ).astype(int)
            res_test_df = test_df.with_columns(
                pred_label=pl.Series(pred_labels))
        return res_test_df
