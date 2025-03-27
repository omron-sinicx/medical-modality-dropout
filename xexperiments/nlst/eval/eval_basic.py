#  Copyright (c) 2025.
#  by Yi GU <yi.gu@sinicx.com>,
#  OMRON SINIC X.
#  All rights reserved.
#  This file can not be copied and/or distributed
#  without the express permission of Yi GU.

import logging
from typing import override, Tuple, Optional, List, Literal, Union
import polars as pl
from pathlib import Path
from collections import defaultdict

from xmodules.environment import Environment
from xmodules.utils import os_utils
from xmodules.utils.typing import  TypePathLike
from xmodules.multiprocessing_agent import MultiProcessingAgent

from ...base_experiment import BaseExperiment

_logger = logging.getLogger(__name__)

from ...stanford_aimi.eval.eval_penet import (
    EvalPENet,
)


class EvalBasic(BaseExperiment):
    @override
    def __init__(
            self,
            xenv: Environment,
            temp_dir: Path,
            data_root: TypePathLike,
            method_test_dir: Path,
            n_workers: int = 8,
            scan_file_keys: Optional[List[str]] = None,
    ) -> None:
        super().__init__(xenv=xenv, temp_dir=temp_dir)
        self._method_test_dir = os_utils.format_path_string(
            method_test_dir)
        self._n_workers = min(n_workers, self._xenv.n_workers)
        if scan_file_keys is None:
            scan_file_keys = ['']

        self._scan_file_keys = scan_file_keys
        data_root = os_utils.format_path_string(data_root)

        patient_table = pl.read_excel(
            data_root / 'norm_tabular.xlsx',
        ).select(
            ['patient_id', 'study_id', 'series_id'],
        ).with_columns(
            patient_id=pl.col('patient_id').cast(pl.String),
        )
        self._patient_table = patient_table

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
        for run_name, setting_name, results_dir in EvalPENet._scan_results(
                self._method_test_dir):
            iter_scan_a_method = EvalPENet._scan_a_method(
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
                    self._patient_table,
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


    @classmethod
    def _load_and_evaluate_a_mode(
            cls,
            m_id: str,
            results_dir: Path,
            test_file_prefix: str,
            th_file_prefix: str,
            folds: List[int],
            patient_table: pl.DataFrame,
    ) -> Tuple[pl.DataFrame, pl.DataFrame]:

        test_dfs = []
        th_dfs = []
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

        test_df = pl.concat(test_dfs)
        th_df = pl.concat(th_dfs)

        n1 = len(test_df)
        test_df = test_df.join(
            patient_table,
            on=['patient_id', 'series_id', 'study_id'],
            how='inner',
        )
        n2 = len(test_df)
        assert n1 == n2, (n1, n2)

        pack = EvalPENet._evaluate_a_mode(test_df, th_df)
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
            pack = EvalPENet._evaluate_a_mode(fold_test_df, fold_th_df)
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
                'precision', 'recall', 'tn', 'fp', 'fn', 'tp', 'sup', 'total'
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
