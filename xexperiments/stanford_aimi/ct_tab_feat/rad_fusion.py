#  Copyright (c) 2025.
#  by Yi GU <yi.gu@sinicx.com>,
#  OMRON SINIC X.
#  All rights reserved.
#  This file can not be copied and/or distributed
#  without the express permission of Yi GU.


from pathlib import Path
import tomllib
import toml
import logging
from typing import Optional
from abc import ABC
import polars as pl

from xmodules.environment import Environment
from xmodules.utils.typing import TypePathLike, TypeConfig
from xmodules.utils import os_utils

from ...base_experiment import BaseExperiment
from ...core.models.tabular_classification.tabular_classification import (
    BaseBinaryClassificationTest)

_logger = logging.getLogger(__name__)


class BaseRadFusion(BaseExperiment, ABC):
    def __init__(
            self,
            xenv: Environment,
            temp_dir: Path,
            ct_result_dir: TypePathLike,
            tab_result_dir: TypePathLike,
            ct_table_keys: list,
            tab_table_keys:list,
            ct_result_key: Optional[str] = None,
            tab_result_key: Optional[str] = None,
            n_workers = 8,
    ):
        super().__init__(xenv=xenv, temp_dir=temp_dir)

        self._ct_result_dir = os_utils.format_path_string(ct_result_dir)
        self._tab_result_dir = os_utils.format_path_string(tab_result_dir)
        self._ct_result_key = ct_result_key
        self._tab_result_key = tab_result_key
        self._n_workers = min(n_workers, self._xenv.n_workers)

        assert len(ct_table_keys) > 0
        assert len(tab_table_keys) > 0
        assert (len(ct_table_keys) == len(set(ct_table_keys)))
        assert (len(tab_table_keys) == len(set(tab_table_keys)))
        self._ct_table_keys = ct_table_keys
        self._tab_table_keys = tab_table_keys

        common_keys = []
        for key in ct_table_keys:
            if key in tab_table_keys:
                common_keys.append(key)
        self._common_keys = common_keys
        assert len(self._common_keys) > 0

    def run(self) -> None:
        split_fold = self._xenv.split_fold
        output_dir = self._xenv.output_dir / 'results'
        output_dir.mkdir(parents=False, exist_ok=True)

        val_df = self._infer_dataset('val', allow_mismatch=True)
        test_df = self._infer_dataset('test', allow_mismatch=True)

        val_th_df = BaseBinaryClassificationTest._calc_th_score(
            val_df,
            desc='Calculating thresholds scores',
            n_workers=self._n_workers,
        )

        test_df.write_excel(
            output_dir / f'test_f_f{split_fold}.xlsx')
        val_df.write_excel(
            output_dir / f'val_f_f{split_fold}.xlsx')
        val_th_df.write_excel(
            output_dir / f'val_f_th_f{split_fold}.xlsx')
        calib_test_df, calib_val_df = BaseBinaryClassificationTest._calibrate(
            test_df, val_df)
        calib_val_th_df = BaseBinaryClassificationTest._calc_th_score(
            calib_val_df,
            desc='Calculating thresholds scores',
            n_workers=self._n_workers,
        )
        calib_test_df.write_excel(
            output_dir
            / f'calib_f_test_f{split_fold}.xlsx'
        )
        calib_val_th_df.write_excel(
            output_dir
            / f'calib_f_val_th_f{split_fold}.xlsx'
        )

    def _infer_dataset(self, mode: str, allow_mismatch=False):
        ct_result = self._load_result(
            result_dir=self._ct_result_dir,
            result_key=self._ct_result_key,
            mode=mode
        )
        tab_result = self._load_result(
            result_dir=self._tab_result_dir,
            result_key=self._tab_result_key,
            mode=mode,
        )

        take_keys = self._common_keys + ['pred_prob', 'label']
        assert 'pred_prob' not in self._common_keys
        assert 'label' not in self._common_keys
        ct_result = ct_result.select(
            take_keys
        ).with_columns(
            pred_prob_ct=pl.col('pred_prob')
        ).drop('pred_prob')
        tab_result = tab_result.select(
            take_keys
        ).with_columns(
            pred_prob_tab=pl.col('pred_prob')
        ).drop('pred_prob')

        if (n1 := len(ct_result)) != (n2 := len(tab_result)):
            if allow_mismatch:
                _logger.info(f'{n1} != {n2}, allow mismatch.')
            else:
                raise ValueError(f'{n1} != {n2}')
        result = ct_result.join(
            tab_result, on=self._common_keys, how='inner')
        if not allow_mismatch:
            assert n1 == (n3 := len(result)), f'{n1} != {n3}'
            del n3,
        del n1, n2, ct_result, tab_result

        expre = (pl.col('pred_prob_ct') + pl.col('pred_prob_tab')) / 2
        result = result.with_columns(pred_prob=expre).drop(
            'pred_prob_ct', 'pred_prob_tab')
        return result

    def _load_result(
            self,
            result_dir: Path,
            result_key: Optional[str],
            mode: str
    ) -> pl.DataFrame:
        split_fold = self._xenv.split_fold
        if result_key is None:
            middle = ''
        elif len(result_key) == 0:
            middle = ''
        else:
            assert len(result_key) > 0
            middle = f'_{result_key}'

        result_load_path = (
                result_dir / f'{mode}{middle}_f{split_fold}.xlsx')
        return pl.read_excel(result_load_path)


class SAIMIRadFusion(BaseRadFusion):
    def __init__(
            self,
            xenv: Environment,
            temp_dir: Path,
            ct_result_dir: TypePathLike,
            tab_result_dir: TypePathLike,
            ct_result_key: Optional[str] = None,
            tab_result_key: Optional[str] = None,
            n_workers = 8,
    ):
        super().__init__(
            xenv=xenv,
            temp_dir=temp_dir,
            ct_result_dir=ct_result_dir,
            tab_result_dir=tab_result_dir,
            ct_table_keys=['study_num'],
            tab_table_keys=['study_num'],
            ct_result_key=ct_result_key,
            tab_result_key=tab_result_key,
            n_workers=n_workers,
        )