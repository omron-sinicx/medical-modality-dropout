#  Copyright (c) 2024.
#  by Yi GU <yi.gu@sinicx.com>,
#  OMRON SINIC X.
#  All rights reserved.
#  This file can not be copied and/or distributed
#  without the express permission of Yi GU.
import json

import h5py
from typing import Union, Optional, Tuple
from pathlib import Path
import polars as pl
import numpy as np

from xmodules.multiprocessing_agent import MultiProcessingAgent
from xmodules.welford import Welford
from xmodules.environment import Environment
from xmodules.utils.typing import TypePathLike
from xmodules.utils import os_utils


from ..base_experiment import BaseExperiment


class CalcCTStatistics(BaseExperiment):
    def __init__(
            self,
            xenv: Environment,
            temp_dir: Path,
            info_root: TypePathLike = '/data/docker_home/gu/data/stanford_aimi',
            n_workers: int = 4,
            multiprocessing_context=None,
    ):
        super(CalcCTStatistics, self).__init__(
            xenv, temp_dir)
        self._info_root = os_utils.format_path_string(info_root)
        self._n_workers = min(
            n_workers, self._xenv.n_workers)
        self._multiprocessing_context = multiprocessing_context

    def run(self) -> None:
        series_list_load_path = self._info_root / 'series_list.csv'
        series_df = pl.read_csv(series_list_load_path)
        study_ids = series_df.select(['study_num']).to_numpy().squeeze()
        ct_hdf5_path = self._info_root / 'ct_data.hdf5'

        save_path = self._xenv.output_dir / 'ct_statistics.json'

        args = []
        for study_id in study_ids:
            args.append((ct_hdf5_path, study_id))

        iterator = MultiProcessingAgent(
            contex=self._multiprocessing_context).run(
            args=args,
            func=self._load_and_calc,
            n_workers=self._n_workers,
            total=len(args),
            mininterval=30,
            maxinterval=60,
            desc='Calculating',
        )

        welford: Optional[Welford] = None
        min_val = None
        max_val = None
        for min_, max_, w in iterator:
            if welford is None:
                min_val = min_
                max_val = max_
                welford = w
                continue
            min_val = min(min_val, min_)
            max_val = max(max_val, max_)
            welford = welford.merge(w)
        data = {
            'min': min_val,
            'max': max_val,
            'mean': welford.mean,
            'std': welford.std_s,
        }

        with save_path.open('w') as f:
            json.dump(data, f)


    @staticmethod
    def _load_and_calc(
            ct_hdf5_path: Path, study_id: Union[str, int]
    ) -> Tuple[float, float, Welford]:
        study_id = str(study_id)
        with h5py.File(ct_hdf5_path, 'r') as f:
            ct_data = f[study_id][:]
        ct_data = ct_data.astype(np.float64)
        ct_data = ct_data.clip(-1024, 1024)
        ct_data = ct_data.flatten()
        return (
            float(ct_data.min()),
            float(ct_data.max()),
            Welford(ct_data),
        )

