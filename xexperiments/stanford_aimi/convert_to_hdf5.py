#  Copyright (c) 2024.
#  by Yi GU <yi.gu@sinicx.com>,
#  OMRON SINIC X.
#  All rights reserved.
#  This file can not be copied and/or distributed
#  without the express permission of Yi GU.

import h5py
from pathlib import Path
import polars as pl
import numpy as np

from xmodules.tqdm import tqdm
from xmodules.environment import Environment
from xmodules.utils.typing import TypePathLike
from xmodules.utils import os_utils

from ..base_experiment import BaseExperiment


class ConvertToHDF5(BaseExperiment):
    def __init__(
            self,
            xenv: Environment,
            temp_dir: Path,
            ct_root: TypePathLike = '/data/share/datasets/stanford AIMI',
            info_root: TypePathLike = '/data/docker_home/gu/data/stanford_aimi',
    ):
        super(ConvertToHDF5, self).__init__(
            xenv, temp_dir)
        self._ct_root = os_utils.format_path_string(ct_root)
        self._info_root = os_utils.format_path_string(info_root)


    def run(self):
        series_list_load_path = self._info_root / 'series_list.csv'
        series_df = pl.read_csv(series_list_load_path)
        study_ids = series_df.select(['study_num']).to_numpy().squeeze()

        save_path = self._xenv.output_dir / 'ct_data.hdf5'

        args = []
        iterator = tqdm(
            os_utils.scan_dirs_for_folder(self._ct_root),
            desc='Scanning'
        )
        for group_folder_entry in iterator:
            for ct_entry in os_utils.scan_dirs_for_file(
                    group_folder_entry.path):
                ct_file_name = ct_entry.name
                study_id, ext = ct_file_name.split('.')
                assert int(study_id) in study_ids
                args.append((str(study_id), ct_entry.path))

        hdf5_fh = h5py.File(save_path, 'a')
        iterator = tqdm(
            args, total=len(args),
            mininterval=30,
            maxinterval=60,
            desc='Converting'
        )
        for study_id, ct_path in iterator:
            ct = np.load(ct_path)
            hdf5_fh.create_dataset(
                study_id, data=ct, dtype='i2', chunks=True)

        hdf5_fh.close()

        pass