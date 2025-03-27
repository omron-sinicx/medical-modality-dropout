#  Copyright (c) 2025.
#  by Yi GU <yi.gu@sinicx.com>,
#  OMRON SINIC X.
#  All rights reserved.
#  This file can not be copied and/or distributed
#  without the express permission of Yi GU.

from pathlib import Path
import polars as pl
from sklearn.model_selection import KFold
import json
import numpy as np

from xmodules.utils import os_utils

from process_table import _make_embedding_info_df, _load_ct_feats

# -v /Users/ikoku/Documents/research/osx-multimodal/shared_data:/data/share/datasets
# -v /Users/ikoku/Documents/research/osx-multimodal/my_data:/data/docker_home/gu/data
#


def main():
    this_dir = Path(__file__).parent
    output_dir = this_dir / 'out_cross_val_split'
    save_path = output_dir / 'split_data_20250113.json'

    n_folds = 4
    seed = 831

    data_root = os_utils.format_path_string(r'/data/docker_home/gu/data/nlst')

    # make embedding table
    embedding_sample_df = _make_embedding_info_df(data_root)

    unique_patient_ids = embedding_sample_df.select(
        'patient_id').unique().to_numpy().squeeze()
    print(f'unique_patient_ids {len(unique_patient_ids)}')

    split_data = {}
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for i, (train_idxs, test_idxs) in enumerate(kf.split(unique_patient_ids)):
        n_val = round(len(train_idxs) * 0.1)
        val_idxs = train_idxs[-n_val:]
        train_idxs = train_idxs[:-n_val]

        train_patient_ids = np.sort(unique_patient_ids[train_idxs])
        val_patient_ids = np.sort(unique_patient_ids[val_idxs])
        test_patient_ids = np.sort(unique_patient_ids[test_idxs])

        train_np1 = len(
            embedding_sample_df.filter(
                pl.col('patient_id').is_in(train_patient_ids)
            ).filter(pl.col('cancer_in_1') == True)
        )
        train_np2 = len(
            embedding_sample_df.filter(
                pl.col('patient_id').is_in(train_patient_ids)
            ).filter(pl.col('cancer_in_2') == True)
        )

        val_np1 = len(
            embedding_sample_df.filter(
                pl.col('patient_id').is_in(val_patient_ids)
            ).filter(pl.col('cancer_in_1') == True)
        )
        val_np2 = len(
            embedding_sample_df.filter(
                pl.col('patient_id').is_in(val_patient_ids)
            ).filter(pl.col('cancer_in_2') == True)
        )

        test_np1 = len(
            embedding_sample_df.filter(
                pl.col('patient_id').is_in(test_patient_ids)
            ).filter(pl.col('cancer_in_1') == True)
        )
        test_np2 = len(
            embedding_sample_df.filter(
                pl.col('patient_id').is_in(test_patient_ids)
            ).filter(pl.col('cancer_in_2') == True)
        )

        print(
            f'{i} n train {len(train_patient_ids)}. {train_np1=}, {train_np2=}.')
        print(
            f'{i} n val {len(val_patient_ids)}. {val_np1=}, {val_np2=}.')
        print(
            f'{i} n test {len(test_patient_ids)}. {test_np1=}, {test_np2=}.')

        split_data[i] = {
            'train': train_patient_ids.tolist(),
            'val': val_patient_ids.tolist(),
            'test': test_patient_ids.tolist(),
        }

    save_path.parent.mkdir(parents=False, exist_ok=True)
    with save_path.open('w') as f:
        json.dump(split_data, f)

if __name__ == '__main__':
    main()
