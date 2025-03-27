#  Copyright (c) 2024.
#  by Yi GU <yi.gu@sinicx.com>,
#  OMRON SINIC X.
#  All rights reserved.
#  This file can not be copied and/or distributed
#  without the express permission of Yi GU.

# -v /Users/ikoku/Documents/research/osx-multimodal/shared_data:/data/share/datasets -v /Users/ikoku/Documents/research/osx-multimodal/my_data:/data/docker_home/gu/data


from pathlib import Path
import polars as pl
from sklearn.model_selection import KFold
import json
import numpy as np


def main():
    this_dir = Path(__file__).parent
    output_dir = this_dir / 'out_cross_val_split'
    save_path = output_dir / 'split_data_20241125.json'

    n_folds = 4
    seed = 831

    my_data_root = Path("/data/docker_home/gu/data/stanford_aimi")
    series_list_load_path = my_data_root / 'series_list.csv'

    series_df = pl.read_csv(series_list_load_path)
    study_ids = series_df.select(['study_num']).to_numpy().squeeze()

    split_data = {}
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for i, (train_idxs, test_idxs) in enumerate(kf.split(study_ids)):
        n_val = round(len(train_idxs) * 0.1)
        val_idxs = train_idxs[-n_val:]
        train_idxs = train_idxs[:-n_val]

        train_study_ids = np.sort(study_ids[train_idxs])
        val_study_ids = np.sort(study_ids[val_idxs])
        test_study_ids = np.sort(study_ids[test_idxs])

        print(f'{i} n train {len(train_study_ids)}.')
        print(f'{i} n val {len(val_study_ids)}.')
        print(f'{i} n test {len(test_study_ids)}.')

        split_data[i] = {
            'train': train_study_ids.tolist(),
            'val': val_study_ids.tolist(),
            'test': test_study_ids.tolist(),
        }

    save_path.parent.mkdir(parents=False, exist_ok=True)
    with save_path.open('w') as f:
        json.dump(split_data, f)

pass


if __name__ == '__main__':
    main()