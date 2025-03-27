#  Copyright (c) 2024.
#  by Yi GU <yi.gu@sinicx.com>,
#  OMRON SINIC X.
#  All rights reserved.
#  This file can not be copied and/or distributed
#  without the express permission of Yi GU.

# -v /Users/ikoku/Documents/research/osx-multimodal/shared_data:/shared_data -v /Users/ikoku/Documents/research/osx-multimodal/my_data:/my_data

from pathlib import Path
import pickle
import polars as pl

# -v /Users/ikoku/Documents/research/osx-multimodal/shared_data:/data/share/datasets -v /Users/ikoku/Documents/research/osx-multimodal/my_data:/data/docker_home/gu/data


def main():
    this_dir = Path(__file__).parent
    output_dir = this_dir / 'out_unpickle_series_list'
    save_path = output_dir / 'series_list.csv'
    my_data_root = Path("/data/docker_home/gu/data/stanford_aimi")
    series_list_load_path = my_data_root / 'series_list.pkl'

    with series_list_load_path.open('rb') as f:
        series_list = pickle.load(f)

    res = []
    for series in series_list:
        pe_idxs = ''
        if len(series.pe_idxs) > 0:
            pe_idxs = set(int(i) for i in series.pe_idxs)
            n_pe_idxs = len(pe_idxs)
            pe_idxs = list(sorted(pe_idxs))
            pe_idxs = ','.join([str(i) for i in pe_idxs])
            if n_pe_idxs != len(series.pe_idxs):
                print(f'Warning: {n_pe_idxs} != {len(series.pe_idxs)}')
        else:
            n_pe_idxs = 0

        data = {
            'study_num': series.study_num,
            'slice_thickness': series.slice_thickness,
            'is_positive': series.is_positive,
            'num_slices': series.num_slices,
            'pe_idxs': pe_idxs,
            'n_pe_idxs': n_pe_idxs,
            'phase': series.phase,
            'type': series.type,
            # 'age': series.age,
            # 'is_smoker': series.is_smoker,
            # 'race': series.race,
            # 'sex': series.sex
        }
        res.append(data)
    res = pl.DataFrame(res)
    res = res.sort(by='study_num')

    n_train = len(res.filter(pl.col('phase') == 'train'))
    n_val = len(res.filter(pl.col('phase') == 'test'))
    n_test = len(res.filter(pl.col('phase') == 'test'))
    n_total = len(res)

    print(
        f'n_train: {n_train} ({n_train/n_total:.2f}), '
        f'n_val: {n_val} ({n_val/n_total:.2f}), '
        f'n_test: {n_test} ({n_test/n_total:.2f})')

    save_path.parent.mkdir(parents=False, exist_ok=True)
    res.write_csv(save_path)


if __name__ == '__main__':
    main()