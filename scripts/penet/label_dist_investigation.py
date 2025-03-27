#  Copyright (c) 2024.
#  by Yi GU <yi.gu@sinicx.com>,
#  OMRON SINIC X.
#  All rights reserved.
#  This file can not be copied and/or distributed
#  without the express permission of Yi GU.

# -v /Users/ikoku/Documents/research/osx-multimodal/shared_data:/data/share/datasets -v /Users/ikoku/Documents/research/osx-multimodal/my_data:/data/docker_home/gu/data

from pathlib import Path
import polars as pl
import json
import numpy as np
import numpy.typing as npt
from typing import Dict, Any


def main():
    this_dir = Path(__file__).parent
    output_dir = this_dir / 'out_label_dist_investigation'
    save_path = output_dir / 'label_dist.csv'

    my_data_root = Path("/data/docker_home/gu/data/stanford_aimi")
    series_list_load_path = my_data_root / 'series_list.csv'
    cross_val_load_path = my_data_root / 'split_data_20241125.json'

    series_df = pl.read_csv(series_list_load_path)
    with cross_val_load_path.open('rb') as f:
        cross_val_split = json.load(f)

    series_df = series_df.select(['study_num', 'is_positive', 'n_pe_idxs', 'phase'])
    series_df = series_df.with_columns(
        ct_label=pl.col('is_positive'),
        ct_derived_label=pl.col('n_pe_idxs') > 0,
    ).drop('is_positive', 'n_pe_idxs')

    series_df.write_csv(output_dir / 'series_labels.csv')

    split_settings = {}
    split_settings['default'] = _get_default_split_setting(series_df)
    split_settings = {
        **split_settings, **_get_cross_val_split(cross_val_split)}

    res_data = []
    for setting, setting_split in split_settings.items():
        for phase, ids in setting_split.items():
            phase_df = series_df.filter(pl.col('study_num').is_in(ids))

            pos_cond = pl.col('ct_label') == True
            neg_cond = pl.col('ct_label') == False

            cor_pos_cond = pl.col('ct_derived_label') == True
            cor_neg_cond = pl.col('ct_derived_label') == False

            n_samples = len(phase_df)
            n_poss = len(phase_df.filter(pos_cond))
            n_negs = len(phase_df.filter(neg_cond))

            n_cor_poss = len(phase_df.filter(cor_pos_cond))
            n_cor_negs = len(phase_df.filter(cor_neg_cond))

            n_matched_poss = len(
                phase_df.filter(pos_cond & cor_pos_cond))
            n_matched_negs = len(
                phase_df.filter(neg_cond & cor_neg_cond))
            n_unmatched = len(
                phase_df.filter(
                    pos_cond & cor_neg_cond
                    | cor_pos_cond & neg_cond
                )
            )

            res_data.append({
                'setting': setting,
                'phase': phase,
                'n_positives_patient': n_poss,
                'n_negatives_patient': n_negs,
                'n_positives_ct': n_cor_poss,
                'n_negatives_ct': n_cor_negs,
                'n_matched_positives': n_matched_poss,
                'n_matched_negatives': n_matched_negs,
                'n_mismatched': n_unmatched,
                'n_samples': n_samples,
            })
    res_df = pl.DataFrame(res_data)
    del res_data

    save_path.parent.mkdir(parents=False, exist_ok=True)
    res_df.write_csv(save_path)


def _get_default_split_setting(series_df: pl.DataFrame):
    res = {}
    for phase in ['train', 'val', 'test']:
        ids = series_df.filter(pl.col('phase') == phase)
        res[phase] = ids.to_series().to_numpy()
    return res


def _get_cross_val_split(
        cross_val_data: Dict) -> Dict[str, Dict[str, npt.NDArray]]:
    res = {}
    for i, fold_split in cross_val_data.items():
        fold_res = {}
        for phase, ids in fold_split.items():
            fold_res[phase] = np.asarray(ids)
        res[f'fold_{i}'] = fold_res
    return res

if __name__ == '__main__':
    main()