#  Copyright (c) 2025.
#  by Yi GU <yi.gu@sinicx.com>,
#  OMRON SINIC X.
#  All rights reserved.
#  This file can not be copied and/or distributed
#  without the express permission of Yi GU.


import numpy as np
import shap
from pathlib import Path
import polars as pl
from tqdm import tqdm
import matplotlib.pyplot as plt


from xmodules.utils import os_utils

# -v /Users/ikoku/Documents/research/osx-multimodal/shared_data:/data/share/datasets
# -v /Users/ikoku/Documents/research/osx-multimodal/my_data:/data/docker_home/gu/data
#

def main():
    this_dir = Path(__file__).parent
    output_dir = this_dir / 'out_view_tabular_shap'
    output_dir.mkdir(exist_ok=True, parents=False)

    data_root = os_utils.format_path_string(r'/data/docker_home/gu/data/nlst')
    shap_values_load_path = data_root / 'shap_values.npz'
    tabular_key_df_path = data_root / 'tabular_key_table.xlsx'

    tabular_df = pl.read_excel(data_root / 'norm_tabular.xlsx')
    tabular_key_df = pl.read_excel(tabular_key_df_path)

    shap_values_npz = np.load(shap_values_load_path, allow_pickle=True)
    shap_values = shap_values_npz['shap_values']
    patient_ids = shap_values_npz['patient_ids']
    study_ids = shap_values_npz['study_ids']
    series_ids = shap_values_npz['series_ids']
    feature_keys = shap_values_npz['feature_names'].tolist()
    print(shap_values.shape)
    print(patient_ids.shape)
    print(len(feature_keys), type(feature_keys))
    print(feature_keys[:3])
    del shap_values_npz

    sorted_tabular_df_path = output_dir / 'sorted_tabular.xlsx'
    if sorted_tabular_df_path.exists():
        sorted_tabular_df = pl.read_excel(sorted_tabular_df_path)
    else:
        sorted_tabular_df = []
        for patient_id, study_id, series_id in tqdm(
                zip(patient_ids, study_ids, series_ids),
                total=len(patient_ids)
        ):
            # if patient_id in seen_patient_ids:
            #     continue
            sorted_tabular_df.append(
                tabular_df.filter(
                    (pl.col('patient_id') == patient_id) &
                    (pl.col('study_id') == study_id) &
                    (pl.col('series_id') == series_id)
                )
            )
        sorted_tabular_df = pl.concat(sorted_tabular_df)
        sorted_tabular_df.write_excel(output_dir / 'sorted_tabular.xlsx')
    feature_values = sorted_tabular_df.select(feature_keys).to_numpy()
    print(feature_values.shape)

    alpha = 0.125
    plt.clf()
    shap.summary_plot(
        shap_values[..., 1],
        features=feature_values,
        feature_names=feature_keys,
        alpha=alpha,
        plot_type='dot',
        max_display=20,
        cmap=plt.get_cmap('rainbow')
    )
    plt.savefig(output_dir / 'shap_summary_plot.png')

    feat_shape_values = np.sum(np.abs(shap_values[..., 1]), axis=0)
    feature_order = np.argsort(feat_shape_values)
    sorted_feat_shape_values = feat_shape_values[feature_order]
    print(sorted_feat_shape_values[-10:])

    sorted_feature_keys = [feature_keys[i] for i in feature_order]
    print(feature_keys[-5:])
    print(sorted_feature_keys[-5:])

    tabular_key_with_shap_df = tabular_key_df.join(
        pl.DataFrame({
            'key': sorted_feature_keys,
            'shap_value': sorted_feat_shape_values,
        }),
        on='key',
    )
    print(len(tabular_key_with_shap_df), len(tabular_key_df))
    tabular_key_with_shap_df = tabular_key_with_shap_df.sort(
        by='shap_value', descending=True)
    print(tabular_key_with_shap_df)
    tabular_key_with_shap_df.write_excel(
        output_dir / 'tabular_key_table_with_shap.xlsx')

    categorical_data_count_data = []
    n_feats = len(tabular_key_with_shap_df)
    for i in tqdm(range(1, n_feats + 1)):
        top_df = tabular_key_with_shap_df.top_k(i, by='shap_value')
        n_cats = len(top_df.filter(pl.col('is_cat') == True))
        n_con = len(top_df.filter(pl.col('is_cat') == False))
        assert n_cats + n_con == len(top_df)
        categorical_data_count_data.append({
            'top_k': i,
            'n_cont': n_con,
            'n_cat': n_cats,
        })
    categorical_data_count_df = pl.DataFrame(categorical_data_count_data)
    categorical_data_count_df.write_csv(
        output_dir / 'cat_feature_count.csv')


if __name__ == '__main__':
    main()