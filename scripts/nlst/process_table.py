#  Copyright (c) 2025.
#  by Yi GU <yi.gu@sinicx.com>,
#  OMRON SINIC X.
#  All rights reserved.
#  This file can not be copied and/or distributed
#  without the express permission of Yi GU.

import polars as pl
import numpy as np
from pathlib import Path
from typing import Sequence, Union
from xmodules.utils import os_utils
from xmodules.utils.typing import TypePathLike
from sklearn.preprocessing import QuantileTransformer, StandardScaler

# -v /Users/ikoku/Documents/research/osx-multimodal/shared_data:/data/share/datasets
# -v /Users/ikoku/Documents/research/osx-multimodal/my_data:/data/docker_home/gu/data
#


def main():
    this_dir = Path(__file__).parent
    output_dir = this_dir / 'out_process_table'
    output_dir.mkdir(parents=False, exist_ok=True)

    data_root = os_utils.format_path_string(r'/data/docker_home/gu/data/nlst')

    # make embedding table
    embedding_sample_df = _make_embedding_info_df(data_root)
    # embedding_sample_df = embedding_sample_df.drop(
    #     ['cancer_in_2', 'cancer_in_1'])

    # process nlst_info
    nlst_info_df = _process_nlst_info(data_root, embedding_sample_df)
    del embedding_sample_df

    # process ctab table
    ctab_df = _process_ctab(data_root, nlst_info_df)
    # ctab_df.write_excel(output_dir / 'processed_ctab.xlsx')

    # process ctabc table
    ctabc_df = _process_ctabc(data_root, nlst_info_df)
    # ctabc_df.write_excel(output_dir / 'processed_ctabc.xlsx')

    # process_prsn table
    prsn_df = _process_prsn(data_root, nlst_info_df)
    # prsn_df.write_excel(output_dir / 'processed_prsn.xlsx')

    # process_screen table
    screen_df = _process_screen(data_root, nlst_info_df)

    dfs = [ctab_df, ctabc_df, prsn_df, screen_df]
    tabular_df = nlst_info_df.clone()
    for df in dfs:
        n1 = len(tabular_df)
        tabular_df = tabular_df.join(
            df,
            on=[
                'patient_id',
                'study_id',
                'series_id',
                'study_yr',
                'cancer_in_1',
                'cancer_in_2',
            ])
        n2 = len(tabular_df)
        assert n1 == n2, f'{n1=}, {n2=}'
    assert not any(col.has_nulls() for col in tabular_df)
    del ctab_df, ctabc_df, prsn_df
    del nlst_info_df

    tabular_df = tabular_df.sort(
        by=['patient_id', 'study_yr', 'study_id', 'series_id'],
        descending=False,
    )

    attributes_columns = {
        'race': 1,  # cat
        'cigsmok': 1, # cat
        'gender': 1, # cat
        'age': 0, # cont
        'sct_ab_desc': 1,  # cat
        'sct_ab_num': 0,  # cont
        'sct_epi_loc': 1,  # cat
        'sct_found_after_comp': 1,  # cat
        'sct_long_dia': 0,  # cont
        'sct_margins': 1,  # cat
        'sct_perp_dia': 0,  # cont
        'sct_pre_att': 1,  # cat
        'sct_slice_num': 0,  # cont
        'sct_ab_code': 1,  # cat
        'sct_ab_attn': 1,  # cat
        'sct_ab_gwth': 1,  # cat
        'sct_ab_invg': 1,  # cat
        'sct_ab_num_c': 0,  # cont
        'sct_ab_preexist': 1,  # cat
        'ct_recon_filter1': 1,  # cat
        'ct_recon_filter2': 1,  # cat
        'ct_recon_filter3': 1,  # cat
        'ct_recon_filter4': 1,  # cat
        'ctdxqual': 1, # cat
        'ctdxqual_artifact': 1, # cat
        'ctdxqual_breath': 1, # cat
        'ctdxqual_graininess': 1,  # cat
        'ctdxqual_inadeqimg': 1,  # cat
        'ctdxqual_motion': 1,  # cat
        'ctdxqual_other': 1,  # cat
        'ctdxqual_resp': 1,  # cat
        'ctdxqual_techpara': 1,  # cat
        'techpara_effmas': 0,  # cont
        'techpara_fov': 0,  # cont
        'techpara_kvp': 0,  # cont
        'techpara_ma': 0,  # cont
    }

    norm_tabular_df = _norm_tabular(tabular_df, attributes_columns)
    norm_tabular_df.write_excel(output_dir / 'norm_tabular.xlsx')

    norm_tabular_df = _norm_tabular(
        tabular_df, attributes_columns, norm='z')
    norm_tabular_df.write_excel(output_dir / 'norm_z_tabular.xlsx')

    key_table_data = []
    for key, is_cat in attributes_columns.items():
        key_values = tabular_df.select([key]).to_series().to_numpy()
        data = {
            'key': key,
            'is_cat': is_cat,
        }
        if is_cat:
            unique_values = np.unique(key_values)
            label_dict = {v: i for i, v in enumerate(unique_values)}
            # tabular_df = tabular_df.with_columns(
            #     pl.col(key).replace(label_dict).alias(key)
            # )
            data['n_uniques'] = len(unique_values)
        else:
            key_values = key_values.astype(np.float64).reshape(-1, 1)
            key_values = QuantileTransformer(
                output_distribution='normal').fit_transform(key_values)
            key_values = key_values.squeeze()
            # tabular_df = tabular_df.with_columns(
            #     pl.Series(key_values).alias(key)
            # )
            data['n_uniques'] = 0
        key_table_data.append(data)
        del data
    # tabular_df.write_excel(output_dir / 'norm_tabular.xlsx')

    key_df = pl.DataFrame(key_table_data)
    del key_table_data
    key_df.write_excel(output_dir / 'tabular_key_table.xlsx')


def _norm_tabular(tabular_df, attributes_columns, norm='quantile'):
    norm_tabular_df = tabular_df.clone()
    key_table_data = []
    for key, is_cat in attributes_columns.items():
        key_values = tabular_df.select([key]).to_series().to_numpy()
        data = {
            'key': key,
            'is_cat': is_cat,
        }
        if is_cat:
            unique_values = np.unique(key_values)
            label_dict = {v: i for i, v in enumerate(unique_values)}
            norm_tabular_df = norm_tabular_df.with_columns(
                pl.col(key).replace(label_dict).alias(key)
            )
            data['n_uniques'] = len(unique_values)
        else:
            key_values = key_values.astype(np.float64).reshape(-1, 1)
            if norm == 'quantile':
                key_values = QuantileTransformer(
                    output_distribution='normal').fit_transform(key_values)
            elif norm == 'z':
                key_values = StandardScaler().fit_transform(key_values)
            else:
                raise NotImplementedError
            key_values = key_values.squeeze()
            norm_tabular_df = norm_tabular_df.with_columns(
                pl.Series(key_values).alias(key)
            )
            data['n_uniques'] = 0
        key_table_data.append(data)
        del data
    return norm_tabular_df



def _make_embedding_info_df(data_root):
    embedding_sample_df_data = []
    embeddings = _load_ct_feats(data_root)
    for i, (filename, sample) in enumerate(embeddings.items()):
        _, pid, study_id, series_id = filename.split('/')
        embedding_sample_df_data.append({
            'patient_id': int(pid),
            'study_id': study_id,
            'series_id': series_id,
            'cancer_in_2': sample['cancer_in_2'],
            'cancer_in_1': sample['cancer_in_1'],
        })
    del embeddings
    embedding_sample_df = pl.DataFrame(embedding_sample_df_data)
    del embedding_sample_df_data
    return embedding_sample_df

def _process_nlst_info(data_root, embedding_sample_df):
    nlst_info_df = pl.read_excel(data_root / 'nlst_info.xlsx')
    nlst_info_df = nlst_info_df.select([
        'patient_id', 'study_id', 'series_id', 'study_date'])
    nlst_info_df = nlst_info_df.with_columns(
        pl.col('study_date').replace({
            '915256800000': 0,
            '946792800000': 1,
            '978415200000': 2
        }).alias('study_yr')
    ).drop('study_date')
    n1 = len(embedding_sample_df)
    nlst_info_df = nlst_info_df.join(
        embedding_sample_df, on=['patient_id', 'study_id', 'series_id']
    )
    n2 = len(nlst_info_df)
    assert n1 == n2, f'{n1=}, {n2=}'

    assert not any(col.has_nulls() for col in nlst_info_df)
    return nlst_info_df


def _process_ctab(data_root, nlst_info_df):
    ctab_df = pl.read_csv(data_root / 'nlst_780_ctab_idc_20210527.csv')
    attributes_columns = [
        'sct_ab_desc',  # cat
        'sct_ab_num',  # cont
        'sct_epi_loc',  # cat
        'sct_found_after_comp',  # cat
        'sct_long_dia',  # cont
        'sct_margins',  # cat
        'sct_perp_dia',  # cont
        'sct_pre_att',  # cat
        'sct_slice_num',  # cont
    ]
    ctab_df = ctab_df.select(
        ['pid', 'study_yr',] + attributes_columns
    ).with_columns(patient_id=pl.col('pid')).drop('pid')
    ctab_df = ctab_df.sort(
        by=['patient_id', 'study_yr', 'sct_ab_desc'],
        descending=False,
    ).unique(['patient_id', 'study_yr'], keep='first')
    n1 = len(nlst_info_df)
    ctab_df = nlst_info_df.join(
        ctab_df, on=['patient_id', 'study_yr'], how='left')
    n2 = len(ctab_df)
    assert n1 == n2, f'{n1=}, {n2=}'

    kwargs = {}
    for attr in attributes_columns:
        kwargs[attr] = pl.col(attr).fill_null(0)
    ctab_df = ctab_df.with_columns(**kwargs)

    assert not any(col.has_nulls() for col in ctab_df)

    return ctab_df

def _process_ctabc(data_root, nlst_info_df):
    ctabc_df = pl.read_csv(data_root / 'nlst_780_ctabc_idc_20210527.csv')
    attributes_columns = [
        'sct_ab_code',  # cat
        'sct_ab_attn',  # cat
        'sct_ab_gwth',  # cat
        'sct_ab_invg',  # cat
        'sct_ab_num',  # cont
        'sct_ab_preexist',  # cat
    ]
    ctabc_df = ctabc_df.select(
        ['pid', 'study_yr',] + attributes_columns
    ).with_columns(
        patient_id=pl.col('pid'),
    ).drop('pid')
    ctabc_df = ctabc_df.sort(
        by=['patient_id', 'study_yr', 'sct_ab_code'],
        descending=False,
    ).unique(['patient_id', 'study_yr'], keep='first')
    n1 = len(nlst_info_df)
    ctabc_df = nlst_info_df.join(
        ctabc_df, on=['patient_id', 'study_yr'], how='left')
    n2 = len(ctabc_df)
    assert n1 == n2, f'{n1=}, {n2=}'

    kwargs = {}
    for attr in attributes_columns:
        kwargs[attr] = pl.col(attr).fill_null(0)

    ctabc_df = ctabc_df.with_columns(**kwargs)

    ctabc_df = ctabc_df.with_columns(
        sct_ab_num_c=pl.col('sct_ab_num')).drop('sct_ab_num')

    assert not any(col.has_nulls() for col in ctabc_df)
    return ctabc_df

def _process_prsn(data_root, nlst_info_df):
    prsn_df = pl.read_csv(data_root / 'nlst_780_prsn_idc_20210527.csv')
    attributes_columns = [
        'race', # cat
        'cigsmok', # cat
        'gender', # cat
        'age', # cont
    ]
    prsn_df = prsn_df.select(
        ['pid', ] + attributes_columns
    ).with_columns(patient_id=pl.col('pid')).drop('pid')
    n1 = len(nlst_info_df)
    prsn_df = nlst_info_df.join(
        prsn_df, on=['patient_id'], how='left')
    n2 = len(prsn_df)
    assert n1 == n2, f'{n1=}, {n2=}'
    prsn_df = prsn_df.with_columns(
        age=pl.col('age') + pl.col('study_yr')
    )
    assert not any(col.has_nulls() for col in prsn_df)
    return prsn_df

def _process_screen(data_root, nlst_info_df):
    screen_df = pl.read_csv(
        data_root / 'nlst_780_screen_idc_20210527.csv')

    attributes_columns = [
        'ct_recon_filter1', # cat
        'ct_recon_filter2',  # cat
        'ct_recon_filter3',  # cat
        'ct_recon_filter4',  # cat
        'ctdxqual', # cat
        'ctdxqual_artifact', # cat
        'ctdxqual_breath', # cat
        'ctdxqual_graininess', # cat
        'ctdxqual_inadeqimg', # cat
        'ctdxqual_motion', # cat
        'ctdxqual_other', # cat
        'ctdxqual_resp', # cat
        'ctdxqual_techpara', # cat
        'techpara_effmas', # cont
        'techpara_fov', # cont
        'techpara_kvp', # cont
        'techpara_ma', # cont
    ]

    screen_df = screen_df.select(
        ['pid', 'study_yr', ] + attributes_columns
    ).with_columns(
        patient_id=pl.col('pid'),
    ).drop('pid')

    n1 = len(nlst_info_df)
    screen_df = nlst_info_df.join(
        screen_df, on=['patient_id', 'study_yr'], how='left')
    n2 = len(screen_df)
    assert n1 == n2, f'{n1=}, {n2=}'

    kwargs = {}
    for attr in attributes_columns:
        kwargs[attr] = pl.col(attr).fill_null(0)
    screen_df = screen_df.with_columns(**kwargs)

    assert not any(col.has_nulls() for col in screen_df)

    return screen_df


def _load_ct_feats(data_root):
    def __load_ct_feats(load_path: Union[TypePathLike, Sequence[TypePathLike]]):
        if isinstance(load_path, str):
            load_path = os_utils.format_path_string(load_path)
        if not isinstance(load_path, Sequence):
            load_path = [load_path]
        load_path = [os_utils.format_path_string(p) for p in load_path]
        load_paths = load_path
        del load_path

        res = {}
        for load_path in load_paths:
            feats_data = np.load(load_path, allow_pickle=True)['arr_0'].item()

            """
            {
                filename: {
                    'embedding': np.ndarray,
                    'cancer_in_2': int,
                    'cancer_in_1': int,
                }
            }
            """

            res.update(feats_data)
        return res

    embeddings = __load_ct_feats([
        data_root / 'nlst_train_with_labels.npz',
        data_root / 'nlst_tune_with_labels.npz',
    ])

    return embeddings


if __name__ == '__main__':
    main()