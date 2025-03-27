#  Copyright (c) 2024.
#  by Yi GU <yi.gu@sinicx.com>,
#  OMRON SINIC X.
#  All rights reserved.
#  This file can not be copied and/or distributed
#  without the express permission of Yi GU.

# -v /Users/ikoku/Documents/research/osx-multimodal/shared_data:/data/share/datasets -v /Users/ikoku/Documents/research/osx-multimodal/my_data:/data/docker_home/gu/data -v /Users/ikoku/Documents/research/osx-multimodal/workspace:/data/docker_home/gu/projects/osx-multimodal/workspace

import numpy as np
import copy
import polars as pl
from pathlib import Path
from typing import List, Union, Dict
import json
import sklearn
from sklearn.preprocessing import QuantileTransformer
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import KFold
import optuna
import functools
import shap

from xmodules.tqdm import tqdm
from xmodules.multiprocessing_agent import MultiProcessingAgent


def main():
    return
    this_dir = Path(__file__).parent
    output_dir = this_dir / 'out_format_tabular_data'
    use_cache = True

    data_root = Path("/data/share/datasets/stanford AIMI")
    info_root = Path("/data/docker_home/gu/data/stanford_aimi")
    random_state = 831

    with (info_root / 'split_data_20241125.json').open('r') as f:
        fold_split_setting = json.load(f)

    if use_cache:
        formated_tabular_df = pl.read_excel(
            output_dir / 'tabular_data.xlsx')
        tabular_key_tabel_df = pl.read_excel(
            output_dir / 'tabular_keys.xlsx')
        clean_formated_tabular_df = pl.read_excel(
            output_dir / 'clean_tabular_data.xlsx')
        clean_tabular_key_tabel_df = pl.read_excel(
            output_dir / 'clean_tabular_keys.xlsx')
        norm_clean_tabular_df = pl.read_excel(
            output_dir / 'norm_clean_tabular_keys.xlsx')
    else:
        series_df = pl.read_csv(
            info_root / 'series_list.csv').select(['study_num'])
        tabular_file_names = [
            'Demographics.csv',
            'ICD.csv',
            'INP_MED.csv',
            'LABS.csv',
            'OUT_MED.csv',
            'Vitals.csv',
        ]

        tabular_df = _read_tabular_table(
            [data_root / file_name for file_name in tabular_file_names],
            data_root / 'Labels.csv',
        )
        n1 = len(tabular_df)
        tabular_df = tabular_df.join(series_df, on='study_num', how='inner')
        n2 = len(tabular_df)
        assert n2 == len(series_df), \
            f'Failed to join: {n1} -> {n2}. {len(series_df)}.'
        del series_df

        pack = _format_tabular_data(tabular_df)
        formated_tabular_df, tabular_key_tabel_df = pack
        del pack

        output_dir.mkdir(parents=False, exist_ok=True)
        formated_tabular_df.write_excel(
            output_dir / 'tabular_data.xlsx')
        tabular_key_tabel_df.write_excel(
            output_dir / 'tabular_keys.xlsx')

        pack = _remove_duplicated_columns(
            formated_tabular_df, tabular_key_tabel_df)
        clean_formated_tabular_df, clean_tabular_key_tabel_df = pack
        clean_formated_tabular_df.write_excel(
            output_dir / 'clean_tabular_data.xlsx')
        clean_tabular_key_tabel_df.write_excel(
            output_dir / 'clean_tabular_keys.xlsx')

        norm_clean_tabular_df = _normalize_continuous_features(
            clean_formated_tabular_df, clean_tabular_key_tabel_df)
        norm_clean_tabular_df.write_excel(
            output_dir / 'norm_clean_tabular_keys.xlsx')

    _get_best_clf(
        norm_clean_tabular_df,
        n_trails=100,
        cv=5,
        n_jobs=16,
        random_state=random_state,
    )

def _get_best_clf(
        norm_clean_tabular_df: pl.DataFrame,
        n_trails=100, cv=5, n_jobs=8, random_state=831):
    feature_keys = [
        key for key in norm_clean_tabular_df.columns
        if key not in ['study_num', 'label']
    ]

    x_values = norm_clean_tabular_df.select(feature_keys).to_numpy()
    y_values = norm_clean_tabular_df.select('label').to_numpy().squeeze()

    study = optuna.create_study(direction="maximize")
    optim_fun = functools.partial(
        _optuna_objective,
        x_values=x_values, y_values=y_values,
        cv=cv, n_jobs=None, random_state=random_state,
    )
    study.optimize(
        optim_fun, n_trials=n_trails, show_progress_bar=True, n_jobs=n_jobs)
    return study.best_trial

def _optuna_objective(
        trial, x_values, y_values, cv=5, n_jobs=8, random_state=831):

    classifier_name = trial.suggest_categorical(
        "classifier", ["SVC", "RandomForest"])
    if classifier_name == "SVC":
        svc_c = trial.suggest_float("svc_c", 1e-5, 1e10, log=True)
        classifier_obj = SVC(
            C=svc_c,
            kernel='linear',
            gamma="auto",
            random_state=random_state,
        )
    else:
        rf_max_depth = trial.suggest_int("rf_max_depth", 2, 32, log=True)
        classifier_obj = RandomForestClassifier(
            max_depth=rf_max_depth,
            n_estimators=10,
            random_state=random_state,
        )

    score = sklearn.model_selection.cross_val_score(
        classifier_obj, x_values, y_values,
        n_jobs=n_jobs,
        cv=KFold(n_splits=cv, shuffle=True, random_state=random_state),
        scoring='roc_auc',
        verbose=True,
    )
    accuracy = score.mean()
    return accuracy



def _get_fold_shap_values(
        norm_clean_tabular_df: pl.DataFrame,
        fold,
        clean_tabular_key_tabel_df: pl.DataFrame,
        fold_split_setting: Dict[str, Dict],
        random_state=831,
):

    feature_keys = [
        key for key in norm_clean_tabular_df.columns
        if key not in ['study_num', 'label']
    ]

    train_study_nums = (
            fold_split_setting[str(fold)]['train']
            + fold_split_setting[str(fold)]['val']
    )
    test_study_nums = fold_split_setting[str(fold)]['test']

    train_df = norm_clean_tabular_df.filter(
        pl.col('study_num').is_in(train_study_nums))
    test_df = norm_clean_tabular_df.filter(
        pl.col('study_num').is_in(test_study_nums))
    del train_study_nums, test_study_nums

    x_train = train_df.select(feature_keys).to_numpy()
    y_train = train_df.select('label').to_numpy().squeeze()

    x_test = test_df.select(feature_keys).to_numpy()
    y_test = test_df.select('label').to_numpy().squeeze()

    clf = SVC(kernel="linear", C=0.025, random_state=random_state)
    clf.fit(x_train, y_train)


def _normalize_continuous_features(
        clean_formated_tabular_df: pl.DataFrame,
        clean_tabular_key_tabel_df: pl.DataFrame):
    category_keys = set()
    for row in clean_tabular_key_tabel_df.iter_rows(named=True):
        if row['is_categorical']:
            category_keys.add(row['key'])

    feature_keys = [
        key for key in clean_formated_tabular_df.columns
        if key not in ['study_num', 'label']
    ]
    continuous_key_indices = [
        i for i in range(len(feature_keys))
        if feature_keys[i] not in category_keys
    ]

    features = clean_formated_tabular_df.select(
        feature_keys).to_numpy().astype(np.float64)
    features[:, continuous_key_indices] = QuantileTransformer(
        output_distribution='normal').fit_transform(
        features[:, continuous_key_indices])

    normalized_df = copy.deepcopy(clean_formated_tabular_df)
    for key_indix in continuous_key_indices:
        key = feature_keys[key_indix]
        normalized_df.with_columns(
            pl.Series(features[:, key_indix]).alias(key))
    return normalized_df



def _read_tabular_table(
        read_paths: List[Path],
        label_read_path: Path) -> pl.DataFrame:
    tabular_df = None
    for read_path in read_paths:
        dataframe = _read_a_tabular_table(read_path)
        if tabular_df is None:
            tabular_df = dataframe
        else:
            columns1 = [
                key for key in tabular_df.columns if key != 'study_num']
            columns2 = [
                key for key in dataframe.columns if key != 'study_num']

            for key in columns2:
                assert key not in columns1, f'Duplicated key: {key}'
            n1 = len(tabular_df)
            tabular_df = tabular_df.join(
                dataframe, on='study_num', how='inner')
            n2 = len(tabular_df)
            print(f'{n1} -> {n2}')
            assert n2 >= 1837, f'Failed to join: {n1} -> {n2}'

    tabular_df = tabular_df.join(
        _read_label_table(label_read_path),
        on='study_num', how='inner')
    return tabular_df

def _format_tabular_data(
        tabular_df: pl.DataFrame):
    ignore_keys = [
        'DISEASES OF PULMONARY CIRCULATION:frequency',
        'DISEASES OF PULMONARY CIRCULATION:presence',
        'study_num',
        'label'
    ]
    tabular_keys = [
        key for key in tabular_df.columns if key not in ignore_keys]
    tabular_keys = list(sorted(tabular_keys))

    tabular_key_tabel_data = []
    formated_tabular_df = copy.deepcopy(tabular_df.select('study_num', 'label'))

    for key in tqdm(tabular_keys, total=len(tabular_keys)):
        if key in ['study_num', 'label']:
            continue
        if key in ignore_keys:
            print('ignore key:', key)
            continue
        values = tabular_df.select(key).to_series().to_numpy()

        if np.all(np.round(values) == values):
            # Discrete values
            data_type = 'discrete'
            values = values.astype(int)
            unique_values = np.sort(np.unique(values))
            n_uniques = len(unique_values)

            if n_uniques == 1:
                print(
                    f'Discrete {key} has only 1 unique value of {values[0]}. '
                    f'Ignored.')
                continue

            unique_values = ','.join(
                str(i) for i in unique_values)

            if key.lower().endswith('frequency'):
                is_categorical = False
            elif key.lower().endswith('frequeny'):
                is_categorical = False
            elif key.lower().endswith('presence'):
                is_categorical = True
            elif key.lower().endswith('binary'):
                is_categorical = True
            else:
                if values.max() == n_uniques - 1:
                    is_categorical = True
                else:
                    is_categorical = False
        else:
            data_type = 'continuous'
            values = values.astype(float)
            if np.all(values[0] == values) or values.std() <= 1e-6:
                print(
                    f'Continuous {key} has only 1 unique value of {values[0]}. '
                    f'Ignored.')
                continue

            unique_values = ''  # Not applicable
            n_uniques = -1  # Not applicable
            is_categorical = False
        formated_tabular_df = formated_tabular_df.with_columns(
            pl.Series(values).alias(key))

        tabular_key_tabel_data.append({
            'key': key,
            'data_type': data_type,
            'n_uniques': n_uniques,
            'is_categorical': is_categorical,
            'unique_values': unique_values,
        })

    tabular_key_tabel_df = pl.DataFrame(tabular_key_tabel_data)
    return formated_tabular_df, tabular_key_tabel_df


def _remove_duplicated_columns(
        formated_tabular_df: pl.DataFrame,
        tabular_key_tabel_df: pl.DataFrame):
    tabular_keys = [
        key for key in formated_tabular_df.columns
        if key not in ['study_num', 'label']
    ]
    tabular_keys = list(sorted(tabular_keys))
    duplicated_columns = _calc_duplication_column_table(
        formated_tabular_df, tabular_keys, 16)
    del tabular_keys

    resolved_keys = set()
    clean_formated_tabular_df = copy.deepcopy(formated_tabular_df)
    clean_tabular_key_tabel_df = copy.deepcopy(tabular_key_tabel_df)
    # remove duplicated columns
    for target_key, duplicated_keys in duplicated_columns.items():
        if target_key in resolved_keys:
            continue
        all_keys = [target_key] + duplicated_keys
        frequency_key = None
        for key in all_keys:
            if key.lower().endswith('frequency'):
                frequency_key = key
            elif key.lower().endswith('frequeny'):
                frequency_key = key
        if frequency_key is not None:
            keep_key = frequency_key
        else:
            keep_key = all_keys[0]

        drop_keys = [key for key in all_keys if key != keep_key]

        for key in all_keys:
            if key == keep_key:
                continue
        clean_formated_tabular_df = clean_formated_tabular_df.drop(drop_keys)
        clean_tabular_key_tabel_df = clean_tabular_key_tabel_df.filter(
            ~pl.col('key').is_in(drop_keys))

        for key in all_keys:
            resolved_keys.add(key)

    return clean_formated_tabular_df, clean_tabular_key_tabel_df


def _calc_duplication_column_table(
        data_df: pl.DataFrame, target_keys: List[str], n_workers=8
) -> Dict[str, List[str]]:

    args = [(data_df, key) for key in target_keys]
    iterator = MultiProcessingAgent().run(
        args=args,
        func=_get_duplicated_columns,
        n_workers=n_workers,
        desc='Calculating duplicated columns',
    )
    res = {}
    for target_key, duplicated_keys in zip(target_keys, iterator):
        if len(duplicated_keys) == 0:
            continue
        res[target_key] = duplicated_keys

    return res


def _get_duplicated_columns(
        data_df: pl.DataFrame, target_key: str):
    columns = data_df.columns
    target_values = data_df.select(target_key).to_series().to_numpy()
    res = []
    for source_key in columns:
        if source_key == target_key:
            continue
        source_values = data_df.select(
            source_key).to_series().to_numpy()
        if np.all(target_values == source_values):
            res.append(source_key)
    return res


def _read_a_tabular_table(read_path: Path) -> pl.DataFrame:
    res = pl.read_csv(read_path)
    if 'split' in res.columns:
        res = res.drop('split')
    for key in list(res.columns):
        if key.startswith('Unnamed:') or key.startswith('nan:'):
            res = res.drop(key)
        elif key == 'nan':
            res = res.drop(key)
    res = res.with_columns(
        study_num=pl.col('idx').cast(pl.Int64)).drop('idx')
    res = res.unique()
    res = res.sort(by='study_num')
    return res

def _read_label_table(read_path: Path) -> pl.DataFrame:
    res = pl.read_csv(read_path)
    res = res.with_columns(
        study_num=pl.col('idx').cast(pl.Int64)).drop('idx')
    res = res.select(['study_num', 'label'])
    res = res.sort(by='study_num')
    return res


if __name__ == '__main__':
    main()