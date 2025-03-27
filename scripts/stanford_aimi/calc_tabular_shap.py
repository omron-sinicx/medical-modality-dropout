#  Copyright (c) 2024.
#  by Yi GU <yi.gu@sinicx.com>,
#  OMRON SINIC X.
#  All rights reserved.
#  This file can not be copied and/or distributed
#  without the express permission of Yi GU.

# -v /Users/ikoku/Documents/research/osx-multimodal/shared_data:/data/share/datasets -v /Users/ikoku/Documents/research/osx-multimodal/my_data:/data/docker_home/gu/data -v /Users/ikoku/Documents/research/osx-multimodal/workspace:/data/docker_home/gu/projects/osx-multimodal/workspace

from typing import Union, Any
from pathlib import Path
import polars as pl
import shap
import optuna
import joblib
import json
from sklearn.ensemble import RandomForestClassifier
import sklearn


def main():
    this_dir = Path(__file__).parent
    output_dir = this_dir / 'out_calc_tabular_shap'
    output_dir.mkdir(parents=False, exist_ok=True)

    # shap.initjs()

    info_root = Path('/data/docker_home/gu/data/stanford_aimi')
    tabular_data_root = info_root / 'tabular_data'
    data_split_path = info_root / 'split_data_20241125.json'
    study_load_path = tabular_data_root / 'study.pkl'
    tabular_df_path = tabular_data_root / 'norm_clean_tabular_data.xlsx'

    with data_split_path.open('r') as f:
        data_split = json.load(f)

    study: optuna.Study = joblib.load(study_load_path)
    clf = RandomForestClassifier(
        max_depth=study.best_trial.params['rf_max_depth'],
        n_estimators=study.best_trial.params['rf_n_estimators'],
    )
    del study


    tabular_df = pl.read_excel(tabular_df_path)
    feature_keys = [
        key for key in tabular_df.columns
        if key not in ['study_num', 'label']
    ]
    for fold in data_split:
        train_study_nums = (
            data_split[fold]['train'] + data_split[fold]['val'])
        test_study_nums = data_split[fold]['test']
        train_tabular_df = tabular_df.filter(
            tabular_df['study_num'].is_in(train_study_nums))
        test_tabular_df = tabular_df.filter(
            tabular_df['study_num'].is_in(test_study_nums))
        x_train = train_tabular_df.select(feature_keys).to_numpy()
        y_train = train_tabular_df.select('label').to_numpy().squeeze()

        x_test = test_tabular_df.select(feature_keys).to_numpy()
        y_test = test_tabular_df.select('label').to_numpy().squeeze()

        x_train = x_train.astype(float, copy=False)
        y_train = y_train.astype(float, copy=False)
        x_test = x_test.astype(float, copy=False)
        y_test = y_test.astype(float, copy=False)


        clf: Union[RandomForestClassifier, Any] = sklearn.base.clone(clf)
        clf.fit(x_train, y_train)

        print(x_train.shape)

        y = clf.predict(x_test)
        print(y.shape)
        print(y)
        y = clf.predict_proba(x_test)
        print(y.shape)
        print(y)

        return

        explainer = shap.KernelExplainer(
            clf.predict_proba, shap.sample(x_train, 10))
        shap_values = explainer.shap_values(x_test)
        print(shap_values.shape)
        break
        shap.summary_plot(shap_values, x_test, feature_names=feature_keys)

    pass


if __name__ == '__main__':
    main()