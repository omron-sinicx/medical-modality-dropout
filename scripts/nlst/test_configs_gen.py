#  Copyright (c) 2025.
#  by Yi GU <yi.gu@sinicx.com>,
#  OMRON SINIC X.
#  All rights reserved.
#  This file can not be copied and/or distributed
#  without the express permission of Yi GU.

from xmodules.utils import os_utils
from xmodules.utils.typing import TypeConfig
import toml
import tomllib
from pathlib import Path


def main():
    train_root = r'/win\scallop\user\koku\projects\osx_multimodal\workspace\nlst\cancer_in_1\ct_tab_feats_classification\train'
    test_root = r'/win\scallop\user\koku\projects\osx_multimodal\workspace\nlst\cancer_in_1\ct_tab_feats_classification\test'

    train_root = os_utils.format_path_string(train_root)
    test_root = os_utils.format_path_string(test_root)

    for train_run_entry in os_utils.scan_dirs_for_folder(train_root):
        train_run_dir = Path(train_run_entry.path)
        train_run_name = train_run_entry.name
        print(f'Processing {train_run_name}')

        train_config = _load_config(train_run_dir / 'config.toml')
        classifier_config = train_config['model_config']['classifier_config']

        test_run_dir = test_root / train_run_name
        test_run_dir.mkdir(parents=False, exist_ok=True)

        test_base_config = dict(
            base='../base_config_test.toml',
            product_load_dir=str((train_run_dir / 'output')),
            model_config=dict(
                classifier_config=classifier_config,
            )
        )

        test_base_config_path = (
                test_run_dir / f'base_{train_run_name}_config.toml')
        with test_base_config_path.open('w') as f:
            toml.dump(test_base_config, f)

        for prefix in ['a_auroc', 'b_auroc', 'f_auroc']:
            test_setting_dir = test_run_dir / prefix
            test_setting_dir.mkdir(parents=False, exist_ok=True)
            config = dict(
                base=f'../base_{train_run_name}_config.toml',
                product_load_prefix=f'best_{prefix}'
            )
            with(test_setting_dir / 'config.toml').open('w') as f:
                toml.dump(config, f)
    pass


def _load_config(conf_path: Path) -> TypeConfig:
    configs = []
    with open(conf_path, 'rb') as f:
        conf = tomllib.load(f)
    configs.append(conf)

    while conf.get('base', None) is not None:
        conf_path = conf_path.parent / conf.pop('base')
        with open(conf_path, 'rb') as f:
            conf = tomllib.load(f)
        configs.append(conf)

    conf = configs.pop()
    while len(configs) > 0:
        conf = _update_base_config(conf, configs.pop())
    return conf

def _update_base_config(
        base_config: TypeConfig, current_config: TypeConfig):

    for curr_k, curr_v in current_config.items():
        if curr_k not in base_config:
            base_config[curr_k] = curr_v
            continue

        base_v = base_config[curr_k]
        if isinstance(base_v, dict) and isinstance(curr_v, dict):
            base_config[curr_k] = _update_base_config(base_v, curr_v)
            continue

        base_config[curr_k] = curr_v
    return base_config

if __name__ == '__main__':
    main()