#  Copyright (c) 2024.
#  by Yi GU <yi.gu@sinicx.com>,
#  OMRON SINIC X.
#  All rights reserved.
#  This file can not be copied and/or distributed
#  without the express permission of Yi GU.

import json
import logging
import argparse
from pathlib import Path
import tomllib
import os
from xmodules.utils import dist_utils
from xmodules.utils import os_utils, import_utils
from xmodules.distributor import get_distributor
from xmodules.logger import Logger
from xmodules.utils.typing import TypeConfig
from xmodules.environment import Environment


logging.setLoggerClass(Logger)

_logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument(
        "--workspace_dir", type=str, required=True)
    parser.add_argument(
        "--n_workers", type=int, default=None)
    parser.add_argument(
        "--split_fold", type=str, default=None)
    parser.add_argument(
        '--dist_backend', type=str, default='fabric')
    parser.add_argument(
        '--seed', type=int, default=831)
    parser.add_argument('--log_suffix', type=str, default=None)
    opt, _ = parser.parse_known_args()
    log_suffix = opt.log_suffix
    if log_suffix is None:
        log_suffix = ''

    logging_level = logging.INFO

    logging.basicConfig(
        level=logging_level,
        format='[%(asctime)s][%(levelname)s][%(name)s] - %(message)s',
    )

    workspace_dir = os_utils.format_path_string(opt.workspace_dir)
    output_dir = workspace_dir / "output"
    conf_path = workspace_dir / "config.toml"
    assert conf_path.exists(), conf_path

    output_dir.mkdir(parents=True, exist_ok=True)

    dist_backend_config = {}
    dist_backend_config_path = workspace_dir / 'dist_confit.toml'
    if dist_backend_config_path.exists():
        _logger.info(
            f'Try to load distribution backend configuration file from '
            f'{dist_backend_config_path}.')
        dist_backend_config = _load_config(dist_backend_config_path)
        _logger.info(
            f'Distribution backend configuration loaded from '
            f'{dist_backend_config_path}.')

    distributor = get_distributor(
        opt.dist_backend, seed=opt.seed, **dist_backend_config)
    distributor.launch()

    suffix = f'f{opt.split_fold}'
    if dist_utils.is_running_on_slurm():
        suffix = f'{suffix}_j{dist_utils.get_slurm_job_id()}'
    suffix = f'{suffix}_{dist_utils.hostname()}'

    log_output_path = output_dir / f'log_run_{suffix}{log_suffix}.log'
    config_log_path = output_dir / f'log_config_{suffix}{log_suffix}.json'

    logging.basicConfig(
        level=logging_level,
        format='[%(asctime)s][%(levelname)s][%(name)s] - %(message)s',
        handlers=[
            logging.FileHandler(log_output_path),
            logging.StreamHandler(),
        ],
        force=True,
    )

    _logger.info(f'Hostname: {dist_utils.hostname()}.')
    _logger.info(f'Global rank: {distributor.global_rank}.')
    _logger.info(f'Local rank: {distributor.local_rank}.')
    _logger.info(f'World size: {distributor.world_size}.')

    if distributor.is_main_process():
        env_msg = "\n==========Environment variables==========\n"
        for i, (k, v) in enumerate(os.environ.items()):
            env_msg += f'{k}: {v}\n'
        env_msg += "========================================="
        _logger.info(env_msg)

    if len(dist_backend_config) > 0 and distributor.is_main_process():
        _logger.info(
            f'\n-----Distribution configurations-----\n'
            f'{json.dumps(dist_backend_config, sort_keys=True, indent=4)}\n'
            f'-----End of Distribution configurations-----')

    _logger.info(f'Try to load configuration file from {conf_path}.')
    conf = _load_config(conf_path)
    _logger.info(f"Experiment configuration loaded from {conf_path}.")
    if distributor.is_main_process():
        with open(config_log_path, 'w') as f:
            json.dump(conf, f)
        _logger.info(
            f'\n-----Configurations-----\n'
            f'{json.dumps(conf, sort_keys=True, indent=4)}\n'
            f'-----End of configurations-----')

    os_utils.figure_max_num_worker_suggest()
    n_workers = opt.n_workers
    if n_workers is None:
        n_workers = os_utils.get_max_n_worker()
    env_config = Environment(
        output_dir=output_dir,
        n_workers=n_workers,
        split_fold=opt.split_fold,
        distributor=distributor,
    )
    if 'NUMEXPR_MAX_THREADS' not in os.environ:
        os.environ['NUMEXPR_MAX_THREADS'] = str(env_config.n_workers)
    _logger.info(f'output_dir: {output_dir}')
    _logger.info(f'n_workers: {env_config.n_workers}')
    _logger.info(f'split_fold: {env_config.split_fold}')
    _logger.info(f'distributor: {env_config.distributor.backend}')

    _logger.info(f'Set seed {opt.seed}.')
    distributor.seed_everything(opt.seed)

    temp_dir = os_utils.format_path_string(r'/data/docker_home/gu/job_temp')
    temp_dir = temp_dir / suffix
    _logger.info(f'Using temp dir {temp_dir}.')
    assert 'exp' in conf
    assert isinstance(conf['exp'], str)
    conf['class'] = f'xexperiments.{conf["exp"]}'
    del conf['exp']
    exp = import_utils.get_object_from_config(
        cfg=conf, xenv=env_config, temp_dir=temp_dir)
    _logger.info(f"Start run {exp.__class__}.")
    exp.run()


    distributor.barrier()
    if distributor.is_main_process():
        _logger.info(f'Delete temp dir {temp_dir}.')
    _logger.info(f'Finish run {exp.__class__}.')

def _load_config(conf_path: Path) -> TypeConfig:
    configs = []
    with open(conf_path, 'rb') as f:
        conf = tomllib.load(f)
    configs.append(conf)

    while conf.get('base', None) is not None:
        conf_path = conf_path.parent / conf.pop('base')
        _logger.info(
            f'Load base {len(configs)} config at {conf_path.resolve()}.')
        with open(conf_path, 'rb') as f:
            conf = tomllib.load(f)
        configs.append(conf)

    conf = configs.pop()
    while len(configs) > 0:
        _logger.info(f'Update base config {len(configs)}.')
        conf = _update_base_config(conf, configs.pop())
    return conf


def _update_base_config(base_config: TypeConfig, current_config: TypeConfig):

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