#  Copyright (c) 2024.
#  by Yi GU <yi.gu@sinicx.com>,
#  OMRON SINIC X.
#  All rights reserved.
#  This file can not be copied and/or distributed
#  without the express permission of Yi GU.


import os
import shutil
from typing import Callable, Iterable, Union, List, Tuple, Optional

from jsonargparse_tests.test_util import paths

from .typing import TypePathLike
from pathlib import Path
import re
from os import scandir

__all__ = [
    'get_max_n_worker',
    'copy',
    'copyfile',
    'copy2',
    'format_path_string',
    'scan_dirs_for_file',
    'scan_dirs_for_folder',
]



_max_num_worker_suggest = 0
def figure_max_num_worker_suggest():
    global _max_num_worker_suggest
    if hasattr(os, 'sched_getaffinity'):
        try:
            _max_num_worker_suggest = len(os.sched_getaffinity(0))
        except Exception:
            pass
    if _max_num_worker_suggest == 0:
        # os.cpu_count() could return Optional[int]
        # get cpu count first and check None in order to satify mypy check
        cpu_count = os.cpu_count()
        if cpu_count is not None:
            _max_num_worker_suggest = cpu_count

    if "SLURM_CPUS_PER_TASK" in os.environ:
        _max_num_worker_suggest = int(os.environ["SLURM_CPUS_PER_TASK"])


figure_max_num_worker_suggest()


def get_max_n_worker() -> int:
    return _max_num_worker_suggest


def copy(src: TypePathLike, dst: TypePathLike, *, follow_symlinks=True):
    return shutil.copy(src, dst, follow_symlinks=follow_symlinks)


def copyfile(src: TypePathLike, dst: TypePathLike, *, follow_symlinks=True):
    return shutil.copyfile(src, dst, follow_symlinks=follow_symlinks)


def copy2(src: TypePathLike, dst: TypePathLike, *, follow_symlinks=True):
    return shutil.copy2(src, dst, follow_symlinks=follow_symlinks)


def format_path_string(path: TypePathLike, src_sep='\\', ret_ep='/') -> Path:
    if isinstance(path, Path):
        return path
    ret = path.replace(src_sep, ret_ep)
    # for server in ["conger", "scallop", "salmon"]:
    #     ret = re.sub(
    #         f"^//{server}/user", f"/win/{server}/user", ret,
    #         flags=re.IGNORECASE)
    return Path(ret)


def scan_dirs_for_file(
        paths: Union[
            Union[TypePathLike, List[TypePathLike]],
            Tuple[TypePathLike, ...]
        ],
        name_re_pattern: Optional[Union[str, re.Pattern]] = None
) -> Iterable[os.DirEntry]:
    def allow_file(entry: os.DirEntry) -> bool:
        return entry.is_file()
    return _scan_dirs(
        paths=paths, allow_fun=allow_file, name_re_pattern=name_re_pattern)


def scan_dirs_for_folder(
        paths: Union[
            Union[TypePathLike, List[TypePathLike]],
            Tuple[TypePathLike, ...]
        ],
        name_re_pattern: Optional[Union[str, re.Pattern]] = None
) -> Iterable[os.DirEntry]:
    def allow_dir(entry: os.DirEntry) -> bool:
        return entry.is_dir()
    return _scan_dirs(
        paths=paths, allow_fun=allow_dir, name_re_pattern=name_re_pattern)


def _scan_dirs(
        paths: TypePathLike | list[TypePathLike] | tuple[TypePathLike, ...],
        allow_fun: Callable[[os.DirEntry], bool],
        name_re_pattern: Optional[Union[str, re.Pattern]] = None
) -> Iterable[os.DirEntry]:
    if not isinstance(paths, list) and not isinstance(paths, tuple):
        paths = [paths]
    if name_re_pattern is None:
        name_re_pattern = re.compile(".*")
    elif isinstance(name_re_pattern, str):
        name_re_pattern = re.compile(name_re_pattern)

    if not isinstance(name_re_pattern, re.Pattern):
        raise RuntimeError(
            f"Unsupported type of name_re_pattern ({type(name_re_pattern)}) ")
    for path in paths:
        with scandir(path) as it:
            entry: os.DirEntry
            for entry in it:
                name_match = name_re_pattern.match(entry.name) is not None
                if allow_fun(entry) and name_match:
                    yield entry

