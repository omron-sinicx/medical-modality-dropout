#  Copyright (c) 2024.
#  by Yi GU <yi.gu@sinicx.com>,
#  OMRON SINIC X.
#  All rights reserved.
#  This file can not be copied and/or distributed
#  without the express permission of Yi GU.

import torch.distributed as dist
from socket import gethostname
import os

def hostname() -> str:
    return gethostname()


def is_main_proc() -> bool:
    if is_initialized():
        return dist.get_rank() == 0
    return True



def is_initialized() -> bool:
    # `is_initialized` is only defined conditionally
    # https://github.com/pytorch/pytorch/blob/v2.1.0/torch/distributed/__init__.py#L25
    # this might happen to MacOS builds from source (default) or any build from source that sets `USE_DISTRIBUTED=0`
    return dist.is_available() and dist.is_initialized()



def get_global_rank() -> int:
    return dist.get_rank()


def get_slurm_job_id() -> str:
    return os.environ['SLURM_JOB_ID']


def is_running_on_slurm() -> bool:
    return 'SLURM_JOB_ID' in os.environ


