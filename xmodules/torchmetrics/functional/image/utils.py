#  Copyright (c) 2024.
#  by Yi GU <yi.gu@sinicx.com>,
#  OMRON SINIC X.
#  All rights reserved.
#  This file can not be copied and/or distributed
#  without the express permission of Yi GU.

import torch

def _uniform_kernel(channel: int, kernel_size, dtype, device):
    kernel = torch.ones(
        (channel, 1, *kernel_size),
        dtype=dtype, device=device,
    )
    kernel_size = torch.tensor(kernel_size, dtype=dtype, device=device)
    n = torch.prod(kernel_size)
    return torch.div(kernel, n)