#  Copyright (c) 2024.
#  by Yi GU <yi.gu@sinicx.com>,
#  OMRON SINIC X.
#  All rights reserved.
#  This file can not be copied and/or distributed
#  without the express permission of Yi GU.


from typing import Literal
from .protocol import DistributorProtocol


def get_distributor(
        backend: Literal['none', 'fabric', 'accelerate'],
        seed: int,
        **kwargs,
) -> DistributorProtocol:
    if backend == 'none':
        from .dummy_distributor import DummyDistributor
        if len(kwargs) > 0:
            raise NotImplementedError(f'DummyDistributor Does not support other args. {kwargs}')
        return DummyDistributor(seed)
    if backend == 'fabric':
        from .fabric_distributor import FabricDistributor
        return FabricDistributor(seed, **kwargs)
    raise NotImplementedError('backend')


