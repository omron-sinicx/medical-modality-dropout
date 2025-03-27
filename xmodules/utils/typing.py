#  Copyright (c) 2024.
#  by Yi GU <yi.gu@sinicx.com>,
#  OMRON SINIC X.
#  All rights reserved.
#  This file can not be copied and/or distributed
#  without the express permission of Yi GU.

from typing import Union, Dict, Any, TypeAlias
import numpy as np
from pathlib import Path
import os

AnyStr: TypeAlias = Union[bytes, str]
TypeConfig: TypeAlias = Dict[str, Any]

TypeNPDTypeSigned: TypeAlias = Union[
    Union[Union[np.short, np.intc], np.int_],
    np.longlong
]

TypeNPDTypeUnsigned: TypeAlias = Union[
    Union[Union[np.ushort, np.uintc], np.uint],
    np.ulonglong
]

TypeNPDInt: TypeAlias = Union[TypeNPDTypeSigned, TypeNPDTypeUnsigned]

TypeNPDTypeFloat: TypeAlias = Union[
    Union[Union[np.half, np.single], np.double],
    np.longdouble,
]

TypePathLike: TypeAlias = Union[Union[AnyStr, os.PathLike[AnyStr]], Path]