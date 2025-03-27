#  Copyright (c) 2025.
#  by Yi GU <yi.gu@sinicx.com>,
#  OMRON SINIC X.
#  All rights reserved.
#  This file can not be copied and/or distributed
#  without the express permission of Yi GU.

from pathlib import Path
from typing import Optional

from xmodules.utils.typing import TypePathLike
from xmodules.environment import Environment


from ...stanford_aimi.ct_tab_feat.rad_fusion import BaseRadFusion


class NLSTRadFusion(BaseRadFusion):
    def __init__(
            self,
            xenv: Environment,
            temp_dir: Path,
            ct_result_dir: TypePathLike,
            tab_result_dir: TypePathLike,
            ct_result_key: Optional[str] = None,
            tab_result_key: Optional[str] = None,
            n_workers = 8,
    ):
        super().__init__(
            xenv=xenv,
            temp_dir=temp_dir,
            ct_result_dir=ct_result_dir,
            tab_result_dir=tab_result_dir,
            ct_table_keys=['patient_id', 'study_id', 'series_id'],
            tab_table_keys=['patient_id', 'study_id', 'series_id'],
            ct_result_key=ct_result_key,
            tab_result_key=tab_result_key,
            n_workers=n_workers,
        )