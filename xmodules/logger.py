#  Copyright (c) 2024.
#  by Yi GU <yi.gu@sinicx.com>,
#  OMRON SINIC X.
#  All rights reserved.
#  This file can not be copied and/or distributed
#  without the express permission of Yi GU.

import logging
from xmodules.utils import dist_utils
from functools import lru_cache


class Logger(logging.getLoggerClass()):
    def _log(
            self, level, msg, args,
            exc_info=None, extra=None, stack_info=False, stacklevel=1):
        if dist_utils.is_initialized():
            msg = f"[RANK{dist_utils.get_global_rank()}] {msg}"
        super(Logger, self)._log(
            level=level, msg=msg, args=args,exc_info=exc_info,
            extra=extra, stack_info=stack_info, stacklevel=stacklevel)

    @lru_cache(1)
    def info_once(self, msg):
        self.info(msg)
