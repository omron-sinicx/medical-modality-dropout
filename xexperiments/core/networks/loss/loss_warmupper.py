#  Copyright (c) 2024.
#  by Yi GU <yi.gu@sinicx.com>,
#  OMRON SINIC X.
#  All rights reserved.
#  This file can not be copied and/or distributed
#  without the express permission of Yi GU.


class LossWarmupper:

    def __init__(self, n_warmup_steps: int):
        self.n_warmup_steps = n_warmup_steps
        self.current_step = 0
        self.enabled = True
        if self.n_warmup_steps < 1:
            self.enabled = False
        self.base_weight = 1.

        self.step()

    def step(self):
        self.current_step += 1

    def get_weight(self) -> float:
        if not self.enabled:
            return self.base_weight
        return min(
            self.base_weight, self.current_step / self.n_warmup_steps)

    def state_dict(self):
        """Returns the state of the warmupper as a :class:`dict`.

        It contains an entry for every variable in self.__dict__.
        """
        return {
            key: value for key, value in self.__dict__.items()
        }

    def load_state_dict(self, state_dict):
        """Loads the schedulers state.

        Args:
            state_dict (dict): state. Should be an object returned
                from a call to :meth:`state_dict`.
        """
        self.__dict__.update(state_dict)