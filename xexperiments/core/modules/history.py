#  Copyright (c) 2024.
#  by Yi GU <yi.gu@sinicx.com>,
#  OMRON SINIC X.
#  All rights reserved.
#  This file can not be copied and/or distributed
#  without the express permission of Yi GU.


from dataclasses import dataclass, field
from typing import Dict, Union
import json
from pathlib import Path


@dataclass
class EpochHistory:
    log_items: Dict[str, Union[str, float]] = field(
        default_factory=dict)

    def log(self, key: str, value: Union[str, float]) -> None:
        self.log_items[key] = value

    def log_dict(self, item_dict: Dict[str, Union[str, float]]):
        for k, v, in item_dict.items():
            if k in self.log_items:
                raise RuntimeError(f'Key {k} already exists.')
            self.log_items[k] = v

    def get(self, key: str) -> Union[str, float]:
        return self.log_items[key]

    def load_from_dict(
            self, log_item_dict: Dict[str, Union[str, float]]) -> None:
        if len(self.log_items) > 0:
            raise RuntimeError('Current histories is not empty.')
        for k, v in log_item_dict.items():
            self.log_items[k] = v

    def copy(self):
        epoch_history = EpochHistory()
        for k, v in self.log_items.items():
            epoch_history.log(k, v)
        return epoch_history

    def to_dict(self):
        eh_dict = {}
        for key, value in self.log_items.items():
            eh_dict[key] = value
        return eh_dict

    @staticmethod
    def get_from_dict(log_item_dict: Dict[str, Union[str, float]]):
        eh = EpochHistory()
        eh.load_from_dict(log_item_dict=log_item_dict)
        return eh


@dataclass
class TrainingHistory:
    epoch_histories: Dict[int, EpochHistory] = field(
        default_factory=dict)

    def log(self, epoch: int, epoch_history: EpochHistory):
        if epoch in self.epoch_histories:
            raise ValueError(f'epoch {epoch} already exists.')

        self.epoch_histories[epoch] = epoch_history.copy()

    def load_from_dict(
            self,
            training_history_dict: Dict[
                int, Dict[str, Union[str, float]]]
    ) -> None:
        if len(self.epoch_histories) > 0:
            raise RuntimeError('Previous histories is not empty.')

        for epoch, epoch_history_dict in training_history_dict.items():
            epoch = int(epoch)
            if not isinstance(epoch_history_dict, dict):
                raise ValueError(epoch)
            epoch_history = EpochHistory()
            epoch_history.load_from_dict(epoch_history_dict)
            self.epoch_histories[epoch] = epoch_history

    def load_from_json(self, json_path: Path) -> None:
        with json_path.open('rb') as f:
            history_dict = json.load(f)
        self.load_from_dict(history_dict)

    def to_dict(self):
        th_dict = {}
        epoch_history: EpochHistory
        for epoch, epoch_history in self.epoch_histories.items():
            th_dict[epoch] = epoch_history.to_dict()
        return th_dict

    def to_json(self, json_path: Path) -> None:
        if json_path.suffix != '.json':
            raise ValueError(json_path)

        th_dict = self.to_dict()
        with json_path.open('w') as f:
            json.dump(th_dict, f)

    @staticmethod
    def get_from_json(json_path: Path):
        th = TrainingHistory()
        th.load_from_json(json_path)
        return th