"""Training set: the seen-task RoboTwin episodes without the held-out ones, clips cropped."""
import json
from pathlib import Path

import wan_va.train as upstream
from wan_va.dataset import MultiICLLeRobotLatentDataset


class TrainSet(MultiICLLeRobotLatentDataset):
    holdout, crop_frames = {}, None

    def __init__(self, config):
        super().__init__(config=config)
        self._offsets, total = [], 0
        for dataset in self._datasets:
            held = set(self.holdout.get(dataset.root.name.split("-")[0], []))
            dataset.new_metas = [m for m in dataset.new_metas if int(m["episode_index"]) not in held]
            self._offsets.append(total)
            total += len(dataset)
        self._length = total

    def __getitem__(self, idx):
        item = super().__getitem__(idx)
        for key in ("latents", "actions", "actions_mask"):
            item[key] = item[key][:, :self.crop_frames]
        return item


def install(holdout_file, crop_frames):
    TrainSet.holdout = json.loads(Path(holdout_file).read_text())
    TrainSet.crop_frames = crop_frames
    upstream.MultiICLLeRobotLatentDataset = TrainSet
