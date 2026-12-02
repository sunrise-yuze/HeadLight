"""Discovery episodes {"id", "task", "dataset", "episode", "demo"} of the HumanGen data root."""
import json
from pathlib import Path

import pandas as pd

from .labels import STRIDE

CAMERAS = ("observation.images.cam_high", "observation.images.cam_left_wrist",
           "observation.images.cam_right_wrist")
DEMO_RUN = "robotwin/run_robotwin_20260728_013720_robotwin_n1000/samples"
DEMO_FILE = "generated_video_kling-v3"
SCENE = Path(__file__).resolve().parents[3] / "configs" / "robotwin.json"


class Episode:
    def __init__(self, entry, data_root):
        self.id, self.task = int(entry["id"]), entry["task"]
        self.root = Path(data_root) / "robotwin_data" / f"{self.task}-{entry['dataset']}"
        self.demo = Path(data_root) / "human_latents" / DEMO_RUN / entry["demo"] / f"{DEMO_FILE}.pth"
        self.chunk = f"chunk-{int(entry['episode']) // 1000:03d}"
        self.stem = f"episode_{int(entry['episode']):06d}"

    @property
    def video(self):
        return self.root / "videos" / self.chunk / CAMERAS[0] / f"{self.stem}.mp4"

    def latents(self, camera):
        return next((self.root / "latents" / self.chunk / camera).glob(f"{self.stem}_*.pth"))

    def table(self):
        return pd.read_parquet(self.root / "data" / self.chunk / f"{self.stem}.parquet")


def num_latent_frames(num_recorded):
    return (num_recorded - 1) // STRIDE + 1


def load(config, data_root):
    """(scene and discovery config, list of Episode) of a discovery config file."""
    cfg = {**json.loads(SCENE.read_text()), **json.loads(Path(config).read_text())}
    return cfg, [Episode(e, data_root) for e in cfg["episodes"]]
