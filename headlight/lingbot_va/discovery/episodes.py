"""Episodes of the RoboTwin clean-50 LeRobot data and the sample used for head discovery."""
import argparse
import json
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import av
import numpy as np

from ..data import download

CAMERAS = ("cam_high", "cam_left_wrist", "cam_right_wrist")
CELL = 32                      # pixels per token
GRID = (8, 10)                 # token grid of the third-person camera
TOKENS_PER_FRAME = 120         # two 4 x 5 wrist grids, then the third-person grid
THIRD_PERSON_START = 40
STRIDE = 16                    # recorded frames per latent frame
EPISODES_PER_TASK, MAX_FRAMES, SEED = 12, 30, 0


def latent_frames(length):
    return (length - 1) // STRIDE + 1


def list_episodes(data):
    """All episodes of the dataset; index = 50 * task rank + episode number."""
    folders = {d.name.split("-")[0]: d for d in Path(data).iterdir() if (d / "meta/episodes.jsonl").exists()}
    episodes = []
    for rank, task in enumerate(sorted(folders)):
        for line in (folders[task] / "meta/episodes.jsonl").read_text().splitlines():
            meta = json.loads(line)
            number = meta["episode_index"]
            episodes.append(dict(index=50 * rank + number, task=task, episode=number,
                                 folder=folders[task].name, frames=latent_frames(meta["length"]),
                                 instruction=meta["tasks"][0]))
    return sorted(episodes, key=lambda e: e["index"])


def load_episodes(out):
    return json.loads((Path(out) / "episodes.json").read_text())["episodes"]


def parquet_path(data, episode):
    return Path(data) / episode["folder"] / f"data/chunk-000/episode_{episode['episode']:06d}.parquet"


def video_path(data, episode, camera):
    return (Path(data) / episode["folder"] / f"videos/chunk-000/observation.images.{camera}"
            / f"episode_{episode['episode']:06d}.mp4")


def read_frames(path, indices):
    """RGB frames {index: array} of a video, up to the first frame that fails to decode."""
    wanted, frames = set(indices), {}
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_count = 1
        try:
            for i, frame in enumerate(container.decode(stream)):
                if i in wanted:
                    frames[i] = frame.to_ndarray(format="rgb24")
                if len(frames) == len(wanted):
                    break
        except av.error.FFmpegError:
            pass
    return frames


def decodable(data, episode):
    last = STRIDE * (episode["frames"] - 1)
    return all(last in read_frames(video_path(data, episode, camera), [last]) for camera in CAMERAS)


def sample(episodes, usable):
    """Per task, a random draw among the episodes of at most MAX_FRAMES latent frames, else the shortest."""
    rng = np.random.default_rng(SEED)
    picked = []
    for task in sorted({e["task"] for e in episodes}):
        pool = [e for e in episodes if e["task"] == task]
        short = sorted(e["index"] for e in pool if e["frames"] <= MAX_FRAMES)
        if len(short) >= EPISODES_PER_TASK:
            order = [int(i) for i in rng.permutation(short)]
        else:
            rest = [e for e in pool if e["frames"] > MAX_FRAMES]
            order = short + [e["index"] for e in sorted(rest, key=lambda e: (e["frames"], e["index"]))]
        picked += [i for i in order if usable[i]][:EPISODES_PER_TASK]
    return sorted(picked)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="root of the RoboTwin clean-50 LeRobot data")
    parser.add_argument("--out", default="outputs/lingbot_va/discovery")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--download", metavar="ROOT", help="first download all 50 tasks into ROOT")
    args = parser.parse_args()
    if args.download:
        download(args.download, skip_unseen=False)
    episodes = list_episodes(args.data)
    with Pool(args.workers) as pool:
        usable = pool.map(partial(decodable, args.data), episodes, chunksize=4)
    picked = set(sample(episodes, {e["index"]: ok for e, ok in zip(episodes, usable)}))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "episodes.json", "w") as f:
        json.dump({"episodes": [e for e in episodes if e["index"] in picked]}, f, indent=1)
    print(f"{len(picked)} episodes -> {out / 'episodes.json'}")


if __name__ == "__main__":
    main()
