"""Reference optical flow of the third-person camera, averaged within token cells."""
import argparse
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

from ..data import CAMERAS as CAMERA_SIZE
from .episodes import CELL, STRIDE, load_episodes, read_frames, video_path

HEIGHT, WIDTH = CAMERA_SIZE["cam_high"]
HOP = 4                        # recorded frames between two flow estimates
DIS = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)


def chained_flow(gray, start, end):
    """Flow from recorded frame `end` back to `start` in pixels (x, y), composed over hops of HOP frames."""
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    px, py = xs.copy(), ys.copy()
    for t in range(end, start, -HOP):
        hop = DIS.calc(gray[t], gray[t - HOP], None)
        dx = cv2.remap(hop[..., 0], px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        dy = cv2.remap(hop[..., 1], px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        px, py = px + dx, py + dy
    return np.stack([px - xs, py - ys], -1)


def episode_flow(data, episode):
    """[frames - 1, tokens, 2]: displacement (rows, columns) in tokens from latent frame f to f - 1."""
    frames = episode["frames"]
    video = read_frames(video_path(data, episode, "cam_high"), range(0, STRIDE * (frames - 1) + 1, HOP))
    gray = {i: cv2.resize(x, (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR) for i, x in video.items()}
    gray = {i: cv2.cvtColor(x, cv2.COLOR_RGB2GRAY) for i, x in gray.items()}
    flow = np.zeros((frames - 1, HEIGHT // CELL, WIDTH // CELL, 2), np.float32)
    for f in range(1, frames):
        pixels = chained_flow(gray, STRIDE * (f - 1), STRIDE * f)
        cells = pixels.reshape(HEIGHT // CELL, CELL, WIDTH // CELL, CELL, 2).mean((1, 3)) / CELL
        flow[f - 1] = cells[..., ::-1]
    return flow.reshape(frames - 1, -1, 2)


def run(data, out, episode):
    np.save(out / f"{episode['index']}.npy", episode_flow(data, episode))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="root of the RoboTwin clean-50 LeRobot data")
    parser.add_argument("--out", default="outputs/lingbot_va/discovery")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    out = Path(args.out) / "flow"
    out.mkdir(parents=True, exist_ok=True)
    episodes = load_episodes(args.out)
    with Pool(args.workers, initializer=cv2.setNumThreads, initargs=(1,)) as pool:
        pool.map(partial(run, args.data, out), episodes)
    print(f"flow of {len(episodes)} episodes -> {out}")


if __name__ == "__main__":
    main()
