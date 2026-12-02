"""Reference optical flow (DIS) of the third-person view, averaged per token cell."""
import argparse
from multiprocessing import Pool
from pathlib import Path

import av
import cv2
import numpy as np

from . import episodes
from .labels import CELL, GRID_H, GRID_W, STRIDE

HEIGHT, WIDTH = GRID_H * CELL, GRID_W * CELL
HOP = 4      # recorded frames per flow estimate; the estimates of a latent step are composed


def read_frames(video, indices, size=(WIDTH, HEIGHT)):
    """RGB frames `indices` of a video as {index: image}, resized to `size` (None keeps the recorded size)."""
    wanted, out = set(indices), {}
    with av.open(str(video)) as container:
        for i, frame in enumerate(container.decode(video=0)):
            if i in wanted:
                image = frame.to_ndarray(format="rgb24")
                out[i] = image if size is None else cv2.resize(image, size, interpolation=cv2.INTER_LINEAR)
            if i >= max(wanted):
                break
    return out


def backward_flow(gray, start, end, dis):
    """Pixel displacement [H, W, 2] from the content of frame `end` back to its position in frame `start`."""
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    px, py = xs.copy(), ys.copy()
    for t in range(end, start, -HOP):
        step = dis.calc(gray[t], gray[t - HOP], None)
        px, py = (px + cv2.remap(step[..., 0], px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE),
                  py + cv2.remap(step[..., 1], px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
    return np.stack([px - xs, py - ys], -1)


def token_flow(video, num_latent):
    """Flow [num_latent - 1, 63, 2]: motion (x, y in tokens) of each cell's content of frame f since f - 1."""
    frames = read_frames(video, range(0, STRIDE * (num_latent - 1) + 1, HOP))
    gray = {i: cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) for i, image in frames.items()}
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    out = []
    for f in range(1, num_latent):
        back = backward_flow(gray, STRIDE * (f - 1), STRIDE * f, dis)
        cells = back.reshape(GRID_H, CELL, GRID_W, CELL, 2).mean((1, 3)) / CELL
        out.append(-cells.reshape(-1, 2))
    return np.stack(out).astype(np.float32)


def _run(job):
    episode, path = job
    cv2.setNumThreads(1)
    num_latent = episodes.num_latent_frames(len(episode.table()))
    np.savez_compressed(path, flow=token_flow(episode.video, num_latent))
    return episode.id


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/zero_wam/discovery.json")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    out = Path(args.out) / "flow"
    out.mkdir(parents=True, exist_ok=True)
    _, eps = episodes.load(args.config, args.data_root)
    jobs = [(e, out / f"{e.id}.npz") for e in eps]
    with Pool(args.workers) as pool:
        for done in pool.imap_unordered(_run, jobs):
            print(f"flow {done}", flush=True)


if __name__ == "__main__":
    main()
