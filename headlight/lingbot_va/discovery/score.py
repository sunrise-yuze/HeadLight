"""Scores S_N (next-interaction selectivity) and S_M (motion alignment) and selection of the top heads."""
import argparse
import json
import warnings
from pathlib import Path

import numpy as np

from ..heads import NUM_HEADS as HEADS, NUM_LAYERS as LAYERS
from .episodes import load_episodes
from .labels import CONTROLS

EPS = 1e-12


def episode_margins(removal):
    """removal [frames, 1 + controls, heads] (NaN = undefined) -> log-ratio margins [controls, heads]."""
    removal = removal.astype(np.float64)
    margins = np.full((len(CONTROLS), removal.shape[-1]), np.nan)
    for c in range(len(CONTROLS)):
        frames = np.isfinite(removal[:, 0, 0]) & np.isfinite(removal[:, c + 1, 0])
        if frames.any():
            target, control = removal[frames, 0].mean(0), removal[frames, c + 1].mean(0)
            margins[c] = np.log(target + EPS) - np.log(control + EPS)
    return margins


def episode_alignment(alignment):
    """alignment [frames, heads] (NaN rows = frames without motion) -> [heads]."""
    frames = np.isfinite(alignment[:, 0])
    if not frames.any():
        return np.full(alignment.shape[1], np.nan)
    return alignment[frames].astype(np.float64).mean(0)


def task_balanced(values, tasks):
    """Mean over tasks of the mean over each task's episodes, ignoring undefined entries."""
    tasks = np.asarray(tasks)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        per_task = [np.nanmean(values[tasks == t], 0) for t in sorted(set(tasks.tolist()))]
        return np.nanmean(np.stack(per_task), 0)


def scores(margins, alignment, tasks):
    """margins [episodes, controls, heads], alignment [episodes, heads] -> S_N [heads], S_M [heads]."""
    return task_balanced(margins, tasks).min(0), task_balanced(alignment, tasks)


def top_heads(score, k):
    order = np.argsort(-np.nan_to_num(score, nan=-np.inf), kind="stable")[:k]
    return [[int(i) // HEADS, int(i) % HEADS] for i in sorted(order)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="outputs/lingbot_va/discovery")
    parser.add_argument("--num-next-interaction", type=int, default=24)
    parser.add_argument("--num-motion", type=int, default=48)
    args = parser.parse_args()
    out = Path(args.out)
    episodes = load_episodes(out)
    captures = [np.load(out / "capture" / f"{e['index']}.npz") for e in episodes]
    margins = np.stack([episode_margins(c["removal"]) for c in captures])
    alignment = np.stack([episode_alignment(c["alignment"]) for c in captures])
    s_n, s_m = scores(margins, alignment, [e["task"] for e in episodes])
    np.savez(out / "scores.npz", s_n=s_n.reshape(LAYERS, HEADS), s_m=s_m.reshape(LAYERS, HEADS))
    (out / "heads").mkdir(exist_ok=True)
    selected = (("next_interaction", s_n, args.num_next_interaction), ("motion", s_m, args.num_motion))
    for name, score, k in selected:
        with open(out / "heads" / f"{name}.json", "w") as f:
            json.dump({"heads": top_heads(score, k)}, f)
        print(f"{k} {name} heads -> {out / 'heads' / (name + '.json')}")


if __name__ == "__main__":
    main()
