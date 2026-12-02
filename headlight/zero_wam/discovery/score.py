"""Next-interaction selectivity S_N and motion alignment S_M of every video head; the selected head sets."""
import argparse
import json
import warnings
from pathlib import Path

import numpy as np

from .labels import CONTROLS

NUM_HEADS = 24
K_NEXT_INTERACTION, K_MOTION = 24, 48
MIN_MOTION = 0.25      # tokens
EPS = 1e-12


def selectivity_margins(change):
    """Margins [controls, heads] of an episode from the removal effects [frames, heads, 1 + controls].

    Each expectation runs over the frames in which the control is defined.
    """
    out = np.full((len(CONTROLS), change.shape[1]), np.nan)
    for c in range(len(CONTROLS)):
        frames = np.isfinite(change[:, 0, c + 1])
        if frames.any():
            target, control = (change[frames, :, i].astype(np.float64).mean(0) for i in (0, c + 1))
            out[c] = np.log(target + EPS) - np.log(control + EPS)
    return out


def frame_alignment(field, flow):
    """Mean cosine [heads] of motion fields [heads, cells, 2] with the flow [cells, 2] on moving cells."""
    moving = np.linalg.norm(flow, axis=-1) > MIN_MOTION
    field, flow = field[:, moving].astype(np.float32), flow[moving]
    norms = np.linalg.norm(field, axis=-1) * np.linalg.norm(flow, axis=-1)
    cosine = (field * flow).sum(-1) / np.maximum(norms, 1e-6)
    return np.where(np.linalg.norm(field, axis=-1) > 1e-6, cosine, 0.0).mean(-1)


def motion_alignment(field, flow):
    """Alignment [heads] of an episode: motion fields [frames, heads, cells, 2], flow [frames, cells, 2]."""
    frames = (np.linalg.norm(flow, axis=-1) > MIN_MOTION).any(1)
    if len(flow) % 2 == 0:
        frames[-1] = False      # a trailing incomplete chunk is not scored
    if not frames.any():
        return np.full(field.shape[1], np.nan)
    return np.mean([frame_alignment(field[f], flow[f]) for f in np.nonzero(frames)[0]], 0)


def task_mean(values, tasks):
    """Mean over tasks of the per-task mean over episodes, ignoring undefined entries."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean([np.nanmean(values[tasks == task], 0) for task in np.unique(tasks)], 0)


def scores(capture_dir, flow_dir, motion_tasks):
    """(margins [controls, heads], S_N [heads], S_M [heads])."""
    tasks, margins, alignment = [], [], []
    for path in sorted(Path(capture_dir).glob("*.npz")):
        capture = np.load(path)
        tasks.append(str(capture["task"]))
        margins.append(selectivity_margins(capture["change"]))
        if tasks[-1] in motion_tasks:
            alignment.append(motion_alignment(capture["field"], np.load(Path(flow_dir) / path.name)["flow"]))
    tasks = np.asarray(tasks)
    margins = np.stack([task_mean(np.stack(margins)[:, c], tasks) for c in range(len(CONTROLS))])
    s_m = task_mean(np.stack(alignment), tasks[np.isin(tasks, list(motion_tasks))])
    return margins, margins.min(0), s_m


def top_heads(score, k):
    """The k highest-scoring heads as sorted [layer, head] pairs."""
    flat = np.argsort(-np.nan_to_num(score, nan=-np.inf), kind="stable")[:k]
    return sorted([int(i) // NUM_HEADS, int(i) % NUM_HEADS] for i in flat)


def write_heads(path, heads):
    pairs = [f"[{layer}, {head}]" for layer, head in heads]
    rows = [", ".join(pairs[i:i + 8]) for i in range(0, len(pairs), 8)]
    Path(path).write_text('{"heads": [\n  ' + ",\n  ".join(rows) + "\n]}\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/zero_wam/discovery.json")
    parser.add_argument("--out", required=True, help="directory with capture/ and flow/; results go here")
    args = parser.parse_args()
    out = Path(args.out)
    motion_tasks = set(json.loads(Path(args.config).read_text())["motion_tasks"])
    margins, s_n, s_m = scores(out / "capture", out / "flow", motion_tasks)
    np.savez(out / "scores.npz", s_n=s_n.reshape(-1, NUM_HEADS), s_m=s_m.reshape(-1, NUM_HEADS),
             margins=margins.reshape(len(CONTROLS), -1, NUM_HEADS))
    selected = {"next_interaction": top_heads(s_n, K_NEXT_INTERACTION), "motion": top_heads(s_m, K_MOTION)}
    (out / "heads").mkdir(exist_ok=True)
    for name, heads in selected.items():
        write_heads(out / "heads" / f"{name}.json", heads)
    print(json.dumps(selected))


if __name__ == "__main__":
    main()
