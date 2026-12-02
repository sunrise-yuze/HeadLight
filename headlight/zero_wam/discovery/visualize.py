"""Figures of a head next to a reference head: selectivity margins, attention map, motion field vs. flow."""
import argparse
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import episodes
from .flow import HEIGHT, WIDTH, read_frames
from .labels import CELL, CONTROLS, GRID_H, GRID_W, STRIDE
from .score import NUM_HEADS


def name(head):
    return f"L{head[0]}h{head[1]}"


def flat(head):
    return head[0] * NUM_HEADS + head[1]


def show(ax, image, title):
    ax.imshow(image, extent=(0, WIDTH, HEIGHT, 0))
    ax.set_title(title, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])


def arrows(ax, field, color):
    centre = np.stack([np.arange(GRID_H * GRID_W) % GRID_W, np.arange(GRID_H * GRID_W) // GRID_W], 1) + 0.5
    ax.quiver(*(centre * CELL).T, *(field * CELL).T, color=color, angles="xy", scale_units="xy", scale=1,
              width=0.006)


def margins(args, out):
    """Log-ratio margins against the four controls (bars)."""
    table = np.load(out / "scores.npz")["margins"]
    fig, ax = plt.subplots(figsize=(4.2, 2.4), constrained_layout=True)
    y = np.arange(len(CONTROLS))
    for head, shift, color in ((args.head, -0.18, "tab:purple"), (args.reference, 0.18, "0.75")):
        values = table[:, head[0], head[1]]
        ax.barh(y + shift, values, height=0.34, color=color, label=name(head))
    ax.axvline(0, color="black", lw=0.8)
    ax.set_yticks(y, ["vs. " + c.replace("_", "-") for c in CONTROLS])
    ax.invert_yaxis()
    ax.set_xlabel(r"$\log\,[D(\mathcal{T})\,/\,D(\mathcal{C})]$")
    ax.legend(fontsize=8)
    return fig


def attention(args, out, episode):
    """Attention of the third-person queries of a frame over its own third-person tokens."""
    capture = np.load(out / "capture" / f"{episode.id}.npz")["attention"][args.frame - 1]
    image = read_frames(episode.video, [STRIDE * args.frame], size=None)[STRIDE * args.frame]
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.6), constrained_layout=True)
    for ax, head in zip(axes, (args.head, args.reference)):
        grid = capture[flat(head)].astype(np.float32).reshape(GRID_H, GRID_W)
        heat = np.clip(cv2.resize(grid, image.shape[1::-1], interpolation=cv2.INTER_CUBIC), 0, None)
        show(ax, image, name(head))
        ax.imshow(heat / heat.max(), extent=(0, WIDTH, HEIGHT, 0), cmap="inferno", alpha=0.6, vmin=0, vmax=1)
    return fig


def motion(args, out, episode):
    """Reference optical flow and attention-induced motion fields between frame - 1 and frame."""
    field = np.load(out / "capture" / f"{episode.id}.npz")["field"][args.frame - 1].astype(np.float32)
    flow = np.load(out / "flow" / f"{episode.id}.npz")["flow"][args.frame - 1]
    image = read_frames(episode.video, [STRIDE * args.frame])[STRIDE * args.frame]
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 2.7), constrained_layout=True)
    show(axes[0], image, "optical flow")
    arrows(axes[0], flow, "tab:blue")
    for ax, head, color in zip(axes[1:], (args.head, args.reference), ("tab:green", "0.3")):
        show(ax, image, name(head))
        arrows(ax, field[flat(head)], color)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("figure", choices=("margins", "attention", "motion"))
    parser.add_argument("--out", required=True, help="discovery output directory")
    parser.add_argument("--head", type=int, nargs=2, required=True, metavar=("LAYER", "HEAD"))
    parser.add_argument("--reference", type=int, nargs=2, required=True, metavar=("LAYER", "HEAD"))
    parser.add_argument("--config", default="configs/zero_wam/discovery.json")
    parser.add_argument("--data-root")
    parser.add_argument("--episode", type=int, help="episode id (attention, motion)")
    parser.add_argument("--frame", type=int, help="latent frame >= 1 (attention, motion)")
    args = parser.parse_args()
    out = Path(args.out)
    if args.figure == "margins":
        fig, stem = margins(args, out), f"margins_{name(args.head)}"
    else:
        episode = next(e for e in episodes.load(args.config, args.data_root)[1] if e.id == args.episode)
        draw = attention if args.figure == "attention" else motion
        fig, stem = draw(args, out, episode), f"{args.figure}_{name(args.head)}_{args.episode}_f{args.frame}"
    (out / "figures").mkdir(exist_ok=True)
    fig.savefig(out / "figures" / f"{stem}.png", dpi=200)
    print(out / "figures" / f"{stem}.png")


if __name__ == "__main__":
    main()
