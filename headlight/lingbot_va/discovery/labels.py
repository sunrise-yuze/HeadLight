"""Upcoming interaction targets and their four control token sets on the third-person token grid."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..data import CAMERAS as CAMERA_SIZE
from .episodes import CELL, GRID, STRIDE, load_episodes, parquet_path

HEIGHT, WIDTH = CAMERA_SIZE["cam_high"]
ROWS, COLS = GRID
SCENE = json.loads((Path(__file__).resolve().parents[3] / "configs" / "robotwin.json").read_text())
CAMERA, PRESS_TASKS = SCENE["camera"], SCENE["press_tasks"]
CONTROLS = ("random", "equidistant", "previous", "after_next")
DRAWS = 10
OPEN, CLOSED = 0.8, 0.2
TCP_OFFSET = 0.12              # wrist link to gripper centre along the approach axis, metres


def camera():
    """Intrinsics and world-to-camera transform of the RoboTwin head camera."""
    focal = CAMERA["height"] / 2 / np.tan(np.deg2rad(CAMERA["fovy_deg"]) / 2)
    intrinsic = np.array([[focal, 0, CAMERA["width"] / 2], [0, focal, CAMERA["height"] / 2]])
    forward, left = np.array(CAMERA["forward"]), np.array(CAMERA["left"])
    forward = forward / np.linalg.norm(forward)
    axes = np.stack([forward, left, np.cross(forward, left)], axis=1)
    rotation = np.array([[0.0, -1, 0], [0, 0, -1], [1, 0, 0]]) @ axes.T
    return intrinsic, rotation, -rotation @ np.array(CAMERA["position"])


INTRINSIC, ROTATION, TRANSLATION = camera()


def project(points):
    """World points [..., 3] -> pixels (u, v) of the third-person model input."""
    p = np.asarray(points, np.float64) @ ROTATION.T + TRANSLATION
    uv = (p[..., :2] / p[..., 2:]) @ INTRINSIC[:, :2].T + INTRINSIC[:, 2]
    return np.stack([uv[..., 0] * (WIDTH / CAMERA["width"]), uv[..., 1] * (HEIGHT / CAMERA["height"])], -1)


def rotation_matrix(q):
    """Quaternion (w, x, y, z) -> rotation matrix."""
    q = np.asarray(q, np.float64)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
        np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
        np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)


def token(u, v):
    """Token id (row * COLS + column) of a pixel, -1 outside the image."""
    col, row = int(np.floor(u / CELL)), int(np.floor(v / CELL))
    return row * COLS + col if 0 <= col < COLS and 0 <= row < ROWS else -1


def neighbourhood(t):
    row, col = divmod(t, COLS)
    return [r * COLS + c for r in range(row - 1, row + 2) for c in range(col - 1, col + 2)
            if 0 <= r < ROWS and 0 <= c < COLS]


def ramp(g, i, direction):
    """First and last frame of the monotone gripper ramp through frame i (one repeated frame is tolerated)."""
    eps, a, b = 1e-4, i, i
    while a > 0:
        d = g[a] - g[a - 1]
        repeated = abs(d) <= eps and a >= 2 and (g[a - 1] - g[a - 2]) * direction > eps
        if d * direction > eps or repeated:
            a -= 1
        else:
            break
    while b < len(g) - 1:
        d = g[b + 1] - g[b]
        repeated = abs(d) <= eps and b + 2 < len(g) and (g[b + 2] - g[b + 1]) * direction > eps
        if d * direction > eps or repeated:
            b += 1
        else:
            break
    return a, b


def gripper_events(g):
    """Close / open events of one gripper command sequence (1 open, 0 closed), with hysteresis."""
    is_open, events = g[0] >= 0.5, []
    for t in range(len(g)):
        if is_open and g[t] < CLOSED:
            onset, done = ramp(g, t, -1)
            events.append(dict(kind="close", onset=onset, done=done))
            is_open = False
        elif not is_open and g[t] > OPEN:
            onset, done = ramp(g, t, +1)
            events.append(dict(kind="open", onset=onset, done=done))
            is_open = True
    return events


def contact_offset(task, kind, holding):
    """Offset of the finger contact from the gripper centre, in the gripper frame (m)."""
    entry = SCENE["contact_offsets"].get(task, {}).get(kind, {})
    for key in ("holding" if holding else "free", "any"):
        if key in entry:
            return np.asarray(entry[key])
    return np.asarray(SCENE["contact_offsets"]["default"][kind])


def contact_events(state, task):
    """Contact events (time, arm, token) from the [frames, 16] end-effector state, and gripper pixels."""
    state = np.asarray(state, np.float64)
    press = task in PRESS_TASKS
    raw, tcp = [], []
    for arm in range(2):
        s = state[:, 8 * arm:8 * arm + 8]
        centre = s[:, :3] + TCP_OFFSET * rotation_matrix(s[:, 3:7])[:, :, 0]
        events = gripper_events(s[:, 7])
        if press:
            for e in [e for e in events if e["kind"] == "close"]:
                z = centre[e["done"]:, 2]
                frame = int(e["done"] + np.argmax(z <= z.min() + 0.002))
                events.append(dict(kind="press", onset=frame, done=frame))
            events.sort(key=lambda e: e["onset"])
        raw += [(arm, e) for e in events]
        tcp.append(centre)
    tcp = np.stack(tcp, 1).astype(np.float32)
    events = []
    for arm, e in raw:
        if press != (e["kind"] == "press"):
            continue
        kind = {"close": "grasp", "open": "release", "press": "press"}[e["kind"]]
        # a grasp is timed at the start of the closing ramp and located where the gripper has closed
        t, frame = e["onset"], e["done"] if kind == "grasp" else e["onset"]
        other = [x for a, x in raw if a != arm and x["onset"] <= t]
        holding = bool(not press and other and other[-1]["kind"] == "close" and state[t, 15 - 8 * arm] < 0.5)
        centre = np.array([round(float(x), 5) for x in tcp[frame, arm]])
        orientation = rotation_matrix(state[frame, 8 * arm + 3:8 * arm + 7])
        point = centre + orientation @ contact_offset(task, kind, holding)
        u, v = (float(x) for x in project(point))
        in_view = 0 <= u < WIDTH and 0 <= v < HEIGHT
        events.append(dict(t=int(t), arm=arm, token=token(round(u, 3), round(v, 3)) if in_view else -1))
    events.sort(key=lambda e: (e["t"], e["arm"]))
    return events, project(tcp).astype(np.float32)


def targets(events, now):
    """Events of the upcoming target, the most recent event, and the first event after the target."""
    past = [e for e in events if e["t"] <= now]
    future = [e for e in events if e["t"] > now]
    previous = past[-1] if past else None
    firsts = [[e for e in future if e["arm"] == arm][:1] for arm in range(2)]
    firsts = [e for first in firsts for e in first]
    if not firsts:
        return [], previous, None
    firsts.sort(key=lambda e: e["t"])
    start = firsts[0]["t"]
    upcoming = [firsts[0]] + [e for e in firsts[1:] if e["t"] <= start + STRIDE]
    later = [e for e in future if e["t"] >= start and all(e is not x for x in upcoming)]
    return upcoming, previous, later[0] if later else None


def frame_labels(events, tcp, index, frame):
    """Target tokens and, per control, the token sets to compare with; None when no target is in view."""
    now = STRIDE * frame
    upcoming, previous, after = targets(events, now)
    target = sorted({e["token"] for e in upcoming if e["token"] >= 0})
    if not target:
        return None
    grippers = [(u, v) for u, v in tcp[min(now, len(tcp) - 1)] if token(u, v) >= 0]
    others = [e["token"] for e in (previous, after) if e is not None and e["token"] >= 0]
    excluded = np.zeros(ROWS * COLS, bool)
    excluded[[n for t in target for n in neighbourhood(t)]] = True
    excluded[[token(u, v) for u, v in grippers] + others] = True

    def rng(salt):
        return np.random.default_rng([0, index, frame, salt])

    random = rng(1).choice(np.flatnonzero(~excluded), (DRAWS, len(target)), replace=True)
    labels = dict(frame=frame, target=target, random=random.tolist(), equidistant=[])
    if grippers:
        cells = np.arange(ROWS * COLS)
        centres = np.stack([cells % COLS + 0.5, cells // COLS + 0.5], 1)
        distance = np.sqrt(((centres[:, None] - np.asarray(grippers, np.float64) / CELL) ** 2).sum(-1)).min(1)
        candidates = [np.flatnonzero((np.abs(distance - distance[t]) <= 1.0) & ~excluded) for t in target]
        if all(len(c) for c in candidates):
            draw = rng(7)
            labels["equidistant"] = np.stack(
                [draw.choice(c, DRAWS, replace=len(c) < DRAWS) for c in candidates], 1).tolist()
    for name, event in (("previous", previous), ("after_next", after)):
        other = event["token"] if event is not None and len(target) == 1 else -1
        labels[name] = [[other]] if other >= 0 and other != target[0] else []
    return labels


def episode_labels(data, episode):
    state = pd.read_parquet(parquet_path(data, episode), columns=["observation.state"])["observation.state"]
    events, tcp = contact_events(np.stack(state.to_numpy()), episode["task"])
    labels = [frame_labels(events, tcp, episode["index"], f) for f in range(1, episode["frames"])]
    return [x for x in labels if x is not None]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="root of the RoboTwin clean-50 LeRobot data")
    parser.add_argument("--out", default="outputs/lingbot_va/discovery")
    args = parser.parse_args()
    labels = {str(e["index"]): episode_labels(args.data, e) for e in load_episodes(args.out)}
    with open(Path(args.out) / "labels.json", "w") as f:
        json.dump(labels, f)
    print(f"{sum(len(v) for v in labels.values())} labelled frames -> {Path(args.out) / 'labels.json'}")


if __name__ == "__main__":
    main()
