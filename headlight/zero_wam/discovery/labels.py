"""Interaction targets and their four controls on the third-person token grid.

Inputs per recorded RoboTwin episode: the 16-D state [frames, 16] (per arm: wrist xyz, wxyz quaternion,
gripper opening) and the camera / contact-offset tables of configs/robotwin.json.
"""
import numpy as np

GRID_H, GRID_W, CELL = 7, 9, 32      # token grid of the 288 x 224 third-person view, cell size in pixels
N_TOKENS = GRID_H * GRID_W
STRIDE = 16                          # recorded frames per latent frame
N_DRAWS = 10
CONTROLS = ("random", "equidistant", "previous", "after_next")
TCP_OFFSET = 0.12                    # wrist link -> gripper centre along the approach axis (m)
CLOSE_BELOW, OPEN_ABOVE, STEP = 0.2, 0.8, 1e-4


def rotation(quat):
    """wxyz quaternions [..., 4] -> rotation matrices [..., 3, 3]."""
    w, x, y, z = np.moveaxis(quat / np.linalg.norm(quat, axis=-1, keepdims=True), -1, 0)
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
        np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
        np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)


def project(points, camera):
    """World points [..., 3] -> pixels (u, v) of the 288 x 224 third-person view."""
    fwd, left = (np.asarray(camera[k], float) for k in ("forward", "left"))
    fwd, left = fwd / np.linalg.norm(fwd), left / np.linalg.norm(left)
    rel = np.asarray(points, float) - np.asarray(camera["position"], float)
    depth = rel @ fwd
    focal = camera["height"] / 2 / np.tan(np.deg2rad(camera["fovy_deg"]) / 2)
    u = focal * -(rel @ left) / depth + camera["width"] / 2
    v = focal * -(rel @ np.cross(fwd, left)) / depth + camera["height"] / 2
    return np.stack([u * GRID_W * CELL / camera["width"], v * GRID_H * CELL / camera["height"]], -1)


def token_of(px):
    """Pixels [..., 2] -> token index row * 9 + col, -1 outside the view."""
    col, row = np.floor(np.asarray(px, float) / CELL).astype(int).T
    inside = (col >= 0) & (col < GRID_W) & (row >= 0) & (row < GRID_H)
    return np.where(inside, row * GRID_W + col, -1).T


def neighbourhood(token):
    row, col = divmod(int(token), GRID_W)
    return [r * GRID_W + c for r in range(row - 1, row + 2) for c in range(col - 1, col + 2)
            if 0 <= r < GRID_H and 0 <= c < GRID_W]


def _ramp(g, i, sign):
    """First and last frame of the monotone gripper ramp through frame i."""
    def moving(a, b):
        return 0 <= a and b < len(g) and (g[b] - g[a]) * sign > STEP

    def flat(a, b):
        return abs(g[b] - g[a]) <= STEP

    a = b = i
    while moving(a - 1, a) or (a > 0 and flat(a - 1, a) and moving(a - 2, a - 1)):
        a -= 1
    while moving(b, b + 1) or (b < len(g) - 1 and flat(b, b + 1) and moving(b + 1, b + 2)):
        b += 1
    return a, b


def gripper_commands(g):
    """Close / open commands of a gripper as (kind, onset, done), by hysteresis on the opening g in [0, 1]."""
    out, closed = [], g[0] < 0.5
    for t in range(len(g)):
        if not closed and g[t] < CLOSE_BELOW:
            out.append(("close", *_ramp(g, t, -1)))
            closed = True
        elif closed and g[t] > OPEN_ABOVE:
            out.append(("open", *_ramp(g, t, +1)))
            closed = False
    return out


def _offset(table, task, kind, holding):
    entry = table.get(task, {}).get(kind, {})
    for key in ("holding" if holding else "free", "any"):
        if key in entry:
            return np.asarray(entry[key])
    return np.asarray(table["default"][kind])


def gripper_pixels(state, camera):
    """Projected gripper centres [frames, 2 arms, 2]."""
    state = np.asarray(state, np.float64).reshape(len(state), 2, 8)
    tcp = state[..., :3] + TCP_OFFSET * rotation(state[..., 3:7])[..., 0]
    return project(tcp, camera)


def contact_events(state, task, cfg):
    """Grasp / press / release events sorted by time: dicts (arm, type, t, token); token -1 = not in view.

    t is the frame at which the gripper starts to close or open (press: the frame the pressing pose is
    reached); the contact point is the gripper centre shifted by the finger-contact offset of the task.
    """
    state = np.asarray(state, np.float64).reshape(len(state), 2, 8)
    rot, grip = rotation(state[..., 3:7]), state[..., 7]
    tcp = state[..., :3] + TCP_OFFSET * rot[..., 0]
    pressing = task in cfg["press_tasks"]
    commands = []
    for arm in range(2):
        cmds = gripper_commands(grip[:, arm])
        if pressing:
            for _, _, done in [c for c in cmds if c[0] == "close"]:
                z = tcp[done:, arm, 2]
                t = done + int(np.argmax(z <= z.min() + 0.002))
                cmds.append(("press", t, t))
            cmds.sort(key=lambda c: c[1])
        commands.append(cmds)
    events = []
    for arm in range(2):
        for kind, onset, done in commands[arm]:
            if pressing and kind != "press":
                continue
            kind, frame = {"close": ("grasp", done), "open": ("release", onset),
                           "press": ("press", onset)}[kind]
            earlier = [c for c in commands[1 - arm] if c[1] <= onset]
            holding = bool(not pressing and grip[onset, 1 - arm] < 0.5
                           and earlier and earlier[-1][0] == "close")
            point = tcp[frame, arm] + rot[frame, arm] @ _offset(cfg["contact_offsets"], task, kind, holding)
            token = int(token_of(project(point, cfg["camera"])))
            events.append(dict(arm=arm, type=kind, t=onset, token=token))
    return sorted(events, key=lambda e: (e["t"], e["arm"]))


def frame_labels(events, gripper_px, frame, episode_id):
    """Token sets of latent frame `frame`: {"target": tokens, control: [set per draw]}, None without target.

    A control that is undefined in this frame has an empty list.
    """
    now = STRIDE * frame
    ahead = [e for e in events if e["t"] > now]
    first = [next(e for e in ahead if e["arm"] == arm) for arm in range(2)
             if any(e["arm"] == arm for e in ahead)]
    if not first:
        return None
    first.sort(key=lambda e: e["t"])
    nxt = [e for e in first if e["t"] <= first[0]["t"] + STRIDE]
    target = np.unique([e["token"] for e in nxt if e["token"] >= 0])
    if not len(target):
        return None
    before = [e for e in events if e["t"] <= now]
    later = [e for e in ahead if not any(e is n for n in nxt)]
    previous = before[-1]["token"] if before else -1
    after_next = later[0]["token"] if later else -1

    grippers = gripper_px[now][token_of(gripper_px[now]) >= 0]
    excluded = np.zeros(N_TOKENS, bool)
    for t in target:
        excluded[neighbourhood(t)] = True
    excluded[token_of(grippers)] = True
    excluded[[t for t in (previous, after_next) if t >= 0]] = True

    def rng(stream):
        return np.random.default_rng([0, episode_id, frame, stream])

    labels = {"target": target, "equidistant": []}
    labels["random"] = list(rng(1).choice(np.nonzero(~excluded)[0], (N_DRAWS, len(target)), replace=True))
    if len(grippers):
        centres = np.stack([np.arange(N_TOKENS) % GRID_W + 0.5, np.arange(N_TOKENS) // GRID_W + 0.5], 1)
        dist = np.linalg.norm(centres[:, None] - grippers[None] / CELL, axis=-1).min(1)
        pools = [np.nonzero((np.abs(dist - dist[t]) <= 1.0) & ~excluded)[0] for t in target]
        if all(len(p) for p in pools):
            gen = rng(7)
            draws = [gen.choice(p, N_DRAWS, replace=len(p) < N_DRAWS) for p in pools]
            labels["equidistant"] = list(np.stack(draws, 1))
    for name, token in (("previous", previous), ("after_next", after_next)):
        single = len(target) == 1 and token >= 0 and token != target[0]
        labels[name] = [np.asarray([token])] if single else []
    return labels
