"""Teacher-forced pass of the frozen model over the discovery episodes.

For every video head and clean frame f >= 1, from the third-person queries of f: the output change D when the
target or a control token set is removed and the attention renormalised, the attention map over the
third-person tokens of f, and the attention-induced motion field towards frame f - 1.
"""
import argparse
import math
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from einops import rearrange

import wan_va.modules.icl_model as icl
from wan_va.configs.va_robotwin_cfg import va_robotwin_cfg
from wan_va.dataset.robotwin_action import preprocess_robotwin_actions
from wan_va.modules.utils import load_transformer, resolve_model_component
from wan_va.utils import get_mesh_id

from . import episodes, labels
from .labels import GRID_W, N_TOKENS

HEAD_DIM = 128
VIEWS = len(episodes.CAMERAS)
FRAME_TOKENS = N_TOKENS * VIEWS      # a latent frame is a 7 x 27 grid, the third-person view on the left
ACTIONS_PER_FRAME = 16
MAX_CHUNK = 4
SETS = ("target",) + labels.CONTROLS


@contextmanager
def tap_self_attention(fn):
    """Call fn(query, key, value, mask) on the inputs of every self-attention, layer by layer."""
    backend = icl.ICLAttentionBackend
    stock = backend.__dict__["apply"]

    def apply(cls, query, key, value, *, cross_attention, block_mask=None):
        if not cross_attention:
            fn(query, key, value, cls.self_mask if block_mask is None else block_mask)
        return stock.__func__(cls, query, key, value, cross_attention=cross_attention, block_mask=block_mask)

    backend.apply = classmethod(apply)
    try:
        yield
    finally:
        backend.apply = stock


def third_person(frame_start, device):
    """Sequence indices of the 63 third-person tokens of the frame starting at `frame_start`."""
    cell = torch.arange(N_TOKENS, device=device)
    return frame_start + (cell // GRID_W) * (GRID_W * VIEWS) + cell % GRID_W


class Frame:
    """Queries, previous-frame keys and padded removal sets of one clean frame."""

    def __init__(self, f, clean_start, frame_labels, device):
        self.queries = third_person(clean_start + f * FRAME_TOKENS, device)
        self.previous = third_person(clean_start + (f - 1) * FRAME_TOKENS, device)
        sets = []
        if frame_labels is not None:
            named = dict(frame_labels, target=[frame_labels["target"]])
            sets = [(g, np.unique(tokens)) for g, name in enumerate(SETS) for tokens in named[name]]
        self.defined = np.isin(np.arange(len(SETS)), [g for g, _ in sets])
        if not sets:
            return
        width = max(len(tokens) for _, tokens in sets)
        index = torch.zeros(len(sets), width, dtype=torch.long, device=device)
        self.keep = torch.zeros(len(sets), width, device=device)
        self.average = torch.zeros(len(SETS), len(sets), device=device)
        for s, (g, tokens) in enumerate(sets):
            index[s, :len(tokens)] = self.queries[torch.as_tensor(tokens, device=device)]
            self.keep[s, :len(tokens)] = 1
            self.average[g, s] = 1
        self.index = index
        self.average /= self.average.sum(1, keepdim=True).clamp_min(1)


def analyse(query, key, value, mask, frames):
    """Per frame: change [H, sets], attention map [H, 63], motion field [H, 63, 2] of one layer."""
    device = query.device
    keys = key[0].float().permute(1, 2, 0)
    values = value[0].float().permute(1, 0, 2)
    every = torch.arange(key.shape[1], device=device)
    zero = torch.zeros((), dtype=torch.int, device=device)
    col, row = torch.arange(N_TOKENS, device=device) % GRID_W, torch.arange(N_TOKENS, device=device) // GRID_W
    offset = torch.stack([col[:, None] - col[None], row[:, None] - row[None]], -1).float()
    out = []
    for frame in frames:
        scores = torch.bmm(query[0, frame.queries].float().permute(1, 0, 2), keys) / math.sqrt(HEAD_DIM)
        field = torch.einsum("hqk,qkc->hqc", scores[:, :, frame.previous].softmax(-1), offset)
        visible = mask.mask_mod(zero, zero, frame.queries[:, None], every[None])
        probs = scores.masked_fill(~visible, float("-inf")).softmax(-1)
        output = torch.bmm(probs, values)
        change = torch.full((probs.shape[0], len(SETS)), float("nan"), device=device)
        if frame.defined.any():
            removed = probs[:, :, frame.index] * frame.keep
            mass = removed.sum(-1)
            taken = torch.einsum("hqsk,hskd->hqsd", removed, values[:, frame.index])
            diff = (taken - mass[..., None] * output[:, :, None]) / (1 - mass).clamp_min(1e-6)[..., None]
            ratio = diff.pow(2).sum(-1) / output.pow(2).sum(-1).clamp_min(1e-30)[..., None]
            change = torch.einsum("hqs,gs->hg", ratio, frame.average) / N_TOKENS
            change[:, ~torch.as_tensor(frame.defined, device=device)] = float("nan")
        out.append((change.cpu(), probs[:, :, frame.queries].mean(1).half().cpu(), field.half().cpu()))
    return out


def load_latent(path):
    data = torch.load(path, map_location="cpu", weights_only=True)
    shape = dict(f=int(data["latent_num_frames"]), h=int(data["latent_height"]), w=int(data["latent_width"]))
    return rearrange(data["latent"], "(f h w) c -> c f h w", **shape), data.get("text_emb")


def model_inputs(episode, device, dtype):
    """Training-layout inputs with clean streams: three views, executed actions, paired human demo."""
    cfg = va_robotwin_cfg
    latent = torch.cat([load_latent(episode.latents(camera))[0] for camera in episodes.CAMERAS], dim=3)
    n = latent.shape[1]
    table = episode.table()
    action, _ = preprocess_robotwin_actions(
        action=np.stack(table["action"]), state=np.stack(table["observation.state"]),
        q01=np.asarray(cfg.norm_stat["q01"])[None], q99=np.asarray(cfg.norm_stat["q99"])[None],
        inverse_used_action_channel_ids=cfg.inverse_used_action_channel_ids,
        history_size=ACTIONS_PER_FRAME, required_size=n * ACTIONS_PER_FRAME)
    action = torch.from_numpy(rearrange(action, "(f n) c -> c f n 1", f=n)).float()
    demo, demo_text = load_latent(episode.demo)
    robot_text = torch.load(cfg.empty_text_emb_path, map_location="cpu", weights_only=True)

    def stream(x, grid):
        x = x[None].to(device=device, dtype=dtype)
        clean = torch.zeros(1, x.shape[2], device=device)
        return dict(noisy_latents=x, timesteps=clean, latent=x, cond_timesteps=clean,
                    grid_id=grid[None].to(device))

    inputs = dict(
        latent_dict=stream(latent, get_mesh_id(n, latent.shape[2] // 2, latent.shape[3] // 2, t=0)),
        action_dict=stream(action, get_mesh_id(n, ACTIONS_PER_FRAME, 1, t=1)),
        icl_latent_dict=stream(demo, get_mesh_id(demo.shape[1], demo.shape[2] // 2, demo.shape[3] // 2, t=0,
                                                 h_shift=cfg.icl_rope_h)),
        text_emb=torch.cat([robot_text, demo_text])[None].to(device=device, dtype=dtype),
        encoder_seq_ids=torch.cat([torch.zeros(len(robot_text)),
                                   torch.ones(len(demo_text))]).int().to(device),
        chunk_size=cfg.frame_chunk_size, max_frame_chunk_size=MAX_CHUNK, window_size=cfg.attn_window)
    return inputs, n, np.stack(table["observation.state"])


@torch.no_grad()
def capture_episode(model, episode, cfg, device):
    inputs, n, state = model_inputs(episode, device, torch.bfloat16)
    events = labels.contact_events(state, episode.task, cfg)
    grippers = labels.gripper_pixels(state, cfg["camera"])
    frames = [Frame(f, n * FRAME_TOKENS, labels.frame_labels(events, grippers, f, episode.id), device)
              for f in range(1, n)]
    layers = []
    model.clear_cache()
    with tap_self_attention(lambda q, k, v, mask: layers.append(analyse(q, k, v, mask, frames))):
        model(inputs, train_mode=True)

    def stacked(item):
        per_layer = [torch.stack([frame[item] for frame in layer]) for layer in layers]
        return torch.stack(per_layer, 1).flatten(1, 2).numpy()

    return dict(task=episode.task, change=stacked(0), attention=stacked(1), field=stacked(2))


def load_model(checkpoint, device):
    model = load_transformer(resolve_model_component(checkpoint, "transformer"), torch_dtype=torch.bfloat16,
                             torch_device=device, icl_model=True)
    model.disable_mcp_modules()
    return model.eval().requires_grad_(False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", default="configs/zero_wam/discovery.json")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out) / "capture"
    out.mkdir(parents=True, exist_ok=True)
    cfg, eps = episodes.load(args.config, args.data_root)
    model = load_model(args.checkpoint, "cuda")
    for episode in eps:
        np.savez_compressed(out / f"{episode.id}.npz", **capture_episode(model, episode, cfg, "cuda"))
        print(f"captured {episode.id} ({episode.task})", flush=True)


if __name__ == "__main__":
    main()
