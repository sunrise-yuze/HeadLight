"""Teacher-forced capture of target-removal effects and motion alignment for every attention head."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from wan_va.configs import VA_CONFIGS
from wan_va.modules.model import FlexAttnFunc
from wan_va.modules.utils import load_transformer
from wan_va.utils.utils import get_mesh_id

from .episodes import GRID, THIRD_PERSON_START, TOKENS_PER_FRAME, load_episodes
from .labels import CONTROLS

CONFIG = VA_CONFIGS["robotwin"]
ROWS, COLS = GRID
MOTION_THRESHOLD = 0.25        # reference flow magnitude in tokens
NOISE_TIMESTEP = 1000.0


class Frame:
    """Index tensors of one clean latent frame: queries, previous-frame keys and the token sets to remove."""

    def __init__(self, f, labels, flow, moving, video_tokens, device):
        cells = THIRD_PERSON_START + torch.arange(ROWS * COLS, device=device)
        start = video_tokens + f * TOKENS_PER_FRAME            # the clean video follows the noised one
        self.queries = start + cells
        self.previous = self.queries - TOKENS_PER_FRAME
        self.flow = torch.as_tensor(flow, device=device)
        self.moving = torch.as_tensor(moving, device=device)
        groups = [[]] * (1 + len(CONTROLS))
        if labels:
            groups = [[labels["target"]], *(labels[c] for c in CONTROLS)]
        groups = [[sorted(set(s)) for s in group] for group in groups]
        sets = [s for group in groups for s in group]
        tokens = torch.zeros(len(sets), 2, dtype=torch.long)
        valid = torch.zeros(len(sets), 2)
        average = torch.zeros(len(groups), len(sets))
        for i, s in enumerate(sets):
            tokens[i, :len(s)] = torch.tensor(s)
            valid[i, :len(s)] = 1
        for g, n in enumerate(np.cumsum([len(group) for group in groups])):
            average[g, n - len(groups[g]):n] = 1 / max(len(groups[g]), 1)
        self.tokens = self.queries[tokens.to(device)]
        self.valid, self.average = valid.to(device), average.to(device)
        self.defined = torch.tensor([len(group) > 0 for group in groups], device=device)


def motion_alignment(logits, frame):
    """Cosine between a head's attention-induced displacement to the previous frame and the reference flow."""
    cells = torch.arange(ROWS * COLS, device=logits.device)
    position = torch.stack([cells // COLS, cells % COLS], -1).float()
    offsets = position[None] - position[:, None]                              # key cell - query cell
    displacement = torch.einsum("hqk,qkc->hqc", logits.softmax(-1), offsets)
    cosine = torch.cosine_similarity(displacement, frame.flow, dim=-1)
    return cosine[:, frame.moving].mean(-1)


def removal_effect(attention, values, frame):
    """Relative output change of a head when a token set is removed and its attention renormalised."""
    output = torch.bmm(attention, values)                                     # [heads, queries, dim]
    weights = attention[:, :, frame.tokens] * frame.valid                     # [heads, queries, sets, 2]
    mass = weights.sum(-1)
    removed = torch.einsum("hqsk,hskd->hqsd", weights, values[:, frame.tokens])
    change = (removed - mass[..., None] * output[:, :, None]) / (1 - mass).clamp_min(1e-6)[..., None]
    effect = change.square().sum(-1) / output.square().sum(-1).clamp_min(1e-30)[..., None]
    effect = effect.mean(1) @ frame.average.T                                 # [heads, groups]
    return effect.masked_fill(~frame.defined, torch.nan)


@torch.no_grad()
def measure(query, key, value, mask, frames, length):
    """Removal effects [frames, heads, groups] and motion alignment [frames, heads] of one layer."""
    query = query[0]
    keys = key[0, :length].float().permute(1, 2, 0).contiguous()             # [heads, dim, tokens]
    values = value[0, :length].float().permute(1, 0, 2).contiguous()         # [heads, tokens, dim]
    positions = torch.arange(length, device=query.device)
    zero = positions.new_zeros(())
    removal, alignment = [], []
    for frame in frames:
        logits = torch.bmm(query[frame.queries].float().permute(1, 0, 2), keys) / math.sqrt(query.shape[-1])
        alignment.append(motion_alignment(logits[:, :, frame.previous], frame))
        visible = mask.mask_mod(zero, zero, frame.queries[:, None], positions[None])
        attention = logits.masked_fill(~visible, -torch.inf).softmax(-1)
        removal.append(removal_effect(attention, values, frame))
    return torch.stack(removal), torch.stack(alignment)


def install(state):
    """Measure every self-attention layer right after it runs."""
    forward = FlexAttnFunc.forward

    def wrapped(self, query, key, value, dtype=torch.bfloat16):
        out = forward(self, query, key, value, dtype)
        if not self.is_cross:
            state["layers"].append(
                measure(query, key, value, FlexAttnFunc.attention_mask, state["frames"], state["length"]))
        return out
    FlexAttnFunc.forward = wrapped


def model_inputs(inputs, device):
    """Training-style input: the clean episode as history plus a noise stream that clean tokens never see."""
    out = {"chunk_size": CONFIG.frame_chunk_size, "window_size": CONFIG.attn_window}
    text = inputs["text"][None].to(device)
    for name, key, action in (("latent_dict", "latents", False), ("action_dict", "actions", True)):
        clean = inputs[key][None].to(device)
        frames, height, width = clean.shape[2:]
        if action:
            grid = get_mesh_id(frames, height, width, t=1, action=True)
        else:
            grid = get_mesh_id(frames, height // 2, width // 2, t=0)
        timesteps = torch.full((1, frames), NOISE_TIMESTEP, device=device)
        noise = torch.randn(clean.shape, device=device).to(clean.dtype)
        out[name] = dict(noisy_latents=noise, timesteps=timesteps, latent=clean, text_emb=text,
                         cond_timesteps=torch.zeros_like(timesteps), grid_id=grid[None].to(device))
    return out


@torch.no_grad()
def run_episode(model, state, inputs, labels, flow, device):
    """-> removal [frames - 1, 1 + controls, heads], alignment [frames - 1, heads]; NaN where undefined."""
    frames = inputs["latents"].shape[1]
    video_tokens, action_tokens = frames * TOKENS_PER_FRAME, frames * CONFIG.action_per_frame
    moving = np.linalg.norm(flow, axis=-1) > MOTION_THRESHOLD
    if frames % CONFIG.frame_chunk_size:
        moving[-1] = False                                     # a trailing incomplete chunk is not scored
    state["frames"] = [Frame(f, labels.get(f), flow[f - 1], moving[f - 1], video_tokens, device)
                       for f in range(1, frames)]
    state["length"] = 2 * (video_tokens + action_tokens)
    state["layers"] = []
    model.clear_cache("pos")
    model(model_inputs(inputs, device), train_mode=True)
    removal, alignment = (torch.stack(x, 1).flatten(1, 2) for x in zip(*state["layers"]))
    return removal.transpose(1, 2).cpu().numpy(), alignment.cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="post-trained LingBot-VA checkpoint")
    parser.add_argument("--out", default="outputs/lingbot_va/discovery")
    args = parser.parse_args()
    out = Path(args.out)
    (out / "capture").mkdir(exist_ok=True)
    labels = json.loads((out / "labels.json").read_text())
    model = load_transformer(f"{args.checkpoint}/transformer", torch_dtype=torch.bfloat16,
                             torch_device="cuda", attn_mode="flex")
    model.eval().requires_grad_(False)
    state = {}
    install(state)
    for episode in load_episodes(out):
        index = episode["index"]
        removal, alignment = run_episode(
            model, state, load_file(out / "inputs" / f"{index}.safetensors"),
            {x["frame"]: x for x in labels[str(index)]}, np.load(out / "flow" / f"{index}.npy"), "cuda")
        np.savez(out / "capture" / f"{index}.npz", removal=removal, alignment=alignment)
        print(f"captured {index} {episode['task']}", flush=True)


if __name__ == "__main__":
    main()
