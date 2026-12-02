"""HeadLight head updates for Zero-WAM: additive per-head updates of the self-attention projections."""
import json
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

import wan_va.modules.icl_model as icl

NUM_HEADS, HEAD_DIM = 24, 128
DIM = NUM_HEADS * HEAD_DIM
WEIGHTS, CONFIG = "headlight.safetensors", "config.json"

_stock_forward = icl.WanICLAttention.forward
_ablation = {"on": True}


def load_heads(path):
    """Head-set file {"heads": [[layer, head], ...]} -> sorted list of [layer, head]."""
    return sorted(list(map(int, h)) for h in json.loads(Path(path).read_text())["heads"])


def by_layer(heads):
    out = {}
    for layer, head in sorted(list(map(int, h)) for h in heads):
        out.setdefault(layer, []).append(head)
    return out


def _zero_linear(n_in, n_out, bias=True):
    linear = nn.utils.skip_init(nn.Linear, n_in, n_out, bias=bias)
    for p in linear.parameters():
        nn.init.zeros_(p)
    return linear


class LayerUpdate(nn.Module):
    """Selected heads of one layer: output rows of q / k / v, input columns of the output projection."""

    def __init__(self, heads):
        super().__init__()
        n = len(heads) * HEAD_DIM
        self.register_buffer("heads", torch.tensor(heads, dtype=torch.long), persistent=False)
        self.q = _zero_linear(DIM, n)
        self.k = _zero_linear(DIM, n)
        self.v = _zero_linear(DIM, n)
        self.o = _zero_linear(n, DIM, bias=False)


class ExpertUpdates(nn.ModuleDict):
    """Head updates of one expert (video or action), keyed by layer."""

    def __init__(self, heads):
        super().__init__({str(layer): LayerUpdate(hs) for layer, hs in by_layer(heads).items()})
        self.heads = sorted(list(map(int, h)) for h in heads)


class HeadLight(nn.Module):
    """Video-head updates (video pathway) and action-head updates (action pathway)."""

    def __init__(self, video_heads, action_heads):
        super().__init__()
        self.video = ExpertUpdates(video_heads)
        self.action = ExpertUpdates(action_heads)

    def config(self):
        return {"video_heads": self.video.heads, "action_heads": self.action.heads}

    def save(self, out_dir):
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        state = {k: v.detach().float().cpu().contiguous() for k, v in self.state_dict().items()}
        save_file(state, str(out_dir / WEIGHTS))
        (out_dir / CONFIG).write_text(json.dumps(self.config()) + "\n")

    @classmethod
    def load(cls, path):
        path = Path(path)
        config = json.loads((path / CONFIG).read_text())
        model = cls(config["video_heads"], config["action_heads"])
        model.load_state_dict(load_file(str(path / WEIGHTS)))
        return model

    def attach(self, model):
        """Add the head updates to the self-attention of the transformer blocks."""
        for layer, block in enumerate(model.blocks):
            key = str(layer)
            if key in self.video or key in self.action:
                state = _state(block.attn1)
                state.video = self.video[key] if key in self.video else None
                state.action = self.action[key] if key in self.action else None


def num_parameters(module):
    return sum(p.numel() for p in module.parameters())


def _linear(x, linear):
    bias = None if linear.bias is None else linear.bias.to(x.dtype)
    return F.linear(x, linear.weight.to(x.dtype), bias)


def _add(base, update, index):
    """base [B, L, DIM] plus the per-head update [B, L, n * HEAD_DIM] on the heads `index`."""
    b, length, _ = base.shape
    base = base.view(b, length, NUM_HEADS, HEAD_DIM)
    add = torch.zeros_like(base)
    add[:, :, index] = update.view(b, length, -1, HEAD_DIM).to(base.dtype)
    return (base + add).flatten(2)


def _project_video(x, attn, update):
    if update is None:
        return attn.norm_q(attn.to_q(x)), attn.norm_k(attn.to_k(x)), attn.to_v(x)
    q, k, v = attn.to_q(x), attn.to_k(x), attn.to_v(x)
    q = _add(q, _linear(x, update.q), update.heads)
    k = _add(k, _linear(x, update.k), update.heads)
    v = _add(v, _linear(x, update.v), update.heads)
    return attn.norm_q(q), attn.norm_k(k), v


def _project_action(x, attn, update):
    if update is None:
        return (attn.action_norm_q(attn.action_to_q(x)), attn.action_norm_k(attn.action_to_k(x)),
                attn.action_to_v(x))
    q = _add(attn.action_to_q(x), _linear(x, update.q), update.heads)
    k = _add(attn.action_to_k(x), _linear(x, update.k), update.heads)
    v = _add(attn.action_to_v(x), _linear(x, update.v), update.heads)
    return attn.action_norm_q(q), attn.action_norm_k(k), v


def _output(hidden, to_out, update):
    out = to_out[1](to_out[0](hidden))
    if update is not None:
        b, length, _ = hidden.shape
        heads = hidden.view(b, length, NUM_HEADS, HEAD_DIM)[:, :, update.heads].flatten(2)
        out = out + _linear(heads, update.o)
    return out


def _forward(self, hs_latent, hs_action, hs_pad, encoder_hidden_states, rotary_emb, update_cache, cache_name):
    state = getattr(self, "headlight", None)
    if state is None or encoder_hidden_states is not None:
        return _stock_forward(self, hs_latent, hs_action, hs_pad, encoder_hidden_states, rotary_emb,
                              update_cache, cache_name)
    split = (NUM_HEADS, HEAD_DIM)
    parts = []
    if hs_latent is not None:
        parts.append([t.unflatten(2, split) for t in _project_video(hs_latent, self, state.video)])
    if hs_action is not None:
        parts.append([t.unflatten(2, split) for t in _project_action(hs_action, self, state.action)])
    ref = parts[0][0]
    pad = ref.new_zeros(ref.shape[0], hs_pad.shape[1], NUM_HEADS, HEAD_DIM)
    query, key, value = (torch.cat([p[i] for p in parts] + [pad], dim=1) for i in range(3))
    if rotary_emb is not None:
        query = icl._apply_rotary_emb(query, rotary_emb)
        key = icl._apply_rotary_emb(key, rotary_emb)
    cache = self.attn_caches.get(cache_name)
    if cache is not None:
        key = torch.cat([cache["k"], key], dim=1)
        value = torch.cat([cache["v"], value], dim=1)
    hidden = icl.ICLAttentionBackend.apply(query, key, value, cross_attention=False,
                                           block_mask=self.self_block_mask).flatten(2, 3)
    if update_cache:
        self.attn_caches[cache_name] = {"k": key, "v": value}

    n_latent = 0 if hs_latent is None else hs_latent.shape[1]
    n_action = 0 if hs_action is None else hs_action.shape[1]
    out_latent = out_action = None
    if n_latent:
        latent = hidden[:, :n_latent]
        if state.ablate is not None and _ablation["on"]:
            latent = latent.clone()
            latent.view(*latent.shape[:2], NUM_HEADS, HEAD_DIM)[:, :, state.ablate] = 0
        out_latent = _output(latent, self.to_out, state.video)
    if n_action:
        out_action = _output(hidden[:, n_latent:n_latent + n_action], self.action_to_out, state.action)
    return out_latent, out_action


def _state(attn):
    icl.WanICLAttention.forward = _forward
    if getattr(attn, "headlight", None) is None:
        attn.headlight = SimpleNamespace(video=None, action=None, ablate=None)
    return attn.headlight


def ablate(model, heads):
    """Zero the given video heads on the robot's own video tokens."""
    device = next(model.parameters()).device
    for layer, layer_heads in by_layer(heads).items():
        _state(model.blocks[layer].attn1).ablate = torch.tensor(layer_heads, device=device)


@contextmanager
def ablation_paused():
    _ablation["on"] = False
    try:
        yield
    finally:
        _ablation["on"] = True

