"""Head sets and token-routed HeadLight updates for the shared-weight LingBot-VA transformer."""
import json
from functools import partial
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

NUM_LAYERS, NUM_HEADS, HEAD_DIM = 30, 24, 128
DIM = NUM_HEADS * HEAD_DIM


def load_heads(path):
    """[(layer, head), ...] of a head-set file {"heads": [[layer, head], ...]}."""
    return sorted(tuple(h) for h in json.loads(Path(path).read_text())["heads"])


class LayerUpdate(nn.Module):
    """Zero-initialised update of the q / k / v rows and output columns of the selected heads of one layer."""

    def __init__(self, heads):
        super().__init__()
        rows = len(heads) * HEAD_DIM
        self.register_buffer("heads", torch.tensor(heads), persistent=False)
        self.q = nn.Linear(DIM, rows)
        self.k = nn.Linear(DIM, rows)
        self.v = nn.Linear(DIM, rows)
        self.o = nn.Linear(rows, DIM, bias=False)
        for p in self.parameters():
            nn.init.zeros_(p)


def _pathway(heads):
    layers = {}
    for layer, head in heads:
        layers.setdefault(str(layer), []).append(head)
    return nn.ModuleDict({layer: LayerUpdate(h) for layer, h in layers.items()})


def _num_tokens(x, patch=(1, 1, 1)):
    return x.shape[0] * (x.shape[2] // patch[0]) * (x.shape[3] // patch[1]) * (x.shape[4] // patch[2])


class HeadLight(nn.Module):
    """Video head updates act on video tokens only, action head updates on action tokens only."""

    def __init__(self, video_heads, action_heads):
        super().__init__()
        self.video_heads = sorted(tuple(h) for h in video_heads)
        self.action_heads = sorted(tuple(h) for h in action_heads)
        self.video = _pathway(self.video_heads)
        self.action = _pathway(self.action_heads)
        self.tokens = {}

    def save(self, out_dir):
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        state = {k: v.detach().float().cpu().contiguous() for k, v in self.state_dict().items()}
        save_file(state, str(out_dir / "headlight.safetensors"))
        config = {"video_heads": self.video_heads, "action_heads": self.action_heads}
        (out_dir / "config.json").write_text(json.dumps(config))

    @classmethod
    def load(cls, path):
        path = Path(path)
        config = json.loads((path / "config.json").read_text())
        updates = cls(config["video_heads"], config["action_heads"])
        updates.load_state_dict(load_file(str(path / "headlight.safetensors")))
        return updates.requires_grad_(False)

    def attach(self, model):
        """Hook the updates into the self-attention projections of an upstream WanTransformer3DModel."""
        model.register_forward_pre_hook(self._route, with_kwargs=True)
        for layer, block in enumerate(model.blocks):
            if str(layer) not in self.video and str(layer) not in self.action:
                continue
            attn = getattr(block, "_checkpoint_wrapped_module", block).attn1
            for name in "qkv":
                getattr(attn, f"to_{name}").register_forward_hook(partial(self._rows, str(layer), name))
            attn.to_out[0].register_forward_hook(partial(self._columns, str(layer)))

    def _route(self, model, args, kwargs):
        if kwargs.get("train_mode"):
            # training sequence: [noisy video | clean video | noisy action | clean action | padding]
            video = 2 * _num_tokens(args[0]["latent_dict"]["noisy_latents"], model.patch_size)
            action = 2 * _num_tokens(args[0]["action_dict"]["noisy_latents"])
            self.tokens = {"video": slice(0, video), "action": slice(video, video + action)}
        else:
            self.tokens = {"action" if kwargs.get("action_mode") else "video": slice(None)}

    def _segments(self, layer):
        return [(getattr(self, kind)[layer], tokens) for kind, tokens in self.tokens.items()
                if layer in getattr(self, kind)]

    def _rows(self, layer, name, module, args, out):
        segments = self._segments(layer)
        if not segments:
            return None
        x = args[0]
        add = out.new_zeros(*out.shape[:2], NUM_HEADS, HEAD_DIM)
        for update, tokens in segments:
            proj = getattr(update, name)
            rows = F.linear(x[:, tokens], proj.weight.to(x.dtype), proj.bias.to(x.dtype))
            add[:, tokens, update.heads] = rows.unflatten(2, (-1, HEAD_DIM)).to(out.dtype)
        return (out.unflatten(2, (NUM_HEADS, HEAD_DIM)) + add).flatten(2)

    def _columns(self, layer, module, args, out):
        segments = self._segments(layer)
        if not segments:
            return None
        x = args[0]
        add = torch.zeros_like(out)
        for update, tokens in segments:
            heads = x[:, tokens].unflatten(2, (NUM_HEADS, HEAD_DIM))[:, :, update.heads].flatten(2)
            add[:, tokens] = F.linear(heads, update.o.weight.to(x.dtype)).to(out.dtype)
        return out + add
