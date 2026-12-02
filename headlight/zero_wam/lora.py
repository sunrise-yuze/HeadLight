"""LoRA on the self-attention q / k / v / output projections of the video and action experts."""
import json
import math
import re
from pathlib import Path

import torch
import torch.nn as nn
from safetensors.torch import load_file, save_file
from torch.distributed.tensor import DTensor

TARGETS = re.compile(r"^blocks\.\d+\.attn1\.(action_)?to_(q|k|v|out\.0)$")
WEIGHTS, CONFIG = "lora.safetensors", "config.json"
INIT_SEED = 1234


class LoRALinear(nn.Module):
    def __init__(self, base, rank, alpha):
        super().__init__()
        kwargs = {"bias": False, "dtype": base.weight.dtype, "device": base.weight.device}
        self.base = base
        self.scale = alpha / rank
        self.lora_A = nn.Linear(base.in_features, rank, **kwargs)
        self.lora_B = nn.Linear(rank, base.out_features, **kwargs)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x):
        return self.base(x) + self.lora_B(self.lora_A(x)) * self.scale


def inject(model, rank, alpha):
    """Wrap every target projection of an unwrapped transformer in a LoRALinear."""
    names = [n for n, m in model.named_modules() if TARGETS.match(n) and isinstance(m, nn.Linear)]
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(INIT_SEED)
        for name in names:
            parent, _, child = name.rpartition(".")
            setattr(model.get_submodule(parent), child, LoRALinear(model.get_submodule(name), rank, alpha))
    return names


def is_lora(name):
    return ".lora_A." in name or ".lora_B." in name


def lora_state(model):
    """LoRA tensors under plain module names; gathers sharded parameters (call on every rank)."""
    state = {}
    for name, p in model.named_parameters():
        if is_lora(name):
            full = p.full_tensor() if isinstance(p, DTensor) else p
            state[name.replace("_checkpoint_wrapped_module.", "")] = full.detach().float().cpu().contiguous()
    return state


def save(out_dir, state, rank, alpha):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(state, str(out_dir / WEIGHTS))
    (out_dir / CONFIG).write_text(json.dumps({"rank": rank, "alpha": alpha}) + "\n")


def load(model, path):
    """Install the LoRA saved in `path` into a loaded transformer."""
    config = json.loads((Path(path) / CONFIG).read_text())
    inject(model, config["rank"], config["alpha"])
    result = model.load_state_dict(load_file(str(Path(path) / WEIGHTS)), strict=False)
    missing = [k for k in result.missing_keys if is_lora(k)]
    if missing or result.unexpected_keys:
        raise KeyError(f"LoRA weights do not match the model: missing {missing}, "
                       f"unexpected {result.unexpected_keys}")
    model.requires_grad_(False)

