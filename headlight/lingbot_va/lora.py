"""LoRA on the q / k / v / output projections of self-attention in all blocks."""
import json
import math
import re
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

TARGET = re.compile(r"blocks\.\d+\.attn1\.(to_q|to_k|to_v|to_out\.0)$")
INIT_SEED = 1234


class LoRALinear(nn.Module):
    def __init__(self, base, rank, alpha, generator):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.rank, self.alpha = rank, alpha
        bound = 1 / math.sqrt(base.in_features)
        a = (torch.rand(rank, base.in_features, generator=generator) * 2 - 1) * bound
        self.lora_A = nn.Parameter(a.to(base.weight.device))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device))

    def forward(self, x):
        down = F.linear(x, self.lora_A.to(x.dtype))
        return self.base(x) + F.linear(down, self.lora_B.to(x.dtype)) * (self.alpha / self.rank)


def _name(name):
    return name.replace("._checkpoint_wrapped_module", "")


def modules(model):
    return {_name(n): m for n, m in model.named_modules() if isinstance(m, LoRALinear)}


def parameters(model):
    return [p for m in modules(model).values() for p in (m.lora_A, m.lora_B)]


def inject(model, rank, alpha):
    """Replace the target projections of an upstream WanTransformer3DModel by LoRALinear modules."""
    generator = torch.Generator().manual_seed(INIT_SEED)
    for name in sorted(n for n, m in model.named_modules() if isinstance(m, nn.Linear) and TARGET.match(n)):
        parent, _, child = name.rpartition(".")
        base = model.get_submodule(name)
        setattr(model.get_submodule(parent), child, LoRALinear(base, rank, alpha, generator))


def save(model, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mods = modules(model)
    state = {f"{n}.lora_{k}.weight": getattr(m, f"lora_{k}").detach().float().cpu().contiguous()
             for n, m in mods.items() for k in "AB"}
    save_file(state, str(out_dir / "lora.safetensors"))
    first = next(iter(mods.values()))
    (out_dir / "config.json").write_text(json.dumps({"rank": first.rank, "alpha": first.alpha}))


def load(model, path):
    """Inject the trained adapter of `path` into a freshly loaded model."""
    path = Path(path)
    config = json.loads((path / "config.json").read_text())
    inject(model, config["rank"], config["alpha"])
    state = load_file(str(path / "lora.safetensors"))
    for name, module in modules(model).items():
        for k in "AB":
            param = getattr(module, f"lora_{k}")
            param.data = state[f"{name}.lora_{k}.weight"].to(param.device, module.base.weight.dtype)
            param.requires_grad_(False)
