"""A small LingBot-VA transformer with the real head geometry and one inference call on it."""
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "third_party" / "lingbot-va")]

import wan_va.wan_va_server as upstream  # noqa: E402


@pytest.fixture(scope="session")
def model():
    torch.manual_seed(0)
    model = sys.modules["modules.model"].WanTransformer3DModel(ffn_dim=256, num_layers=2, attn_mode="torch")
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p) * 0.02)
    return model.eval().requires_grad_(False)


def run(model, action, frames=2):
    """Output of a video call or an action call on fixed random inputs."""
    generator = torch.Generator().manual_seed(1)
    shape = (1, 30, frames, 16, 1) if action else (1, 48, frames, 8, 8)
    grid = (frames, 16, 1) if action else (frames, 4, 4)
    inputs = {"noisy_latents": torch.randn(shape, generator=generator),
              "timesteps": torch.full((1, frames), 500.0),
              "grid_id": upstream.get_mesh_id(*grid, int(action), 1, 0, action=action)[None],
              "text_emb": torch.randn(1, 512, 4096, generator=generator)}
    with torch.no_grad():
        return model(inputs, action_mode=action)
