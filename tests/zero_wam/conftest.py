import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "third_party" / "Zero-WAM")]

import wan_va.modules.icl_model as icl  # noqa: E402
from torch.nn.attention.flex_attention import flex_attention  # noqa: E402
from wan_va.modules.icl_model import WanICLTransformer3DModel  # noqa: E402
from wan_va.utils import get_mesh_id  # noqa: E402

torch._functorch.config.donated_buffer = False
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
if DEVICE == "cpu":
    # the compiled flex attention has no CPU backward
    icl._compiled_flex_attention = lambda q, k, v, block_mask, kernel_options: flex_attention(
        q, k, v, block_mask=block_mask)
VIDEO_HEADS = [[0, 1], [1, 5], [1, 20]]
ACTION_HEADS = [[0, 3], [1, 5]]


@pytest.fixture
def model():
    """Two blocks with the head layout of Zero-WAM (24 heads x 128 dims)."""
    torch.manual_seed(0)
    net = WanICLTransformer3DModel(
        patch_size=(1, 1, 1), num_attention_heads=24, attention_head_dim=128, in_channels=4,
        out_channels=4, action_dim=3, text_dim=8, freq_dim=4, ffn_dim=16, num_layers=2,
        rope_max_seq_len=32, action_inner_dim=3072, action_ffn_dim=16, attn_window=4, enable_mcp=False)
    return net.to(device=DEVICE, dtype=torch.bfloat16).eval().requires_grad_(False)


def train_input():
    gen = torch.Generator().manual_seed(1)

    def rand(*shape):
        return torch.randn(*shape, generator=gen).to(device=DEVICE, dtype=torch.bfloat16)

    def stream(data, grid):
        zeros = torch.zeros(1, 2, device=DEVICE)
        return {"noisy_latents": data, "latent": data.clone(), "timesteps": zeros,
                "cond_timesteps": zeros.clone(), "grid_id": grid.to(DEVICE)[None]}

    return {
        "latent_dict": stream(rand(1, 4, 2, 1, 2), get_mesh_id(2, 1, 2, 0)),
        "action_dict": stream(rand(1, 3, 2, 2, 1), get_mesh_id(2, 2, 1, 1, action=False)),
        "icl_latent_dict": {"latent": rand(1, 4, 2, 1, 2), "timesteps": torch.zeros(1, 2, device=DEVICE),
                            "grid_id": get_mesh_id(2, 1, 2, 0, h_shift=4).to(DEVICE)[None]},
        "text_emb": rand(1, 4, 8),
        "encoder_seq_ids": torch.tensor([0, 0, 1, 1], device=DEVICE),
        "chunk_size": 2, "max_frame_chunk_size": 4, "window_size": 4,
    }


def stream_input(mode, cache_type, frame_id, seed):
    gen = torch.Generator().manual_seed(seed)
    if mode == "video":
        shape, grid = (1, 4, 1, 1, 2), get_mesh_id(1, 1, 2, 0)
        stream_key, grid_key = "latent_res_lst", "latent_grid_id"
    else:
        shape, grid = (1, 3, 1, 2, 1), get_mesh_id(1, 2, 1, 1, action=False)
        stream_key, grid_key = "action_res_lst", "action_grid_id"
    n = grid.shape[1]
    return {
        stream_key: {"noisy_latents": torch.randn(shape, generator=gen).to(DEVICE, torch.bfloat16),
                     "timesteps": torch.zeros(1, device=DEVICE),
                     "cache_type_ids": torch.full([n], cache_type, device=DEVICE, dtype=torch.int)},
        grid_key: grid.to(DEVICE),
        "current_seq_ids": torch.zeros(n, device=DEVICE, dtype=torch.int),
        "current_frame_ids": torch.full([n], frame_id, device=DEVICE, dtype=torch.int),
        "encoder_seq_ids": torch.zeros(2, device=DEVICE, dtype=torch.int),
        "text_emb": torch.randn(1, 2, 8, generator=gen).to(DEVICE, torch.bfloat16),
    }


def randomize(module, scale=0.02):
    gen = torch.Generator().manual_seed(2)
    with torch.no_grad():
        for p in module.parameters():
            p.copy_(torch.randn(p.shape, generator=gen) * scale)
