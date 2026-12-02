"""Token-routed head updates on a small LingBot-VA transformer with the real head geometry."""
import copy
from types import SimpleNamespace

import torch
from conftest import run

from headlight.lingbot_va import heads

VIDEO_HEADS = [(0, 1), (0, 5), (1, 6), (1, 16)]
ACTION_HEADS = [(0, 5), (0, 7), (1, 2), (1, 23)]


def randomize(pathway):
    generator = torch.Generator().manual_seed(2)
    with torch.no_grad():
        for p in pathway.parameters():
            p.copy_(torch.randn(p.shape, generator=generator) * 0.02)


def attached(model, video=False, action=False):
    model = copy.deepcopy(model)
    updates = heads.HeadLight(VIDEO_HEADS, ACTION_HEADS)
    if video:
        randomize(updates.video)
    if action:
        randomize(updates.action)
    updates.attach(model)
    return model, updates


def test_parameter_counts():
    per_head = 3 * (heads.DIM * heads.HEAD_DIM + heads.HEAD_DIM) + heads.DIM * heads.HEAD_DIM
    assert per_head == 1_573_248
    updates = heads.HeadLight(VIDEO_HEADS, ACTION_HEADS)
    assert sum(p.numel() for p in updates.parameters()) == 8 * per_head


def test_zero_update_is_identity(model):
    updated, _ = attached(model)
    for action in (False, True):
        assert torch.equal(run(updated, action), run(model, action))


def test_token_routing(model):
    video_only, _ = attached(model, video=True)
    assert torch.equal(run(video_only, action=True), run(model, action=True))
    assert not torch.equal(run(video_only, action=False), run(model, action=False))
    action_only, _ = attached(model, action=True)
    assert torch.equal(run(action_only, action=False), run(model, action=False))
    assert not torch.equal(run(action_only, action=True), run(model, action=True))


def test_training_sequence_routing():
    updates = heads.HeadLight(VIDEO_HEADS, ACTION_HEADS)
    randomize(updates)
    batch = {"latent_dict": {"noisy_latents": torch.zeros(1, 48, 1, 4, 4)},
             "action_dict": {"noisy_latents": torch.zeros(1, 30, 1, 2, 1)}}
    updates._route(SimpleNamespace(patch_size=(1, 2, 2)), (batch,), {"train_mode": True})
    assert updates.tokens == {"video": slice(0, 8), "action": slice(8, 12)}

    x = torch.randn(1, 16, heads.DIM)
    base = torch.randn(1, 16, heads.DIM)
    split = (heads.NUM_HEADS, heads.HEAD_DIM)
    rows = (updates._rows("0", "q", None, (x,), base) - base).unflatten(2, split)
    video, action, padding = rows[:, :8], rows[:, 8:12], rows[:, 12:]
    assert video[:, :, [1, 5]].abs().sum() > 0 and action[:, :, [5, 7]].abs().sum() > 0
    assert video[:, :, [h for h in range(24) if h not in (1, 5)]].abs().sum() == 0
    assert action[:, :, [h for h in range(24) if h not in (5, 7)]].abs().sum() == 0
    assert padding.abs().sum() == 0
    columns = updates._columns("0", None, (x,), base) - base
    assert columns[:, :12].abs().sum() > 0 and columns[:, 12:].abs().sum() == 0


def test_update_equals_merged_weights(model):
    updated, updates = attached(model, video=True)
    merged = copy.deepcopy(model)
    for layer, update in updates.video.items():
        attn = merged.blocks[int(layer)].attn1
        rows = (update.heads[:, None] * heads.HEAD_DIM + torch.arange(heads.HEAD_DIM)).flatten()
        for name in "qkv":
            proj, added = getattr(attn, f"to_{name}"), getattr(update, name)
            proj.weight.data[rows] += added.weight
            proj.bias.data[rows] += added.bias
        attn.to_out[0].weight.data[:, rows] += update.o.weight
    assert torch.allclose(run(updated, action=False), run(merged, action=False), atol=1e-4, rtol=1e-4)


def test_save_and_load(tmp_path):
    updates = heads.HeadLight(VIDEO_HEADS, ACTION_HEADS)
    randomize(updates)
    updates.save(tmp_path)
    loaded = heads.HeadLight.load(tmp_path)
    assert loaded.video_heads == updates.video_heads and loaded.action_heads == updates.action_heads
    assert sorted(loaded.state_dict()) == sorted(updates.state_dict())
    assert "video.0.q.weight" in loaded.state_dict() and "action.1.o.weight" in loaded.state_dict()
    assert all(torch.equal(v, updates.state_dict()[k]) for k, v in loaded.state_dict().items())
