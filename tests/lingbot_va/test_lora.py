"""LoRA on the self-attention projections of a small LingBot-VA transformer."""
import copy

import torch
from conftest import run

from headlight.lingbot_va import lora


def test_lora(model, tmp_path):
    adapted = copy.deepcopy(model)
    lora.inject(adapted, rank=77, alpha=77)
    assert len(lora.modules(adapted)) == 4 * len(adapted.blocks)
    assert sum(p.numel() for p in lora.parameters(adapted)) == 4 * len(adapted.blocks) * 77 * 2 * 3072
    for action in (False, True):
        assert torch.equal(run(adapted, action), run(model, action))

    with torch.no_grad():
        for module in lora.modules(adapted).values():
            module.lora_B.normal_(std=0.02)
    assert not torch.equal(run(adapted, False), run(model, False))
    lora.save(adapted, tmp_path)
    restored = copy.deepcopy(model)
    lora.load(restored, tmp_path)
    for action in (False, True):
        assert torch.equal(run(restored, action), run(adapted, action))
