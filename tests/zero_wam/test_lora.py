import torch
import torch.nn as nn
from conftest import randomize, train_input

from headlight.zero_wam import lora


def attention_stub(num_layers, dim, device=None):
    def attn():
        names = ["to_q", "to_k", "to_v", "action_to_q", "action_to_k", "action_to_v"]
        module = nn.ModuleDict({n: nn.Linear(dim, dim, device=device) for n in names})
        module["to_out"] = nn.ModuleList([nn.Linear(dim, dim, device=device), nn.Dropout(0.0)])
        module["action_to_out"] = nn.ModuleList([nn.Linear(dim, dim, device=device), nn.Dropout(0.0)])
        module["norm_q"] = nn.RMSNorm(dim, device=device)
        return module

    blocks = nn.ModuleList([nn.ModuleDict({"attn1": attn(), "attn2": attn()}) for _ in range(num_layers)])
    return nn.ModuleDict({"blocks": blocks})


def test_parameter_count():
    net = attention_stub(30, 3072, device="meta")
    names = lora.inject(net, 77, 77)
    assert len(names) == 240
    assert sum(p.numel() for n, p in net.named_parameters() if lora.is_lora(n)) == 113_541_120


def test_save_load(tmp_path):
    torch.manual_seed(0)
    net = attention_stub(2, 16)
    weights = {k: v.clone() for k, v in net.state_dict().items()}
    x = torch.randn(3, 16)
    lora.inject(net, 4, 8)
    assert torch.equal(net.blocks[1].attn1.to_q(x), nn.functional.linear(
        x, weights["blocks.1.attn1.to_q.weight"], weights["blocks.1.attn1.to_q.bias"]))
    randomize(net.blocks[1].attn1.to_q.lora_B)
    randomize(net.blocks[0].attn1.action_to_out[0].lora_B)
    state = lora.lora_state(net)
    assert len(state) == 32 and "blocks.0.attn1.action_to_out.0.lora_A.weight" in state
    lora.save(tmp_path, state, 4, 8)

    fresh = attention_stub(2, 16)
    fresh.load_state_dict(weights)
    lora.load(fresh, tmp_path)
    assert torch.equal(fresh.blocks[1].attn1.to_q(x), net.blocks[1].attn1.to_q(x))
    assert not torch.equal(fresh.blocks[1].attn1.to_q(x), fresh.blocks[1].attn1.to_q.base(x))


def test_fresh_lora_is_identity(model):
    reference = model(train_input(), train_mode=True)
    assert len(lora.inject(model, 4, 4)) == 16
    patched = model(train_input(), train_mode=True)
    assert all(torch.equal(a, b) for a, b in zip(reference, patched))
