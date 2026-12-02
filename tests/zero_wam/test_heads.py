import torch
import torch.nn as nn
from conftest import ACTION_HEADS, DEVICE, ROOT, VIDEO_HEADS, randomize, stream_input, train_input
from wan_va.modules.icl_model import ICL_CACHE_TYPE, PREDICTION_CACHE_TYPE

from headlight.zero_wam import heads
from headlight.zero_wam.heads import DIM, HEAD_DIM, HeadLight


def rollout(model, demo=lambda: torch.no_grad()):
    """Demonstration prefill, one video call and one action call of the streaming interface."""
    model.clear_cache("pos")
    with torch.no_grad():
        with demo():
            model(stream_input("video", ICL_CACHE_TYPE, 0, 3), update_cache=1, mode="forward_latent_only")
        video = model(stream_input("video", PREDICTION_CACHE_TYPE, 2, 4), update_cache=1,
                      mode="forward_latent_only")
        action = model(stream_input("action", PREDICTION_CACHE_TYPE, 3, 5), mode="forward_action_only")
    model.clear_cache("pos")
    return video, action


def test_parameter_count():
    video = heads.load_heads(ROOT / "configs/zero_wam/heads/next_interaction.json")
    action = heads.load_heads(ROOT / "configs/zero_wam/heads/motion.json")
    assert (len(video), len(action)) == (24, 48)
    assert heads.num_parameters(HeadLight(video[:1], [])) == 1_573_248
    assert heads.num_parameters(HeadLight(video, action)) == 113_273_856


def test_save_load(tmp_path):
    headlight = HeadLight(VIDEO_HEADS, ACTION_HEADS)
    randomize(headlight)
    headlight.save(tmp_path)
    loaded = HeadLight.load(tmp_path)
    assert loaded.config() == headlight.config()
    assert sorted(loaded.state_dict()) == sorted(headlight.state_dict())
    assert "video.1.q.weight" in loaded.state_dict() and "action.0.o.weight" in loaded.state_dict()
    assert all(torch.equal(v, headlight.state_dict()[k]) for k, v in loaded.state_dict().items())


def test_merged_weights_match_runtime_updates():
    torch.manual_seed(0)
    headlight = HeadLight([[0, 2], [0, 7]], [[0, 5]])
    randomize(headlight)
    x = torch.randn(1, 5, DIM)
    for expert in (headlight.video, headlight.action):
        update = expert["0"]
        rows = (update.heads[:, None] * HEAD_DIM + torch.arange(HEAD_DIM)).flatten()
        for name in ("q", "k", "v"):
            base, delta = nn.Linear(DIM, DIM), getattr(update, name)
            weight = base.weight.detach().clone().index_add_(0, rows, delta.weight.detach())
            bias = base.bias.detach().clone().index_add_(0, rows, delta.bias.detach())
            runtime = heads._add(base(x), heads._linear(x, delta), update.heads)
            assert torch.allclose(runtime, nn.functional.linear(x, weight, bias), atol=1e-5)
        out = nn.Linear(DIM, DIM)
        weight = out.weight.detach().clone().index_add_(1, rows, update.o.weight.detach())
        merged = nn.functional.linear(x, weight, out.bias)
        assert torch.allclose(heads._output(x, [out, nn.Identity()], update), merged, atol=1e-5)


def test_zero_updates_are_identity(model):
    reference = model(train_input(), train_mode=True), rollout(model)
    HeadLight(VIDEO_HEADS, ACTION_HEADS).to(DEVICE).attach(model)
    patched = model(train_input(), train_mode=True), rollout(model)
    for ref, out in zip(reference, patched):
        assert all(torch.equal(a, b) for a, b in zip(ref, out))


def test_updates_change_both_streams(model):
    reference = model(train_input(), train_mode=True)
    headlight = HeadLight(VIDEO_HEADS, ACTION_HEADS).to(DEVICE)
    randomize(headlight)
    headlight.attach(model)
    patched = model(train_input(), train_mode=True)
    assert all(torch.isfinite(b).all() and not torch.equal(a, b) for a, b in zip(reference, patched))


def test_ablation_zeroes_video_heads_on_robot_tokens_only(model):
    reference = rollout(model)
    state = {"on": False}

    def zero(layer_heads):
        def hook(module, args):
            if not state["on"]:
                return None
            x = args[0].clone()
            for h in layer_heads:
                x[..., h * HEAD_DIM:(h + 1) * HEAD_DIM] = 0
            return (x,)
        return hook

    class RobotOnly:
        def __enter__(self):
            state["on"] = False

        def __exit__(self, *exc):
            state["on"] = True

    hooks = [model.blocks[layer].attn1.to_out[0].register_forward_pre_hook(zero(hs))
             for layer, hs in heads.by_layer(VIDEO_HEADS).items()]
    expected = rollout(model, RobotOnly)
    for hook in hooks:
        hook.remove()

    heads.ablate(model, VIDEO_HEADS)
    ablated = rollout(model, heads.ablation_paused)
    assert all(torch.equal(a, b) for a, b in zip(expected, ablated))
    assert not torch.equal(reference[0], ablated[0])
    everywhere = rollout(model)
    assert not torch.equal(everywhere[0], ablated[0])
