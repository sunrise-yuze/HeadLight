import pytest
import torch
from conftest import ACTION_HEADS, DEVICE, VIDEO_HEADS, randomize, train_input

from headlight.zero_wam import heads
from headlight.zero_wam.train import Trainer, lr_factor


def test_learning_rate_schedule():
    assert lr_factor(0, 200, 2000, 0.1) == 0.0
    assert lr_factor(100, 200, 2000, 0.1) == 0.5
    assert lr_factor(200, 200, 2000, 0.1) == 1.0
    assert lr_factor(1100, 200, 2000, 0.1) == pytest.approx(0.55)
    assert lr_factor(2000, 200, 2000, 0.1) == pytest.approx(0.1)


def test_each_pathway_follows_its_own_objective(model):
    headlight = heads.HeadLight(VIDEO_HEADS, ACTION_HEADS).to(DEVICE)
    randomize(headlight)
    headlight.attach(model)
    video_out, action_out = model(train_input(), train_mode=True)
    video_loss, action_loss = video_out.float().square().mean(), action_out.float().square().mean()
    video, action = list(headlight.video.parameters()), list(headlight.action.parameters())

    def grad(loss, params):
        return torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True, materialize_grads=True)

    video_ref, action_ref = grad(video_loss, video), grad(action_loss, action)
    video_from_action = grad(action_loss, video)

    trainer = Trainer.__new__(Trainer)
    trainer.headlight = headlight
    trainer._backward(video_loss, action_loss, video_loss.new_zeros(()))

    assert all(torch.equal(p.grad, g) and g.abs().max() > 0 for p, g in zip(video, video_ref))
    assert all(torch.equal(p.grad, g) and g.abs().max() > 0 for p, g in zip(action, action_ref))
    # the action objective reaches the video-head updates through joint attention; the routing removes it
    assert any(g.abs().max() > 0 for g in video_from_action)
    assert all(p.grad is None for p in model.parameters())
