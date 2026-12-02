"""Fine-tune Zero-WAM on the seen RoboTwin tasks with HeadLight, LoRA or full fine-tuning."""
import argparse
import json
import math
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

import wan_va.train as upstream
from wan_va.utils import init_logger

from . import data, heads, lora

RUN = None


def lr_factor(step, warmup, total, floor):
    """Linear warm-up, then cosine decay to `floor` at step `total`."""
    if step < warmup:
        return step / warmup
    t = min(1.0, (step - warmup) / max(1, total - warmup))
    return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * t))


class Trainer(upstream.Trainer):
    def __init__(self, config):
        self.method, recipe = RUN.method, RUN.recipe
        config.update(weight_decay=recipe["weight_decay"], max_norm=recipe["max_grad_norm"],
                      warmup_steps=recipe["warmup_steps"])
        if self.method == "lora":
            apply_ac = upstream.apply_ac

            def inject_then_checkpoint(model):
                lora.inject(model, recipe["rank"], recipe["alpha"])
                apply_ac(model)

            upstream.apply_ac = inject_then_checkpoint
        super().__init__(config)

        model = self.transformer
        if self.method == "headlight":
            model.requires_grad_(False)
            # FSDP needs one backbone parameter in the autograd graph; it is not optimised.
            model.blocks[0].attn1.norm_q.weight.requires_grad_(True)
            self.headlight = heads.HeadLight(heads.load_heads(recipe["video_heads"]),
                                             heads.load_heads(recipe["action_heads"])).to(self.device)
            self.headlight.attach(model)
            # the first of the two backward passes keeps the graph of the compiled attention
            torch._functorch.config.donated_buffer = False
            self.trainable = list(self.headlight.parameters())
        elif self.method == "lora":
            for name, p in model.named_parameters():
                p.requires_grad_(lora.is_lora(name))
            self.trainable = [p for p in model.parameters() if p.requires_grad]
        else:
            self.trainable = list(model.parameters())

        self.optimizer = torch.optim.AdamW(
            self.trainable, lr=config.learning_rate, betas=(config.beta1, config.beta2), eps=1e-8,
            weight_decay=config.weight_decay, fused=True)
        self.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, lambda step: lr_factor(step, config.warmup_steps, config.num_steps,
                                                   recipe["min_lr_ratio"]))
        self.micro_losses = []
        self.metrics = None
        if config.rank == 0:
            n = sum(p.numel() for p in self.trainable)
            upstream.logger.info("%s: %s trainable parameters", self.method, f"{n:,}")
            self.metrics = (Path(config.save_root) / "metrics.jsonl").open("a")

    def _backward(self, video_loss, action_loss, mcp_loss):
        """Action-head updates <- action objective; video-head updates <- video objectives."""
        action = list(self.headlight.action.parameters())
        torch.autograd.backward(action_loss, inputs=action, retain_graph=True)
        torch.autograd.backward(video_loss + mcp_loss, inputs=list(self.headlight.video.parameters()))

    def _average_gradients(self):
        flat = torch.cat([p.grad.reshape(-1) for p in self.trainable])
        dist.all_reduce(flat, op=dist.ReduceOp.AVG)
        offset = 0
        for p in self.trainable:
            p.grad.copy_(flat[offset:offset + p.numel()].view_as(p))
            offset += p.numel()

    def _headlight_step(self, batch, batch_idx):
        batch = self.convert_input_format(batch)
        inputs = self._prepare_input_dict(batch)
        output = self.transformer(inputs, train_mode=True)
        video_loss, action_loss, mcp_losses = self.compute_loss(inputs, output)
        mcp_loss = sum(weight * loss for weight, loss in zip(self.config.mcp_loss_weights, mcp_losses))
        self._backward(video_loss, action_loss, mcp_loss)
        losses = {"latent_loss": video_loss.detach(), "action_loss": action_loss.detach(),
                  "mcp_losses": [loss.detach() for loss in mcp_losses], "mcp_loss": mcp_loss.detach(),
                  "should_log": (batch_idx + 1) % self.gradient_accumulation_steps == 0}
        if not losses["should_log"]:
            return losses

        self._average_gradients()
        max_norm = float(self.config.max_norm)
        grad_norm = torch.nn.utils.clip_grad_norm_(self.trainable, max_norm)
        limit = float(self.config.skip_step_grad_norm_multiplier) * max_norm
        skip = not bool(torch.isfinite(grad_norm)) or float(grad_norm) > limit
        if not skip:
            self.optimizer.step()
        self.lr_scheduler.step()
        self.optimizer.zero_grad()
        losses.update(total_norm=grad_norm, optimizer_step_skipped=skip)
        return losses

    def _train_step(self, batch, batch_idx):
        lr = self.lr_scheduler.get_last_lr()[0]
        if self.method == "headlight":
            losses = self._headlight_step(batch, batch_idx)
        else:
            losses = super()._train_step(batch, batch_idx)
        self.micro_losses.append(torch.stack([losses[k] for k in ("latent_loss", "action_loss", "mcp_loss")]))
        if losses["should_log"]:
            self._log(losses["total_norm"], lr)
        return losses

    def _log(self, grad_norm, lr):
        total = torch.stack(self.micro_losses).sum(0)
        dist.all_reduce(total, op=dist.ReduceOp.AVG)
        self.micro_losses = []
        if self.metrics is not None:
            video_loss, action_loss, mcp_loss = total.tolist()
            row = {"step": self.step + 1, "video_loss": video_loss, "action_loss": action_loss,
                   "multi_chunk_loss": mcp_loss, "grad_norm": float(grad_norm), "lr": lr}
            self.metrics.write(json.dumps(row) + "\n")
            self.metrics.flush()

    def save_checkpoint(self):
        out_dir = self.save_dir / f"step_{self.step}"
        if self.method == "full":
            super().save_checkpoint()
            if self.config.rank == 0:
                (self.save_dir / f"checkpoint_step_{self.step}").rename(out_dir)
            dist.barrier()
            return
        if self.method == "lora":
            state = lora.lora_state(self.transformer)
            if self.config.rank == 0:
                lora.save(out_dir, state, RUN.recipe["rank"], RUN.recipe["alpha"])
        elif self.config.rank == 0:
            self.headlight.save(out_dir)
        dist.barrier()


def main():
    global RUN
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--method", required=True, choices=["headlight", "lora", "full"])
    ap.add_argument("--config", required=True, help="recipe, e.g. configs/zero_wam/headlight.json")
    ap.add_argument("--model-path", required=True, help="post-trained Zero-WAM checkpoint to start from")
    ap.add_argument("--data-root", required=True,
                    help="HumanGen root with robotwin_data, icl_configs and human_latents")
    ap.add_argument("--out", required=True)
    ap.add_argument("--accumulation", type=int, default=1,
                    help="gradient accumulation; effective batch = processes x accumulation")
    RUN = ap.parse_args()
    RUN.recipe = recipe = json.loads(Path(RUN.config).read_text())

    seed = recipe["seed"] + int(os.environ.get("RANK", 0))
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    data.install(recipe["holdout"], recipe["crop_frames"])
    upstream.Trainer = Trainer
    sys.argv = [sys.argv[0], "--config-name", "robotwin_train", "--datasets", "robotwin:1.0",
                "--model-path", RUN.model_path, "--save-root", RUN.out, "--drop-icl", "0",
                "--dataset-path", f"{RUN.data_root}/robotwin_data",
                "--icl-manifest-path", f"{RUN.data_root}/icl_configs/ICL_config_robotwin.json",
                "--human-latent-path", f"{RUN.data_root}/human_latents/robotwin",
                "--learning-rate", str(recipe["learning_rate"]),
                "--gradient-accumulation-steps", str(RUN.accumulation),
                "--num-steps", str(recipe["num_steps"]),
                "--save-interval", str(recipe["save_interval"])]
    upstream.main()


if __name__ == "__main__":
    init_logger()
    main()
