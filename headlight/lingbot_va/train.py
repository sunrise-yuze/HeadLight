"""Fine-tuning of LingBot-VA on the 43 seen RoboTwin tasks with HeadLight, LoRA or full fine-tuning."""
import argparse
import json
import math
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch._functorch.config
import torch.distributed as dist
import wan_va.train as upstream
from safetensors.torch import save_file
from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict
from torch.utils.data import DataLoader, DistributedSampler

from . import heads, lora
from .data import LatentDataset

logger = upstream.logger


def lr_factor(step, warmup, total, floor, decay_start):
    """Linear warm-up, the peak rate until `decay_start`, then cosine decay to `floor` at `total`."""
    if step < warmup:
        return step / warmup
    if step < decay_start:
        return 1.0
    progress = (step - decay_start) / (total - decay_start)
    return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * progress))


class Trainer:
    _add_noise = upstream.Trainer._add_noise
    _prepare_input_dict = upstream.Trainer._prepare_input_dict
    compute_loss = upstream.Trainer.compute_loss
    convert_input_format = upstream.Trainer.convert_input_format

    def __init__(self, args, recipe, config):
        self.method, self.recipe, self.out = args.method, recipe, Path(args.out)
        self.rank, self.world = config.rank, config.world_size
        self.device = torch.device(f"cuda:{config.local_rank}")
        self.patch_size = config.patch_size
        assert recipe["batch_size"] % self.world == 0, "the batch size must be a multiple of the GPU count"
        self.gradient_accumulation_steps = recipe["batch_size"] // self.world

        self.updates = None
        init = args.init or recipe["init"]
        if self.method == "full":
            model = upstream.load_transformer(init, torch_dtype=torch.float32, torch_device="cpu",
                                              attn_mode="flex")
            upstream.apply_ac(model)
            self.model = upstream._configure_model(model=model, shard_fn=upstream.shard_model,
                                                   param_dtype=config.param_dtype, device=self.device,
                                                   eval_mode=False)
            self.model.requires_grad_(True)
            self.params = list(self.model.parameters())
        else:
            model = upstream.load_transformer(init, torch_dtype=torch.bfloat16, torch_device="cpu",
                                              attn_mode="flex")
            model.to(torch.bfloat16).requires_grad_(False)
            if self.method == "lora":
                lora.inject(model, recipe["rank"], recipe["alpha"])
            upstream.apply_ac(model)
            self.model = model.to(self.device)
            if self.method == "headlight":
                self.updates = heads.HeadLight(heads.load_heads(recipe["video_heads"]),
                                               heads.load_heads(recipe["action_heads"])).to(self.device)
                self.updates.attach(self.model)
                # the two backward passes share one graph
                torch._functorch.config.donated_buffer = False
                self.params = list(self.updates.parameters())
            else:
                self.params = lora.parameters(self.model)
        self.model.train()

        self.optimizer = torch.optim.AdamW(self.params, lr=recipe["learning_rate"], betas=(0.9, 0.95),
                                           eps=1e-8, weight_decay=recipe["weight_decay"], fused=True)
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lambda step: lr_factor(
            step, recipe["warmup_steps"], recipe["num_steps"], recipe["min_lr_ratio"],
            recipe.get("lr_decay_start", recipe["warmup_steps"])))

        dataset = LatentDataset(args.latents, config.cfg_prob)
        self.sampler = DistributedSampler(dataset, num_replicas=self.world, rank=self.rank, shuffle=True,
                                          seed=42)
        self.loader = DataLoader(dataset, batch_size=1, sampler=self.sampler, num_workers=config.load_worker)
        self.batches = iter(self.loader)
        self.train_scheduler_latent = upstream.FlowMatchScheduler(
            shift=config.snr_shift, sigma_min=0.0, extra_one_step=True)
        self.train_scheduler_latent.set_timesteps(1000, training=True)
        self.train_scheduler_action = upstream.FlowMatchScheduler(
            shift=config.action_snr_shift, sigma_min=0.0, extra_one_step=True)
        self.train_scheduler_action.set_timesteps(1000, training=True)
        if self.rank == 0:
            logger.info("%s: %.2f M trainable parameters, %d GPUs x %d accumulated batches", self.method,
                        sum(p.numel() for p in self.params) / 1e6, self.world,
                        self.gradient_accumulation_steps)

    def next_batch(self):
        try:
            return next(self.batches)
        except StopIteration:
            self.sampler.set_epoch(self.sampler.epoch + 1)
            self.batches = iter(self.loader)
            return next(self.batches)

    def accumulate(self):
        """Forward and backward of one batch; HeadLight routes each loss to its own pathway."""
        inputs = self._prepare_input_dict(self.convert_input_format(self.next_batch()))
        video_loss, action_loss = self.compute_loss(inputs, self.model(inputs, train_mode=True))
        if self.updates is None:
            (video_loss + action_loss).backward()
        else:
            torch.autograd.backward(action_loss, inputs=list(self.updates.action.parameters()),
                                    retain_graph=True)
            torch.autograd.backward(video_loss, inputs=list(self.updates.video.parameters()))
        return torch.stack([video_loss.detach(), action_loss.detach()])

    def update(self):
        if self.method != "full" and self.world > 1:
            grads = torch.cat([p.grad.reshape(-1) for p in self.params])
            dist.all_reduce(grads, op=dist.ReduceOp.AVG)
            offset = 0
            for p in self.params:
                p.grad.copy_(grads[offset:offset + p.numel()].view_as(p))
                offset += p.numel()
        norm = torch.nn.utils.clip_grad_norm_(self.params, self.recipe["max_grad_norm"])
        self.optimizer.step()
        self.scheduler.step()
        self.optimizer.zero_grad(set_to_none=True)
        return float(norm.full_tensor() if hasattr(norm, "full_tensor") else norm)

    def save(self, step):
        out = self.out / f"step_{step}"
        if self.method == "full":
            options = StateDictOptions(full_state_dict=True, cpu_offload=True)
            state = get_model_state_dict(self.model, options=options)
            if self.rank == 0:
                (out / "transformer").mkdir(parents=True, exist_ok=True)
                state = {k: v.to(torch.bfloat16).contiguous() for k, v in state.items()}
                save_file(state, str(out / "transformer" / "diffusion_pytorch_model.safetensors"))
                config = {k: v for k, v in self.model.config.items() if k != "_name_or_path"}
                (out / "transformer" / "config.json").write_text(json.dumps(config, indent=2))
        elif self.rank == 0:
            if self.method == "headlight":
                self.updates.save(out)
            else:
                lora.save(self.model, out)
        dist.barrier()

    def train(self):
        num_steps = self.recipe["num_steps"]
        for step in range(1, num_steps + 1):
            losses = sum(self.accumulate() for _ in range(self.gradient_accumulation_steps))
            lr = self.scheduler.get_last_lr()[0]
            norm = self.update()
            upstream.dist_mean(losses)
            if self.rank == 0 and (step % 10 == 0 or step == 1):
                logger.info("step %d/%d video loss %.4f action loss %.4f grad norm %.3f lr %.2e", step,
                            num_steps, losses[0], losses[1], norm, lr)
            if step % self.recipe["save_interval"] == 0 or step == num_steps:
                self.save(step)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", required=True, choices=["headlight", "lora", "full"])
    parser.add_argument("--config", required=True,
                        help="configs/lingbot_va/{base_43tasks,headlight,lora,full_ft}.json")
    parser.add_argument("--latents", default="data/robotwin_clean50_latents")
    parser.add_argument("--init", help="transformer directory to start from (default: the config's)")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    recipe = json.loads(Path(args.config).read_text())

    config = upstream.VA_CONFIGS["robotwin_train"]
    config.rank = int(os.environ.get("RANK", 0))
    config.local_rank = int(os.environ.get("LOCAL_RANK", 0))
    config.world_size = int(os.environ.get("WORLD_SIZE", 1))
    upstream.init_distributed(config.world_size, config.local_rank, config.rank)
    seed = recipe["seed"] + config.rank
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    Trainer(args, recipe, config).train()
    dist.destroy_process_group()


if __name__ == "__main__":
    upstream.init_logger()
    main()
