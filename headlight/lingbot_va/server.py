"""Inference server: the upstream LingBot-VA server with optional HeadLight updates or a LoRA."""
import argparse
import os
from pathlib import Path

import torch
import wan_va.wan_va_server as upstream

from . import heads, lora

upstream.save_async = lambda *args, **kwargs: None


class Server(upstream.VA_Server):
    def __init__(self, config, args):
        load_transformer = upstream.load_transformer

        def load(path, **kwargs):
            model = load_transformer(str(Path(args.model_path) / "transformer"), **kwargs)
            if args.lora:
                lora.load(model, args.lora)
            return model

        upstream.load_transformer = load
        super().__init__(config)
        if args.headlight:
            heads.HeadLight.load(args.headlight).to(self.device, self.dtype).attach(self.transformer)

    @torch.no_grad()
    def infer(self, obs):
        if obs.get("reset") and "seed" in obs:
            torch.manual_seed(int(obs["seed"]))
        return super().infer(obs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True, help="directory with the transformer to serve")
    parser.add_argument("--base", default="checkpoints/lingbot_va/lingbot-va-base",
                        help="LingBot-VA checkpoint with vae, tokenizer and text_encoder")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--headlight", help="directory with headlight.safetensors and config.json")
    group.add_argument("--lora", help="directory with lora.safetensors and config.json")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--save-root", default="outputs/lingbot_va/server")
    args = parser.parse_args()

    config = upstream.VA_CONFIGS["robotwin"]
    config.wan22_pretrained_model_name_or_path = args.base
    config.save_root = args.save_root
    config.rank = int(os.environ.get("RANK", 0))
    config.local_rank = int(os.environ.get("LOCAL_RANK", 0))
    config.world_size = int(os.environ.get("WORLD_SIZE", 1))
    upstream.init_distributed(config.world_size, config.local_rank, config.rank)
    upstream.run_async_server_mode(Server(config, args), config.local_rank, config.host, args.port)


if __name__ == "__main__":
    upstream.init_logger()
    main()
