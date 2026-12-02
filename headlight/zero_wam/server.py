"""Zero-WAM inference server with HeadLight updates, a LoRA, or ablated video heads."""
import argparse

import torch

import wan_va.wan_va_server as upstream
from wan_va.modules.utils import load_text_encoder
from wan_va.utils.Simple_Remote_Infer.deploy.websocket_policy_server import WebsocketPolicyServer

from . import heads, lora


def _text_encoder_on_cpu(path, torch_dtype, torch_device):
    return load_text_encoder(path, torch_dtype=torch_dtype, torch_device="cpu")


upstream.load_text_encoder = _text_encoder_on_cpu
upstream.save_async = lambda *args, **kwargs: None


class Server(upstream.VA_Server):
    def __init__(self, config, headlight=None, lora_dir=None, ablate=None):
        super().__init__(config)
        if lora_dir:
            lora.load(self.transformer, lora_dir)
        if headlight:
            self.headlight = heads.HeadLight.load(headlight).to(self.device).requires_grad_(False)
            self.headlight.attach(self.transformer)
        if ablate:
            heads.ablate(self.transformer, heads.load_heads(ablate))

    @torch.no_grad()
    def infer(self, obs):
        if obs.get("reset", False):
            torch.manual_seed(int(obs.get("seed", 0)))
        return super().infer(obs)

    def _cache_icl_context(self, video_path, latent_path):
        # the human demonstration is encoded with all heads intact
        with heads.ablation_paused():
            return super()._cache_icl_context(video_path, latent_path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-path", required=True,
                    help="checkpoint root with transformer, vae, text_encoder and tokenizer")
    ap.add_argument("--transformer", help="transformer directory used in place of the one under --model-path")
    ap.add_argument("--headlight", help="directory with headlight.safetensors and config.json")
    ap.add_argument("--lora", help="directory with lora.safetensors and config.json")
    ap.add_argument("--ablate", help="head-set JSON: video heads zeroed on the robot's own video tokens")
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--save-root", default="outputs/zero_wam/server")
    args = ap.parse_args()

    if args.transformer:
        resolve = upstream.resolve_model_component
        upstream.resolve_model_component = lambda root, part: (
            args.transformer if part == "transformer" else resolve(root, part))
    config = upstream.VA_CONFIGS["robotwin"]
    config.update(model_path=args.model_path, save_root=args.save_root, rank=0, local_rank=0, world_size=1)
    server = Server(config, args.headlight, args.lora, args.ablate)
    WebsocketPolicyServer(server, host=config.host, port=args.port).serve_forever()


if __name__ == "__main__":
    upstream.init_logger()
    main()
