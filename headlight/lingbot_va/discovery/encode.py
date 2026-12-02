"""Model inputs of the sampled episodes: video latents, instruction embedding and normalised actions."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from diffusers.pipelines.wan.pipeline_wan import prompt_clean
from safetensors.torch import save_file
from wan_va.configs import VA_CONFIGS
from wan_va.dataset.lerobot_latent_dataset import get_relative_pose
from wan_va.modules.utils import WanVAEStreamingWrapper, load_text_encoder, load_tokenizer, load_vae

from ..data import CAMERAS as CAMERA_SIZE
from .episodes import CAMERAS, STRIDE, load_episodes, parquet_path, read_frames, video_path

CONFIG = VA_CONFIGS["robotwin"]
KEY_FRAME = 4                  # recorded frames per encoded video frame


class Encoder:
    def __init__(self, checkpoint, device):
        self.device, self.dtype = device, CONFIG.param_dtype
        vae = load_vae(f"{checkpoint}/vae", self.dtype, device)
        self.third_person, self.wrists = WanVAEStreamingWrapper(vae), WanVAEStreamingWrapper(vae)
        self.tokenizer = load_tokenizer(f"{checkpoint}/tokenizer")
        self.text_encoder = load_text_encoder(f"{checkpoint}/text_encoder", self.dtype, device)
        self.mean = torch.tensor(vae.config.latents_mean, device=device).view(1, -1, 1, 1, 1)
        self.inverse_std = (1.0 / torch.tensor(vae.config.latents_std, device=device)).view(1, -1, 1, 1, 1)

    @torch.no_grad()
    def text(self, prompt, length=512):
        tokens = self.tokenizer([prompt_clean(prompt)], padding="max_length", max_length=length,
                                truncation=True, add_special_tokens=True, return_attention_mask=True,
                                return_tensors="pt")
        ids, mask = tokens.input_ids.to(self.device), tokens.attention_mask.to(self.device)
        n = int(mask.sum())
        embedding = self.text_encoder(ids, mask).last_hidden_state.to(self.dtype)[0, :n]
        return torch.cat([embedding, embedding.new_zeros(length - n, embedding.shape[1])])

    @torch.no_grad()
    def chunk(self, frames):
        """{camera: uint8 [T, 480, 640, 3]} -> normalised latents, wrist views above the third-person view."""
        videos = []
        for camera in CAMERAS:
            x = torch.from_numpy(frames[camera]).float().permute(3, 0, 1, 2)
            x = F.interpolate(x, size=CAMERA_SIZE[camera], mode="bilinear", align_corners=False)
            videos.append((x[None] / 255.0 * 2.0 - 1.0).to(self.device).to(self.dtype))
        third = self.third_person.encode_chunk(videos[0])
        wrists = self.wrists.encode_chunk(torch.cat(videos[1:]))
        mean = torch.cat([torch.cat(wrists.split(1), dim=-1), third], dim=-2).chunk(2, dim=1)[0]
        return ((mean.float() - self.mean) * self.inverse_std).to(mean)

    def video(self, data, episode):
        """Latents [48, frames, 24, 20], encoded in the chunks the inference server uses."""
        keys = range(0, STRIDE * (episode["frames"] - 1) + 1, KEY_FRAME)
        frames = {}
        for camera in CAMERAS:
            decoded = read_frames(video_path(data, episode, camera), keys)
            frames[camera] = np.stack([decoded[i] for i in keys])
        self.third_person.clear_cache()
        self.wrists.clear_cache()
        starts = [0, 1, *range(5, len(keys), 8)]
        chunks = [self.chunk({c: x[a:b] for c, x in frames.items()})
                  for a, b in zip(starts, starts[1:] + [len(keys)])]
        return torch.cat(chunks, dim=2)[0]


def actions(data, episode):
    """Actions as the training dataset prepares them: [30, frames, 16, 1]."""
    frames = episode["frames"]
    a = np.stack(pd.read_parquet(parquet_path(data, episode), columns=["action"])["action"].to_numpy())
    a = a.astype(np.float32)
    left, right = get_relative_pose(a[:, :7]).numpy(), get_relative_pose(a[:, 8:15]).numpy()
    a = np.concatenate([left, a[:, 7:8], right, a[:, 15:16]], axis=1)
    channels = np.array(CONFIG.inverse_used_action_channel_ids)
    # no action precedes the first latent frame; unused channels read the appended zero column
    a = np.pad(a, ((STRIDE, 0), (0, 1)))[:STRIDE * frames][:, channels]
    low, high = (np.array(CONFIG.norm_stat[k], dtype=float) for k in ("q01", "q99"))
    a = np.clip((a - low) / (high - low + 1e-6) * 2.0 - 1.0, -1.5, 1.5)
    a = a * (channels < len(CONFIG.used_action_channel_ids))
    a = a.reshape(frames, STRIDE, -1).transpose(2, 0, 1)[..., None]
    return torch.from_numpy(np.ascontiguousarray(a, np.float32))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="root of the RoboTwin clean-50 LeRobot data")
    parser.add_argument("--checkpoint", required=True, help="post-trained LingBot-VA checkpoint")
    parser.add_argument("--out", default="outputs/lingbot_va/discovery")
    args = parser.parse_args()
    out = Path(args.out) / "inputs"
    out.mkdir(parents=True, exist_ok=True)
    encoder = Encoder(args.checkpoint, "cuda")
    for episode in load_episodes(args.out):
        inputs = {"latents": encoder.video(args.data, episode).cpu().contiguous(),
                  "text": encoder.text(episode["instruction"]).cpu(), "actions": actions(args.data, episode)}
        save_file(inputs, out / f"{episode['index']}.safetensors")
        print(f"encoded {episode['index']} {episode['task']}", flush=True)


if __name__ == "__main__":
    main()
