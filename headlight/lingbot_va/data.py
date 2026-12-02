"""RoboTwin clean-50 episodes of the 43 seen tasks: download, encoding into training latents, dataset."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

HF_REPO = "robbyant/robotwin-clean-and-aug-lerobot"
HF_DIR = "lerobot_robotwin_eef_clean_50"
UNSEEN_TASKS = ("move_stapler_pad", "open_microwave", "place_bread_basket", "place_empty_cup",
                  "place_object_scale", "stack_blocks_three", "stamp_seal")
NUM_SEEN_TASKS, EPISODES_PER_TASK = 43, 50
CAMERAS = {"cam_high": (256, 320), "cam_left_wrist": (128, 160), "cam_right_wrist": (128, 160)}
TEXT_LENGTH = 512


def download(out, skip_unseen=True):
    from huggingface_hub import snapshot_download
    files = ("meta/*", "data/chunk-000/*.parquet", "videos/chunk-000/*/*.mp4")
    snapshot_download(HF_REPO, repo_type="dataset", local_dir=out,
                      allow_patterns=[f"{HF_DIR}/*/{f}" for f in files],
                      ignore_patterns=[f"{HF_DIR}/{task}-*" for task in UNSEEN_TASKS] if skip_unseen else [])


def episodes(data_dir):
    """The episodes of the seen tasks, longest first."""
    out = []
    for task_dir in sorted(Path(data_dir).iterdir()):
        task = task_dir.name.split("-")[0]
        if task in UNSEEN_TASKS or not (task_dir / "meta/episodes.jsonl").exists():
            continue
        for line in (task_dir / "meta/episodes.jsonl").read_text().splitlines():
            meta = json.loads(line)
            segment = meta["action_config"][0]
            index, length = meta["episode_index"], segment["end_frame"]
            out.append({"task": task, "index": index, "length": length, "instruction": segment["action_text"],
                        "frames": ((length - 1) // 4) // 4 + 1,
                        "parquet": task_dir / f"data/chunk-000/episode_{index:06d}.parquet",
                        "videos": {c: task_dir / "videos/chunk-000" / f"observation.images.{c}"
                                   / f"episode_{index:06d}.mp4" for c in CAMERAS}})
    assert len({e["task"] for e in out}) == NUM_SEEN_TASKS and len(out) == NUM_SEEN_TASKS * EPISODES_PER_TASK
    return sorted(out, key=lambda e: (-e["frames"], e["task"], e["index"]))


def decode_frames(path, keep):
    """Frames `keep` of a video; a frame that cannot be decoded is replaced by the previous decoded one."""
    import av
    frames = {}
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_count = 1
        for packet in container.demux(stream):
            try:
                for frame in packet.decode():
                    i = round(float(frame.pts * stream.time_base * stream.average_rate))
                    if i <= keep[-1]:
                        frames[i] = frame.to_ndarray(format="rgb24")
            except av.error.InvalidDataError:
                continue
    return np.stack([frames[max(i for i in frames if i <= k)] for k in keep])


class Encoder:
    """Encodes episodes the way the upstream inference server encodes observations and instructions."""

    def __init__(self, model_dir, device="cuda"):
        import wan_va.wan_va_server as upstream
        self.config = upstream.VA_CONFIGS["robotwin"]
        self.device, self.dtype = device, self.config.param_dtype
        model_dir = Path(model_dir)
        vaes = [upstream.load_vae(str(model_dir / "vae"), torch_dtype=self.dtype, torch_device=device)
                for _ in range(2)]
        self.vae_high, self.vae_wrist = (upstream.WanVAEStreamingWrapper(vae) for vae in vaes)
        self.tokenizer = upstream.load_tokenizer(str(model_dir / "tokenizer"))
        self.text_encoder = upstream.load_text_encoder(str(model_dir / "text_encoder"),
                                                       torch_dtype=self.dtype, torch_device=device)
        self.prompt_clean = upstream.prompt_clean
        self.mean = torch.tensor(vaes[0].config.latents_mean).view(1, -1, 1, 1, 1).to(device)
        self.inv_std = (1.0 / torch.tensor(vaes[0].config.latents_std)).view(1, -1, 1, 1, 1).to(device)

    @torch.no_grad()
    def text(self, prompt):
        """Embedding of the prompt without the zero padding: [tokens, 4096]."""
        tokens = self.tokenizer([self.prompt_clean(prompt)], padding="max_length", max_length=TEXT_LENGTH,
                                truncation=True, add_special_tokens=True, return_attention_mask=True,
                                return_tensors="pt")
        ids, mask = tokens.input_ids.to(self.device), tokens.attention_mask.to(self.device)
        emb = self.text_encoder(ids, mask).last_hidden_state.to(self.dtype)
        return emb[0, :int(mask.sum())].cpu().contiguous()

    @torch.no_grad()
    def _chunk(self, frames):
        videos = []
        for camera, size in CAMERAS.items():
            x = torch.from_numpy(frames[camera]).float().permute(3, 0, 1, 2)
            x = F.interpolate(x, size=size, mode="bilinear", align_corners=False).unsqueeze(0)
            videos.append((x / 255.0 * 2.0 - 1.0).to(self.device).to(self.dtype))
        high = self.vae_high.encode_chunk(videos[0])
        wrists = self.vae_wrist.encode_chunk(torch.cat(videos[1:], 0))
        enc = torch.cat([torch.cat(wrists.split(1, dim=0), dim=-1), high], dim=-2)
        mu = torch.chunk(enc, 2, dim=1)[0]
        return ((mu.float() - self.mean) * self.inv_std).to(mu)

    @torch.no_grad()
    def video(self, episode):
        """Latents [48, frames, 24, 20] of every fourth recorded frame, wrist views above cam_high."""
        keep = [4 * k for k in range(1 + 4 * (episode["frames"] - 1))]
        frames = {c: decode_frames(episode["videos"][c], keep) for c in CAMERAS}
        self.vae_high.clear_cache()
        self.vae_wrist.clear_cache()
        # streaming calls of a rollout: first frame, next latent frame, then two latent frames per chunk
        bounds = sorted({0, 1, min(5, len(keep)), *range(13, len(keep), 8), len(keep)})
        chunks = [self._chunk({c: frames[c][a:b] for c in CAMERAS}) for a, b in zip(bounds, bounds[1:])]
        return torch.cat(chunks, dim=2)[0].to(torch.bfloat16).cpu().contiguous()

    def actions(self, episode):
        """Normalised relative end-effector actions [30, frames, 16, 1] and their mask."""
        import pandas as pd
        from wan_va.dataset.lerobot_latent_dataset import get_relative_pose
        a = np.stack(pd.read_parquet(episode["parquet"])["action"].to_numpy()).astype(np.float32)
        a = a[:episode["length"]]
        left, right = get_relative_pose(a[:, :7]).numpy(), get_relative_pose(a[:, 8:15]).numpy()
        a = np.concatenate([left, a[:, 7:8], right, a[:, 15:16]], axis=1)
        frames = episode["frames"]
        a = np.pad(a, ((16, 0), (0, 0)))[:frames * 16]
        mask = np.pad(np.ones_like(a, dtype=bool), ((0, 0), (0, 1)))
        channels = self.config.inverse_used_action_channel_ids
        a, mask = np.pad(a, ((0, 0), (0, 1)))[:, channels], mask[:, channels]
        q01, q99 = (np.array(self.config.norm_stat[q], dtype="float")[None] for q in ("q01", "q99"))
        a = np.clip((a - q01) / (q99 - q01 + 1e-6) * 2.0 - 1.0, -1.5, 1.5)
        a = a.reshape(frames, 16, -1).transpose(2, 0, 1)[..., None]
        mask = np.ascontiguousarray(mask.reshape(frames, 16, -1).transpose(2, 0, 1)[..., None])
        return torch.from_numpy((a * mask).astype(np.float32)), torch.from_numpy(mask)


def encode(data_dir, model_dir, out, shard):
    k, n = (int(x) for x in shard.split("/"))
    out = Path(out)
    encoder = Encoder(model_dir)
    if not (out / "empty_emb.safetensors").exists():
        out.mkdir(parents=True, exist_ok=True)
        save_file({"text_emb": encoder.text("")}, str(out / "empty_emb.safetensors"))
    for episode in episodes(data_dir)[k::n]:
        path = out / episode["task"] / f"ep{episode['index']:03d}.safetensors"
        if path.exists():
            continue
        actions, mask = encoder.actions(episode)
        tensors = {"latents": encoder.video(episode), "text_emb": encoder.text(episode["instruction"]),
                   "actions": actions, "actions_mask": mask}
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        save_file(tensors, str(tmp))
        tmp.replace(path)
        print(f"{episode['task']} episode {episode['index']}: {episode['frames']} latent frames", flush=True)


def _pad_text(emb):
    out = emb.new_zeros(TEXT_LENGTH, emb.shape[1])
    out[:emb.shape[0]] = emb
    return out


class LatentDataset(torch.utils.data.Dataset):
    """Whole encoded episodes of the 43 seen tasks in the item format of the upstream trainer."""

    def __init__(self, root, text_dropout):
        root = Path(root)
        self.files = sorted(f for f in root.glob("*/ep*.safetensors") if f.parent.name not in UNSEEN_TASKS)
        assert len({f.parent.name for f in self.files}) == NUM_SEEN_TASKS
        assert len(self.files) == NUM_SEEN_TASKS * EPISODES_PER_TASK
        self.text_dropout = text_dropout
        self.empty_emb = _pad_text(load_file(str(root / "empty_emb.safetensors"))["text_emb"])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        item = load_file(str(self.files[i]))
        item["text_emb"] = _pad_text(item["text_emb"])
        if torch.rand(1).item() < self.text_dropout:
            item["text_emb"] = self.empty_emb
        return item


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("download")
    p.add_argument("--out", default="data/robotwin_clean50")
    p = commands.add_parser("encode")
    p.add_argument("--data", default=f"data/robotwin_clean50/{HF_DIR}")
    p.add_argument("--model", default="checkpoints/lingbot_va/lingbot-va-base",
                   help="directory with vae, tokenizer, text_encoder")
    p.add_argument("--out", default="data/robotwin_clean50_latents")
    p.add_argument("--shard", default="0/1", help="k/n: every n-th episode starting at k (one shard per GPU)")
    args = parser.parse_args()
    if args.command == "download":
        download(args.out)
    else:
        encode(args.data, args.model, args.out, args.shard)


if __name__ == "__main__":
    main()
