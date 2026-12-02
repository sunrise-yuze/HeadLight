<div align="center">

<img src="https://headlight-wam.github.io/static/images/logo/headlight-mark.webp" alt="HeadLight" width="200">

# HeadLight: Targeted Adaptation of World-Action Models via Interaction and Motion Heads

[Yuze Zhu](https://zhuyuze-ai.github.io/) ·
[Jacky Li](https://www.jakkii.ca/) ·
[Yusen Luo](https://andreasl9z.github.io/yusenluo.github.io/) ·
[Ken Jiankun Zheng](https://scholar.google.com/citations?user=BllX0_sAAAAJ&hl=en) ·
[Chancharik Mitra](https://chancharikmitra.github.io/) ·
[Trevor Darrell](https://people.eecs.berkeley.edu/~trevor/) ·
[Roei Herzig](https://roeiherz.github.io/)

[\[📄 Paper\]](https://arxiv.org/abs/2611.33963) &nbsp; [\[🏠 Project Page\]](https://headlight-wam.github.io/) &nbsp;
[\[🤗 HuggingFace\]](https://huggingface.co/zhuyuze/HeadLight) &nbsp;
[\[🪄 ModelScope\]](https://modelscope.cn/models/susetiankong/HeadLight)

</div>

Pretrained World-Action Models (WAMs) already contain a few attention heads that track *where to interact next*
and others that track *how the robot and objects move*. HeadLight finds these heads and fine-tunes only them. It
outperforms full fine-tuning and LoRA on unseen manipulation tasks while updating 1.1% of the parameters.

<div align="center">
<img src="https://headlight-wam.github.io/static/images/figures/teaser.png" alt="HeadLight teaser" width="95%">
</div>

## 🔥 News

* **`2026.12`** 🌟 Code and checkpoints released: head discovery, HeadLight / LoRA / Full FT training, and RoboTwin
  2.0 evaluation on **Zero-WAM** and **LingBot-VA**. Checkpoints are on
  [HuggingFace](https://huggingface.co/zhuyuze/HeadLight) and [ModelScope](https://modelscope.cn/models/susetiankong/HeadLight).
* **`2026.11`** 🌟 The HeadLight paper is on [arXiv](https://arxiv.org/abs/2611.33963).

## 👀 Contents

- [Overview](#-overview)
- [Repository Layout](#-repository-layout)
- [Installation](#-installation)
- [Download](#-download)
- [Head Discovery](#-head-discovery)
- [Training](#-training)
- [Evaluation](#-evaluation)
- [Experimental Results](#-experimental-results)
- [Acknowledgement](#-acknowledgement)
- [Citation](#-citation)

## 📋 Overview

<div align="center">
<img src="https://headlight-wam.github.io/static/images/figures/overview.png" alt="HeadLight overview" width="95%">
</div>

HeadLight adapts a pretrained World-Action Model by finding and fine-tuning two small sets of attention heads:

1. **Discover** Next-Interaction Heads (where to interact) and Motion Heads (how things move) with a single
   forward pass on a few demonstrations—no backpropagation.
2. **Verify** that zeroing these heads hurts success far more than zeroing equally many random heads.
3. **Fine-tune** only the selected heads (and, for Zero-WAM, their paired action heads), updating **1.1%** of
   parameters while outperforming Full FT and LoRA on unseen tasks.

This repo covers head discovery, HeadLight / LoRA / Full FT training, and RoboTwin 2.0 evaluation on
[Zero-WAM](https://github.com/robbyant-research/Zero-WAM) and [LingBot-VA](https://github.com/Robbyant/lingbot-va).
Method details are in the [paper](https://arxiv.org/abs/2611.33963).

## 🗂 Repository Layout

```text
headlight/                  # python package
├── zero_wam/               #   head updates, LoRA, training, inference server
│   └── discovery/          #   interaction targets, optical flow, attention capture, scores S_N / S_M
└── lingbot_va/             #   the same modules for LingBot-VA
configs/
├── zero_wam/               #   training recipes, discovery episodes, head sets (heads/*.json: [layer, head])
├── lingbot_va/
└── robotwin.json           #   camera and contact offsets that locate the interaction targets
scripts/
├── setup.sh                #   upstream code -> third_party/
├── zero_wam/               #   discover, train, eval, ablate
└── lingbot_va/             #   prepare_data, discover, train, eval
evaluation/                 # RoboTwin client, scene seeds, per-task settings, summary
tests/
```

The head sets used in the paper are in `configs/zero_wam/heads/` and `configs/lingbot_va/heads/`
(`next_interaction.json`, `motion.json`, and for the Zero-WAM ablation `random24.json`, `random48.json`).

## 🔧 Installation

HeadLight uses two Python environments, as in the upstream projects: a **model environment** (Python 3.10,
PyTorch 2.9.0, CUDA 12.6) and a **RoboTwin simulator environment**. The policy server and the simulator client
run on the same machine. All commands run from the repository root.

```bash
git clone https://github.com/sunrise-yuze/HeadLight.git && cd HeadLight
bash scripts/setup.sh             # third_party/: upstream code and RoboTwin evaluation files

# model environment
pip install torch==2.9.0 torchvision==0.24.0 torchaudio==2.9.0 --index-url https://download.pytorch.org/whl/cu126
pip install -r third_party/Zero-WAM/requirements.txt --no-build-isolation
pip install -r requirements.txt

# RoboTwin environment, installed in third_party/RoboTwin:
# https://robotwin-platform.github.io/doc/usage/robotwin-install.html
pip install -r evaluation/requirements.txt

export MODEL_PYTHON=/path/to/model-env/bin/python SIM_PYTHON=/path/to/robotwin-env/bin/python
```

`scripts/setup.sh` fetches the upstream code at pinned commits:
[Zero-WAM](https://github.com/robbyant-research/Zero-WAM) `08e2c4ae4`,
[LingBot-VA](https://github.com/Robbyant/lingbot-va) `7c6ffa9`,
[RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin) `2eeec322`.
The scripts use `git`, `curl` and the `hf` command-line tool.

Unit tests: `$MODEL_PYTHON -m pytest tests/zero_wam` and `$MODEL_PYTHON -m pytest tests/lingbot_va`.

## 📦 Download

### Checkpoints

The checkpoint repository holds every model the training and evaluation scripts load. Download it into
`checkpoints/` from [🤗 HuggingFace](https://huggingface.co/zhuyuze/HeadLight) or
[🪄 ModelScope](https://modelscope.cn/models/susetiankong/HeadLight):

```bash
hf download zhuyuze/HeadLight --local-dir checkpoints
# or
modelscope download susetiankong/HeadLight --local-dir checkpoints
```

Add `--include "zero_wam/*"` (60 GB) or `--include "lingbot_va/*"` (35 GB) to download one backbone only.

| Path | Contents | Size |
| --- | --- | ---: |
| `checkpoints/zero_wam/headlight/` | HeadLight updates for Zero-WAM | 0.45 GB |
| `checkpoints/zero_wam/full_ft/transformer/` | Zero-WAM after Full FT | 22.9 GB |
| `checkpoints/zero_wam/human_demos/` | Human demonstrations of the six test tasks, copy from HumanGen | 0.03 GB |
| `checkpoints/zero_wam/zero-wam-posttrain-robotwin/` | Zero-WAM base model, copy of the upstream release | 37.1 GB |
| `checkpoints/lingbot_va/headlight/` | HeadLight updates for LingBot-VA | 0.45 GB |
| `checkpoints/lingbot_va/base_43tasks/transformer/` | LingBot-VA adapted to the 43 seen tasks | 10.2 GB |
| `checkpoints/lingbot_va/lingbot-va-base/` | LingBot-VA base model, copy of the upstream release | 24.4 GB |

A `headlight/` directory holds `headlight.safetensors` and `config.json`.

### Upstream checkpoints

The two base models are unmodified copies of the upstream releases at the revisions used in the paper. They can
also be downloaded from upstream:

```bash
hf download robbyant-research/zero-wam-posttrain-robotwin --revision 07ee865f175d9474a5653e9147698390e47b6143 \
  --local-dir checkpoints/zero_wam/zero-wam-posttrain-robotwin
hf download robbyant/lingbot-va-base --revision 68b7bc1b35da6ddc67ea94c4ceb58d768fbb3f9c \
  --local-dir checkpoints/lingbot_va/lingbot-va-base
```

Head discovery on LingBot-VA uses the upstream RoboTwin checkpoint:

```bash
hf download robbyant/lingbot-va-posttrain-robotwin --revision 8c9dea8abbc5c91cc9e18bc3264b8915083bbe70 \
  --local-dir checkpoints/lingbot_va/lingbot-va-posttrain-robotwin
```

### Data

**Zero-WAM.** The RoboTwin ICL pairs of the HumanGen dataset (training, discovery, and the human demonstrations
used at test time):

```bash
hf download Robbyant-Research/HumanGen --repo-type dataset --local-dir data/HumanGen \
  --revision 971d12e942bf101c0d47716f928b1c044d02ac71 \
  --include "icl_configs/*" --include "robotwin_data/**" --include "human_latents/robotwin/**"
```

Evaluation alone needs only the six human demonstrations of the test tasks, which are also in the checkpoint
repository: `export HUMANGEN_ROOT=checkpoints/zero_wam/human_demos`.

**LingBot-VA.** The clean RoboTwin episodes of the LingBot-VA release, encoded into training latents:

```bash
bash scripts/lingbot_va/prepare_data.sh --gpus "0 1 2 3 4 5 6 7"
```

## 🔍 Head Discovery

Discovery runs on the frozen post-trained model, needs no backpropagation, and takes one GPU. The head sets it
selects are reused for all downstream tasks.

**Zero-WAM** (writes `heads/next_interaction.json`, `heads/motion.json`, the per-head scores, and three
visualizations of the selection criteria):

```bash
BASE=checkpoints/zero_wam/zero-wam-posttrain-robotwin
bash scripts/zero_wam/discover.sh $BASE outputs/zero_wam/discovery
```

**LingBot-VA** (writes `heads/next_interaction.json` and `heads/motion.json`):

```bash
bash scripts/lingbot_va/discover.sh checkpoints/lingbot_va/lingbot-va-posttrain-robotwin \
  outputs/lingbot_va/discovery
```

## 🚀 Training

All methods are trained on clean demonstrations of the 43 seen RoboTwin tasks. The paper's runs use 8 NVIDIA
A100 or H100 GPUs.

### Zero-WAM

Every method starts from the released RoboTwin post-trained checkpoint and trains for 2,000 steps with an
effective batch size of 8 (`--gpus` x `--accum`). Outputs are in `OUT_DIR/checkpoints/step_<N>`.

```bash
BASE=checkpoints/zero_wam/zero-wam-posttrain-robotwin
bash scripts/zero_wam/train.sh headlight $BASE outputs/zero_wam/headlight --gpus 8 --accum 1
bash scripts/zero_wam/train.sh lora      $BASE outputs/zero_wam/lora      --gpus 8 --accum 1
bash scripts/zero_wam/train.sh full      $BASE outputs/zero_wam/full_ft   --gpus 8 --accum 1
```

### LingBot-VA

The pretrained `lingbot-va-base` is first adapted to the 43 seen tasks, which gives the starting model
`checkpoints/lingbot_va/base_43tasks`. Full FT, LoRA and HeadLight then train from it for 10,000 steps. Outputs
are in `OUT_DIR/step_<N>`.

```bash
bash scripts/lingbot_va/train.sh full      outputs/lingbot_va/full_ft   --gpus 8
bash scripts/lingbot_va/train.sh lora      outputs/lingbot_va/lora      --gpus 8
bash scripts/lingbot_va/train.sh headlight outputs/lingbot_va/headlight --gpus 8
```

To train the 43-task starting model yourself instead of downloading it:

```bash
bash scripts/lingbot_va/train.sh base outputs/lingbot_va/base_43tasks --gpus 8
mkdir -p checkpoints/lingbot_va/base_43tasks
cp -r outputs/lingbot_va/base_43tasks/step_10000/transformer checkpoints/lingbot_va/base_43tasks/
```

The recipes (learning rate, schedule, batch size, steps, LoRA rank) are in `configs/zero_wam/*.json` and
`configs/lingbot_va/*.json`.

## 📊 Evaluation

We follow the cross-task protocol of Zero-WAM on RoboTwin 2.0: six unseen tasks, 3 seeds x 100 scenes each, clean
scenes, and all methods run on identical scenes (`evaluation/seeds.json`: the first 100 scenes of each seed that
RoboTwin's scripted expert solves). *Open Microwave*, the seventh unseen task of Zero-WAM, is excluded because of
a simulator artifact (see the paper's supplementary material). One policy server and one simulator client run per
GPU; an interrupted run resumes when the command is repeated.

### Zero-WAM

```bash
GPUS="0 1 2 3 4 5 6 7"
BASE=checkpoints/zero_wam/zero-wam-posttrain-robotwin
CKPT=checkpoints/zero_wam
bash scripts/zero_wam/eval.sh $BASE outputs/zero_wam/eval/zero_wam  --gpus "$GPUS"
bash scripts/zero_wam/eval.sh $BASE outputs/zero_wam/eval/full_ft   --gpus "$GPUS" \
  --transformer $CKPT/full_ft/transformer
bash scripts/zero_wam/eval.sh $BASE outputs/zero_wam/eval/lora      --gpus "$GPUS" \
  --lora outputs/zero_wam/lora/checkpoints/step_2000
bash scripts/zero_wam/eval.sh $BASE outputs/zero_wam/eval/headlight --gpus "$GPUS" --headlight $CKPT/headlight
$MODEL_PYTHON evaluation/summarize.py outputs/zero_wam/eval/*
```

Subsets: `--tasks "place_empty_cup stamp_seal" --seeds "0" --episodes 10`; rollout videos: `--save-video`.

### LingBot-VA

```bash
GPUS="0 1 2 3 4 5 6 7"
CKPT=checkpoints/lingbot_va
bash scripts/lingbot_va/eval.sh outputs/lingbot_va/full_ft/step_10000 outputs/lingbot_va/eval/full_ft --gpus "$GPUS"
bash scripts/lingbot_va/eval.sh $CKPT/base_43tasks outputs/lingbot_va/eval/lora      --gpus "$GPUS" \
  --lora outputs/lingbot_va/lora/step_10000
bash scripts/lingbot_va/eval.sh $CKPT/base_43tasks outputs/lingbot_va/eval/headlight --gpus "$GPUS" \
  --headlight $CKPT/headlight
$MODEL_PYTHON evaluation/summarize.py outputs/lingbot_va/eval/*
```

### Head ablation (Zero-WAM)

The Full FT model is evaluated with no heads removed, 24 random heads, the Next-Interaction Heads, 48 random
heads, and the Motion Heads removed. The outputs of the removed video heads are zeroed on the robot's own video
tokens; the human demonstration and the action stream are left intact.

```bash
bash scripts/zero_wam/ablate.sh $BASE $CKPT/full_ft/transformer outputs/zero_wam/ablation --gpus "$GPUS"
```

## 📈 Experimental Results

### Generalization to unseen RoboTwin tasks

Success rate (%) on the six unseen RoboTwin tasks after adapting on the 43 seen tasks, mean over three seeds with
100 scenes each (`evaluation/summarize.py` also prints the standard deviation). The unadapted backbone results
are from [Zero-WAM](https://github.com/robbyant-research/Zero-WAM). Best per backbone in bold.

| Method | Scale | Seal | Stapler | Bread | Cup | Stack | Average |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LingBot-VA | 6.17 | 3.67 | 23.33 | 17.33 | 42.33 | 0.00 | 15.47 |
| + Full FT | 22.33 | 21.67 | 61.00 | 34.67 | 56.00 | 0.00 | 32.61 |
| + LoRA | 20.67 | 21.33 | 64.00 | 37.33 | 61.33 | 0.00 | 34.11 |
| + HeadLight | **23.00** | **25.67** | **65.67** | **49.33** | **65.33** | 0.00 | **38.17** |
| Zero-WAM | 24.67 | 47.00 | 69.14 | 35.00 | 84.87 | 9.00 | 44.95 |
| + Full FT | 43.33 | **73.33** | 85.33 | 42.67 | 91.33 | **11.33** | 57.89 |
| + LoRA | 47.33 | 70.33 | 83.00 | 48.33 | 96.00 | 7.00 | 58.66 |
| + HeadLight | **54.00** | **73.33** | **89.00** | **52.67** | **97.00** | 7.67 | **62.28** |

Scale: place object on scale; Seal: stamp seal; Stapler: move stapler to pad; Bread: place bread in basket;
Cup: place empty cup; Stack: stack blocks three.

### Removing heads at inference

Average success rate (%, mean ± std over three seeds) of Zero-WAM after Full FT on the six unseen tasks:

| Removed heads | #Heads | Average |
| --- | ---: | ---: |
| None | 0 | 57.89 ± 0.77 |
| Random heads | 24 | 53.89 ± 1.65 |
| Next-Interaction Heads | 24 | 40.61 ± 0.28 |
| Random heads | 48 | 47.39 ± 1.29 |
| Motion Heads | 48 | 0.94 ± 0.21 |

Real-robot results, the comparison of the two adaptation pathways, and more visualizations of the two head
families are on the [project page](https://headlight-wam.github.io/) and in the paper.

## 🙏 Acknowledgement

This code builds on [Zero-WAM](https://github.com/robbyant-research/Zero-WAM),
[LingBot-VA](https://github.com/Robbyant/lingbot-va) and
[RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin). We thank their authors for releasing code, models
and data.

## 📝 Citation

If you find this work useful, please cite:

```bibtex
@article{zhu2026headlight,
  title   = {Targeted Adaptation of World-Action Models via Interaction and Motion Heads},
  author  = {Zhu, Yuze and Li, Jacky and Luo, Yusen and Zheng, Ken Jiankun and
             Mitra, Chancharik and Darrell, Trevor and Herzig, Roei},
  journal = {arXiv preprint arXiv:2611.33963},
  year    = {2026}
}
```

## License

This project is released under the [Apache License 2.0](LICENSE).
