#!/usr/bin/env bash
# Download the clean-50 episodes of the 43 seen tasks and encode them into training latents.
#   scripts/lingbot_va/prepare_data.sh [--gpus "0 1 ..."]
set -euo pipefail
GPUS=0
DATA=data/robotwin_clean50
LATENTS=data/robotwin_clean50_latents
MODEL=checkpoints/lingbot_va/lingbot-va-base

[ "${1:-}" = --gpus ] && GPUS=$2
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh" lingbot_va
GPUS=($GPUS)

"$MODEL_PYTHON" -m headlight.lingbot_va.data download --out "$DATA"
for i in "${!GPUS[@]}"; do
  CUDA_VISIBLE_DEVICES=${GPUS[$i]} "$MODEL_PYTHON" -m headlight.lingbot_va.data encode \
    --data "$DATA/lerobot_robotwin_eef_clean_50" --model "$MODEL" --out "$LATENTS" --shard "$i/${#GPUS[@]}" &
done
wait
