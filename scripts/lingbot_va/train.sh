#!/usr/bin/env bash
# Fine-tune LingBot-VA on the 43 seen RoboTwin tasks.
#   scripts/lingbot_va/train.sh base|headlight|lora|full OUT_DIR [--gpus N] [--init DIR] [--latents DIR]
set -euo pipefail
GPUS=8

METHOD=$1
OUT=$(realpath -m "$2")
shift 2
ARGS=()
while [ $# -gt 0 ]; do
  case $1 in
    --gpus) GPUS=$2; shift 2 ;;
    --init | --latents) ARGS+=("$1" "$(realpath "$2")"); shift 2 ;;
    *) echo "unknown option $1" >&2; exit 1 ;;
  esac
done
case $METHOD in
  headlight | lora) CONFIG=configs/lingbot_va/$METHOD.json ;;
  full) CONFIG=configs/lingbot_va/full_ft.json ;;
  base) CONFIG=configs/lingbot_va/base_43tasks.json METHOD=full ;;
  *) echo "unknown method $METHOD" >&2; exit 1 ;;
esac

source "$(dirname "${BASH_SOURCE[0]}")/../env.sh" lingbot_va
export TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
"$MODEL_PYTHON" -m torch.distributed.run --standalone --nproc_per_node "$GPUS" \
  -m headlight.lingbot_va.train --method "$METHOD" --config "$CONFIG" --out "$OUT" "${ARGS[@]}"
