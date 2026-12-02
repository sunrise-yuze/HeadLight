#!/usr/bin/env bash
# Fine-tune Zero-WAM on the 43 seen RoboTwin tasks (effective batch GPUS x ACCUM = 8).
#   scripts/zero_wam/train.sh headlight|lora|full MODEL_PATH OUT_DIR [--gpus N] [--accum N]
set -euo pipefail
GPUS=8
ACCUM=1

METHOD=$1
MODEL=$(realpath "$2")
OUT=$(realpath -m "$3")
shift 3
while [ $# -gt 0 ]; do
  case $1 in
    --gpus) GPUS=$2; shift 2 ;;
    --accum) ACCUM=$2; shift 2 ;;
    *) echo "unknown option $1" >&2; exit 1 ;;
  esac
done
case $METHOD in
  headlight | lora) CONFIG=configs/zero_wam/$METHOD.json ;;
  full) CONFIG=configs/zero_wam/full_ft.json ;;
  *) echo "unknown method $METHOD" >&2; exit 1 ;;
esac

source "$(dirname "${BASH_SOURCE[0]}")/../env.sh" zero_wam
export TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
"$MODEL_PYTHON" -m torch.distributed.run --standalone --nproc_per_node "$GPUS" \
  -m headlight.zero_wam.train --method "$METHOD" --config "$CONFIG" --model-path "$MODEL" \
  --data-root "$HUMANGEN_ROOT" --out "$OUT" --accumulation "$ACCUM"
