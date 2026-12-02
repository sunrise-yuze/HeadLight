#!/usr/bin/env bash
# Evaluation of Zero-WAM on the unseen RoboTwin tasks.
#   scripts/zero_wam/eval.sh MODEL_PATH OUT_DIR [--transformer DIR] [--headlight DIR | --lora DIR]
#       [--ablate JSON] [--gpus "0 1 ..."] [--port BASE] [--tasks "TASK ..."] [--seeds "0 1 2"] [--episodes N]
#       [--save-video]
set -euo pipefail
GPUS=0
PORT=29556
SERVER_ARGS=()
CLIENT_ARGS=()

MODEL=$(realpath "$1")
OUT=$(realpath -m "$2")
shift 2
while [ $# -gt 0 ]; do
  case $1 in
    --transformer | --headlight | --lora | --ablate) SERVER_ARGS+=("$1" "$(realpath "$2")"); shift 2 ;;
    --gpus) GPUS=$2; shift 2 ;;
    --port) PORT=$2; shift 2 ;;
    --tasks | --seeds) CLIENT_ARGS+=("$1" $2); shift 2 ;;
    --episodes) CLIENT_ARGS+=("$1" "$2"); shift 2 ;;
    --save-video) CLIENT_ARGS+=("$1"); shift ;;
    *) echo "unknown option $1" >&2; exit 1 ;;
  esac
done

source "$(dirname "${BASH_SOURCE[0]}")/../env.sh" zero_wam
SERVER=("$MODEL_PYTHON" -m headlight.zero_wam.server --model-path "$MODEL" "${SERVER_ARGS[@]}")
CLIENT=("$SIM_PYTHON" evaluation/client.py --demos "$HUMANGEN_ROOT" "${CLIENT_ARGS[@]}")
source scripts/evaluate.sh
