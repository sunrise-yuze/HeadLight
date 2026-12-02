#!/usr/bin/env bash
# Head discovery on a frozen LingBot-VA: episodes, interaction targets, flow, capture, scores, head sets.
#   scripts/lingbot_va/discover.sh CHECKPOINT [OUT_DIR]      (one GPU; heads go to OUT_DIR/heads/*.json)
set -euo pipefail
DATA_ROOT=data/robotwin_clean50
DATA=$DATA_ROOT/lerobot_robotwin_eef_clean_50
WORKERS=16

CHECKPOINT=$(realpath "$1")
OUT=$(realpath -m "${2:-outputs/lingbot_va/discovery}")
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh" lingbot_va

run() { "$MODEL_PYTHON" -m "headlight.lingbot_va.discovery.$1" --out "$OUT" "${@:2}"; }

run episodes --download "$DATA_ROOT" --data "$DATA" --workers "$WORKERS"
run labels --data "$DATA"
run flow --data "$DATA" --workers "$WORKERS"
run encode --data "$DATA" --checkpoint "$CHECKPOINT"
run capture --checkpoint "$CHECKPOINT"
run score
