#!/usr/bin/env bash
# Functional roles of the identified heads: Full FT evaluated with the video heads of each head set removed.
#   scripts/zero_wam/ablate.sh MODEL_PATH TRANSFORMER_DIR OUT_DIR [options of scripts/zero_wam/eval.sh]
#   (MODEL_PATH: post-trained Zero-WAM checkpoint; TRANSFORMER_DIR: the Full FT transformer)
set -euo pipefail
HEAD_SETS="random24 next_interaction random48 motion"

MODEL=$(realpath "$1")
TRANSFORMER=$(realpath "$2")
OUT=$(realpath -m "$3")
shift 3
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh" zero_wam

ARGS=(--transformer "$TRANSFORMER" "$@")
STATUS=0
RUNS=("$OUT/none")
bash scripts/zero_wam/eval.sh "$MODEL" "$OUT/none" "${ARGS[@]}" || STATUS=1
for heads in $HEAD_SETS; do
  bash scripts/zero_wam/eval.sh "$MODEL" "$OUT/$heads" --ablate "configs/zero_wam/heads/$heads.json" "${ARGS[@]}" \
    || STATUS=1
  RUNS+=("$OUT/$heads")
done
"$MODEL_PYTHON" evaluation/summarize.py "${RUNS[@]}" | tee "$OUT/summary.md"
exit $STATUS
