#!/usr/bin/env bash
# Head discovery on the frozen post-trained Zero-WAM: flow, capture, scores, head sets, figures.
#   scripts/zero_wam/discover.sh MODEL_PATH [OUT_DIR]      (one GPU; heads go to OUT_DIR/heads/*.json)
set -euo pipefail

MODEL=$(realpath "$1")
OUT=$(realpath -m "${2:-outputs/zero_wam/discovery}")
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh" zero_wam
DATA=(--data-root "$HUMANGEN_ROOT")

run() { "$MODEL_PYTHON" -m "headlight.zero_wam.discovery.$1" --out "$OUT" "${@:2}"; }

run flow "${DATA[@]}"
run capture "${DATA[@]}" --checkpoint "$MODEL"
run score

run visualize margins --head 10 23 --reference 10 20
run visualize attention "${DATA[@]}" --head 10 23 --reference 10 12 --episode 1018 --frame 1
run visualize motion "${DATA[@]}" --head 7 0 --reference 7 20 --episode 1117 --frame 10
