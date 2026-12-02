#!/usr/bin/env bash
# Fetch the pinned upstream code into third_party/ and prepare RoboTwin for the evaluation protocol.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

fetch() {  # <url> <commit> <directory>
  [ -d "$3/.git" ] || git clone "$1" "$3"
  git -C "$3" checkout --force "$2"
}

mkdir -p third_party
fetch https://github.com/robbyant-research/Zero-WAM 08e2c4ae4 third_party/Zero-WAM
fetch https://github.com/Robbyant/lingbot-va 7c6ffa9 third_party/lingbot-va
fetch https://github.com/RoboTwin-Platform/RoboTwin 2eeec322 third_party/RoboTwin

# Align third_party/RoboTwin with the evaluation setup, following Zero-WAM.
cp third_party/Zero-WAM/evaluation/robotwin/envs/{move_stapler_pad,stamp_seal}.py third_party/RoboTwin/envs/
git -C third_party/RoboTwin apply "$PWD/evaluation/patches/robotwin_raster.patch"
