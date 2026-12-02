# Environment of the scripts: source scripts/env.sh zero_wam|lingbot_va
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export MODEL_PYTHON=${MODEL_PYTHON:-python}   # interpreter of the model environment
export SIM_PYTHON=${SIM_PYTHON:-python}       # interpreter of the RoboTwin environment
export ROBOTWIN_ROOT=$ROOT/third_party/RoboTwin
case $1 in
  zero_wam) UPSTREAM=$ROOT/third_party/Zero-WAM ;;
  lingbot_va) UPSTREAM=$ROOT/third_party/lingbot-va ;;
esac
export HUMANGEN_ROOT=${HUMANGEN_ROOT:-$ROOT/data/HumanGen}
export PYTHONPATH=$ROOT:$UPSTREAM${PYTHONPATH:+:$PYTHONPATH}
cd "$ROOT"
