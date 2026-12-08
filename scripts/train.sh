#!/usr/bin/env bash
# Training.
set -euo pipefail
: "${CONFIG:?set CONFIG=scripts/configs/<benchmark>.env}"
: "${SEED:?set SEED=<int>}"

cd "$(dirname "$0")/.."    # repository root
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export WANDB_MODE=disabled
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

set -a                     # export every variable the config sets
source "$CONFIG"
set +a
export RUN_GROUP="${RUN_GROUP:-$(basename "$CONFIG" .env)}"

case "$PIPELINE" in
  logistics_style) exec bash scripts/_train_logistics_style.sh ;;
  hsr_style)       exec bash scripts/_train_hsr_style.sh ;;
  *) echo "unknown PIPELINE=$PIPELINE in $CONFIG"; exit 2 ;;
esac
