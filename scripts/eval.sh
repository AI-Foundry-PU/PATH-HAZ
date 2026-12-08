#!/usr/bin/env bash
# Metrics.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$HERE"
export PYTHONPATH="$HERE${PYTHONPATH:+:$PYTHONPATH}"
BENCH=${1:?benchmark: logistics | hsr | avl}; shift
[ $# -gt 0 ] || { echo "no checkpoints given"; exit 2; }
case "$BENCH" in
  logistics)
    [ $# -eq 1 ] || { echo "logistics: pass one checkpoint"; exit 2; }
    ${PYTHON:-python} -m pathhaz.model.eval_checkpoint_logistics --checkpoint "$1" --preprocessed_dir data/logistics --ece_bin_minutes 720 --output "$(dirname "$1")/eval.json" ;;
  hsr) ${PYTHON:-python} -m pathhaz.model.eval_checkpoint_hsr_style --checkpoints "$@" --ece_bin_minutes 30 --splits val test --out "$(dirname "$1")/eval.json" ;;
  avl) ${PYTHON:-python} -m pathhaz.model.eval_checkpoint_hsr_style --checkpoints "$@" --ece_bin_minutes 5  --splits val test --out "$(dirname "$1")/eval.json" ;;
  *) echo "unknown benchmark $BENCH"; exit 2 ;;
esac
