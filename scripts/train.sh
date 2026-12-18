#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
case "${1:-}" in
  stage1) init=checkpoints/wedetect_tiny.pth ;;
  stage2) init=checkpoints/epoch_25.pth ;;
  convvpe) init=checkpoints/epoch_15.pth ;;
  *) echo "Usage: bash scripts/train.sh stage1|stage2|convvpe [initial_checkpoint]" >&2; exit 2 ;;
esac
init=${2:-$init}
[[ -f "$init" ]] || { echo "Missing initialization: $init" >&2; exit 2; }
python -m torch.distributed.run --standalone --nproc_per_node=8 train.py "configs/$1.py" \
  --launcher pytorch --work-dir "work_dirs/$1/$(date +%Y%m%d_%H%M%S)_$$" --cfg-options "load_from=$init"
