#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
case "${1:-}" in
  text) epoch=15 ;;
  visual) epoch=8 ;;
  *) echo "Usage: bash scripts/evaluate.sh text|visual [TrackA/DIOR]" >&2; exit 2 ;;
esac
task=${2:-TrackA/DIOR}
config="configs/$1/$task.py"
[[ -f "$config" ]] || { echo "Unknown task: $task" >&2; exit 2; }
out="work_dirs/$1/$task/$(date +%Y%m%d_%H%M%S)_$$"
mkdir -p "$out"
python test.py "$config" "checkpoints/epoch_$epoch.pth" --work-dir "$out" --out "$out/predictions.pkl"
