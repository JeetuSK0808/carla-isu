#!/usr/bin/env bash
# Training queue: sim-only ablation, 5 real-photo CV folds, then the submitted all-data model.
# Each finished run (runs/<name>/model.pt) is skipped on rerun. Each run is scored with the official
# evaluator on its view right after training. Usage: src/run_queue.sh <tag> [extra train.py args]
set -uo pipefail
cd "$(dirname "$0")/.."
TAG="${1:?tag}"; shift
PY=.venv/bin/python
run() {
  local name=$1 fold=$2 view=$3; shift 3
  if [ ! -f "runs/$name/model.pt" ]; then
    src/gpu_gate.sh
    echo "$(date '+%F %T') train $name" >> logs/queue.log
    nice -n 10 caffeinate -dims $PY -I src/train.py --name "$name" --fold "$fold" "$@" > "logs/$name.log" 2>&1 \
      || { echo "$(date '+%F %T') FAILED $name" >> logs/queue.log; return 1; }
  fi
  if [ -n "$view" ] && [ ! -f "reports/$name.summary.json" ]; then
    nice -n 10 $PY -I src/evaluate_official.py --view "$view" --weights "runs/$name/model.pt" \
      --out "reports/$name.json" --quiet >> logs/queue.log 2>&1
  fi
  echo "$(date '+%F %T') done $name" >> logs/queue.log
}
run "final_$TAG" all "" "$@"
for k in 0 1 2 3 4; do run "fold${k}_$TAG" "$k" "fold$k" "$@"; done
[ -n "${SKIP_SIMONLY:-}" ] || run "simonly_$TAG" simonly heldout "$@"
echo "$(date '+%F %T') training queue $TAG finished" >> logs/queue.log
# Organisers' reference VLM (and the described-prompt variant) on the same held-out view.
[ -n "${SKIP_QWEN:-}" ] && { echo "$(date '+%F %T') queue $TAG finished" >> logs/queue.log; exit 0; }
until grep -q "qwen ready" logs/fetch_qwen.log 2>/dev/null; do sleep 60; done
for system in ${QWEN_SYSTEMS:-qwen qwen-described}; do
  if [ ! -f "reports/${system}_heldout_$TAG.summary.json" ]; then
    src/gpu_gate.sh
    echo "$(date '+%F %T') eval $system" >> logs/queue.log
    nice -n 10 caffeinate -dims $PY -I src/evaluate_official.py --view heldout --system "$system" --device mps \
      --out "reports/${system}_heldout_$TAG.json" --quiet >> logs/queue.log 2>&1
  fi
done
echo "$(date '+%F %T') queue $TAG finished" >> logs/queue.log
