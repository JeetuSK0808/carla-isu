#!/usr/bin/env bash
# Runs after the v2 queue (inputs for the paper): parity check of the packaged final_v2 (if not done yet),
# robustness probes on the five v2 fold models, then the three design-step pilots under the data rule.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
until grep -qE ":[0-9]{2} queue v2 finished$" logs/queue.log; do sleep 60; done
if [ ! -f reports/parity_final_v2_heldout_cpu.json ]; then
  $PY -I src/package_submission.py runs/final_v2/model.pt >> logs/after_v2.log 2>&1
  nice -n 10 .venv-parity/bin/python -I src/parity_check.py heldout cpu reports/parity_final_v2_heldout_cpu.json >> logs/after_v2.log 2>&1
fi
for k in 0 1 2 3 4; do
  [ -f "reports/robustness_fold${k}_v2.json" ] || \
    nice -n 10 caffeinate -dims $PY -I src/robustness.py "runs/fold${k}_v2/model.pt" "$k" >> logs/after_v2.log 2>&1
done
pilot() {
  local name=$1; shift
  [ -f "runs/$name/model.pt" ] || nice -n 10 caffeinate -dims $PY -I src/train.py --fold 0 --name "$name" \
    --epochs 6 --max-sim 2548 --real-frac 0.1 "$@" > "logs/$name.log" 2>&1
}
pilot pilot1_attn_v2 --head attn --crop-view 0 --ema-warmup 0
pilot pilot2_grid_v2 --head grid --crop-view 0 --ema-warmup 1
pilot pilot3_crop_v2 --head grid --crop-view 1 --ema-warmup 1
echo "$(date '+%F %T') after-v2 finished" >> logs/queue.log
