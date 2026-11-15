#!/usr/bin/env bash
# v5 CV (see reports/v5_preregistration.md): per fold, train the frozen-L read-out, then score
#   C1 frozenL   = the fold read-out alone
#   C2 v3frozenL = average of the v3 fold model and the fold read-out (weight 0.5)
# with the official evaluator on the fold view, identity view (no TTA) like the v3 CV numbers.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
until [ -f data/frozenL/index.json ]; do sleep 60; done
mkdir -p runs/v5_configs
for k in 0 1 2 3 4; do
  head="$PWD/runs/frozenL_fold$k/readout.pt"
  if [ ! -f "$head" ]; then
    src/gpu_gate.sh
    nice -n 10 caffeinate -dims $PY -I src/train_readout.py --fold "$k" --name "frozenL_fold$k" >> logs/v5_cv.log 2>&1 \
      || { echo "$(date '+%F %T') FAILED frozenL_fold$k" >> logs/queue.log; exit 1; }
  fi
  printf '{"tta": [[1.0, 0.0, 0.0]], "frozen": {"heads": ["%s"], "weight": 1.0}}' "$head" > runs/v5_configs/c1_fold$k.json
  printf '{"tta": [[1.0, 0.0, 0.0]], "frozen": {"heads": ["%s"], "weight": 0.5}}' "$head" > runs/v5_configs/c2_fold$k.json
  [ -f "reports/fold${k}_frozenL.summary.json" ] || nice -n 10 caffeinate -dims $PY -I src/evaluate_official.py \
    --view "fold$k" --weights --config "runs/v5_configs/c1_fold$k.json" --out "reports/fold${k}_frozenL.json" --quiet >> logs/v5_cv.log 2>&1
  [ -f "reports/fold${k}_v3frozenL.summary.json" ] || nice -n 10 caffeinate -dims $PY -I src/evaluate_official.py \
    --view "fold$k" --weights "runs/fold${k}_v3/model.pt" --config "runs/v5_configs/c2_fold$k.json" \
    --out "reports/fold${k}_v3frozenL.json" --quiet >> logs/v5_cv.log 2>&1
  echo "$(date '+%F %T') v5 fold $k scored" >> logs/queue.log
done
$PY -I src/compare_cv.py v3 frozenL >> logs/v5_cv.log 2>&1
$PY -I src/compare_cv.py v3 v3frozenL >> logs/v5_cv.log 2>&1
echo "$(date '+%F %T') v5 cv finished" >> logs/queue.log
