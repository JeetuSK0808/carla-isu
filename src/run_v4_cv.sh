#!/usr/bin/env bash
# v4 push (fixed in advance): photos 25% of draws, x3 loss on photo targets of driver emotion/phone/belt.
# CV folds only; final_v4 is trained only if src/compare_cv.py adopts v4 over v3.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
for k in 0 1 2 3 4; do
  name="fold${k}_v4"
  if [ ! -f "runs/$name/model.pt" ]; then
    src/gpu_gate.sh
    echo "$(date '+%F %T') train $name" >> logs/queue.log
    nice -n 10 caffeinate -dims $PY -I src/train.py --name "$name" --fold "$k" --epochs 7 --real-frac 0.25 \
      --photo-feature-weight 3 > "logs/$name.log" 2>&1 || { echo "$(date '+%F %T') FAILED $name" >> logs/queue.log; exit 1; }
  fi
  [ -f "reports/$name.summary.json" ] || nice -n 10 $PY -I src/evaluate_official.py --view "fold$k" \
    --weights "runs/$name/model.pt" --out "reports/$name.json" --quiet >> logs/queue.log 2>&1
  echo "$(date '+%F %T') done $name" >> logs/queue.log
done
echo "$(date '+%F %T') v4 cv finished" >> logs/queue.log
