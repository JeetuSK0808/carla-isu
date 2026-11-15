#!/usr/bin/env bash
# After the v3 queue (one MPS job at a time): TTA check on the fold models, then package the submission
# (final_v3 + the five v3 fold models, logits averaged; TTA set chosen by src/eval_tta.py's fixed rule),
# parity check in the Docker-version env, and the Colab GPU-test bundle.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
until grep -qE ":[0-9]{2} queue v3 finished$" logs/queue.log; do sleep 60; done
[ -f reports/tta_v3.json ] || { src/gpu_gate.sh; nice -n 10 caffeinate -dims $PY -I src/eval_tta.py v3 >> logs/after_v3.log 2>&1; }
TTA=$($PY -I -c "import json; d=json.load(open('reports/tta_v3.json')); print(';'.join(','.join(str(v) for v in d['warps'][w]) for w in d['sets'][d['chosen']]))")
echo "TTA warps: $TTA" >> logs/after_v3.log
$PY -I src/package_submission.py --tta "$TTA" runs/final_v3/model.pt runs/fold{0,1,2,3,4}_v3/model.pt >> logs/after_v3.log 2>&1
nice -n 10 .venv-parity/bin/python -I src/parity_check.py heldout cpu reports/parity_final_v3_heldout_cpu.json >> logs/after_v3.log 2>&1
nice -n 10 $PY -I src/make_colab_bundle.py >> logs/after_v3.log 2>&1
echo "$(date '+%F %T') after-v3 finished" >> logs/queue.log
