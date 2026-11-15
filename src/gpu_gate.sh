#!/usr/bin/env bash
# Shared Mac: wait until no other session's GPU training runs (SemEval's train_reg.py) and at least 15% of
# memory is free, so only one MPS job runs at a time and nothing swaps.
free_pct() { memory_pressure 2>/dev/null | awk -F': ' '/free percentage/ {gsub("%", "", $2); print int($2)}'; }
while pgrep -f "train_reg.py" >/dev/null || [ "$(free_pct)" -lt 15 ]; do sleep 120; done
