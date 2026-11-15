#!/usr/bin/env bash
# After the dataset download finishes, fetch the organisers' reference VLM into the HF cache.
cd "$(dirname "$0")/.."
while pgrep -f "src/download_data.py" >/dev/null; do sleep 30; done
.venv/bin/python -I -c "
from huggingface_hub import snapshot_download
p = snapshot_download('Qwen/Qwen2.5-VL-3B-Instruct', max_workers=2)
print('qwen ready', p)
"
