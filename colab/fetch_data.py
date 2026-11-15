"""Download the public scenes listed in scenes.json from the ISU dataset at a pinned revision (no login)."""
import json
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download

scenes = json.loads(Path(sys.argv[1]).read_text())
target = Path(sys.argv[2])
for path in scenes["files"]:
    hf_hub_download("ISU-Test/isu-challenge-dataset", path, repo_type="dataset", revision=scenes["revision"],
                    local_dir=target)
print(f"downloaded {len(scenes['files'])} files at revision {scenes['revision'][:10]} to {target}")
