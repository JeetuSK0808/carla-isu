"""Fetch the four smoke-test scenes (2 real photos, 2 renders, their labels) from the public ISU dataset into tests/smoke_data/.

The repository does not ship dataset images. The dataset (ISU-Test/isu-challenge-dataset, MIT) is public and ungated; this
pins the revision used for every number in the paper. Real photos are stored as real/<stem>.jpg, the layout the smoke test
mounts as /data.
usage: python tests/fetch_smoke_data.py
"""
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO, REVISION = "ISU-Test/isu-challenge-dataset", "e9a8eb3ca955e5ef94631139a4044569a7b64163"
OUT = Path(__file__).resolve().parent / "smoke_data"
FILES = {
    "labels/sample_00000.json": "labels/sample_00000.json",
    "labels/sample_00001.json": "labels/sample_00001.json",
    "labels/sample_00061.json": "labels/sample_00061.json",
    "labels/sample_00074.json": "labels/sample_00074.json",
    "real/sample_00000_real.jpg": "real/sample_00000.jpg",
    "real/sample_00001_real.jpg": "real/sample_00001.jpg",
    "images/sample_00061_sim.png": "images/sample_00061_sim.png",
    "images/sample_00074_sim.png": "images/sample_00074_sim.png",
}


def main() -> None:
    for src, dst in FILES.items():
        path = hf_hub_download(REPO, src, repo_type="dataset", revision=REVISION)
        target = OUT / dst
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        print(f"{src} -> {target.relative_to(OUT.parent.parent)}")


if __name__ == "__main__":
    main()
