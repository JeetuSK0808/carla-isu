"""Build colab/carla_colab_bundle.zip for the free-GPU test (colab/ISU_Carla_GPU_test.ipynb).

Contents: the packaged submission/carla folder, colab/run_gpu_eval.py, colab/fetch_data.py,
colab/scenes.json (public scenes at a pinned dataset revision) and colab/reference_cpu.json (the answers
of the same packaged system on the same files, computed here on CPU in .venv-parity = the Docker
base's versions). Run with the main venv: python -I src/make_colab_bundle.py
"""
import json
import shutil
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REVISION = "e9a8eb3ca9"  # dataset main after the 27 Oct update; re-resolved to the full sha below
COLAB = ROOT / "colab"


def main():
    from huggingface_hub import HfApi
    revision = HfApi().dataset_info("ISU-Test/isu-challenge-dataset", revision="main").sha
    assert revision.startswith(REVISION), f"dataset main moved to {revision}; re-check the files first"
    splits = json.loads((ROOT / "data" / "splits.json").read_text())
    renders = [k.split("/")[1] for k in splits["sim_val"] if int(k.split("_")[1]) < 1030][:30]
    stems = [f"sample_{i:05d}" for i in range(30)]
    files = [f"labels/{s}.json" for s in stems + renders] + [f"real/{s}_real.jpg" for s in stems] + \
            [f"images/{s}_sim.png" for s in stems + renders]
    (COLAB / "scenes.json").write_text(json.dumps({"revision": revision, "files": files}, indent=1))
    # local copy of exactly these files in the official layout
    view = ROOT / "data" / "views" / "colab"
    shutil.rmtree(view, ignore_errors=True)
    for f in files:
        src = ROOT / "data" / "hf-main" / f
        dst = view / f
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.symlink_to(src)
    # CPU reference answers of the packaged system (Docker-base versions)
    out = ROOT / "reports" / "colab_reference_cpu.json"
    subprocess.run([str(ROOT / ".venv-parity" / "bin" / "python"), "-I", str(ROOT / "src" / "parity_check.py"),
                    "colab", "cpu", str(out)], check=True)
    report = json.loads(out.read_text())
    (COLAB / "reference_cpu.json").write_text(json.dumps({r["image"]: r["prediction"] for r in report["predictions"]}))
    bundle = COLAB / "carla_colab_bundle.zip"
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted((ROOT / "submission" / "carla").rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts and p.name != ".DS_Store":
                z.write(p, Path("submission") / p.relative_to(ROOT / "submission" / "carla"))
        for name in ("run_gpu_eval.py", "fetch_data.py", "scenes.json", "reference_cpu.json"):
            z.write(COLAB / name, Path("colab") / name)
    print(f"{bundle} ({bundle.stat().st_size / 1e6:.1f} MB): {len(files)} data files listed, "
          f"{report['metrics']['scenes']} scenes in the CPU reference")


if __name__ == "__main__":
    main()
