"""Cache both network views of every scene image as uint8 memmaps.

Usage: python -I src/build_cache.py  -> data/cache/{images_640x360,crops_576x320}.u8 + data/cache/index.json
Rerun after more images download; existing entries are reused.
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from carla_isu.data import DATA, load_scenes  # noqa: E402
from carla_isu.model import BASE_SIZE, CROP_SIZE, pil_to_views  # noqa: E402

CACHE = DATA / "cache"


def main():
    torch.set_num_threads(1)
    CACHE.mkdir(parents=True, exist_ok=True)
    scenes = load_scenes()
    keys = [s.key for s in scenes]
    index_path = CACHE / "index.json"
    old = json.loads(index_path.read_text()) if index_path.exists() else {"keys": []}
    old_pos = {k: i for i, k in enumerate(old["keys"])}
    stores = []
    for name, (h, w) in (("images", BASE_SIZE), ("crops", CROP_SIZE)):
        path = CACHE / f"{name}_{w}x{h}.u8"
        reuse = path.exists() and old["keys"] and name in old.get("stores", ["images"])
        old_map = np.memmap(path, np.uint8, "r", shape=(len(old["keys"]), h, w, 3)) if reuse else None
        tmp = CACHE / f"{name}_{w}x{h}.u8.tmp"
        stores.append((path, tmp, old_map, np.memmap(tmp, np.uint8, "w+", shape=(len(keys), h, w, 3))))

    def work(i):
        scene = scenes[i]
        if scene.key in old_pos and all(old_map is not None for _, _, old_map, _ in stores):
            for _, _, old_map, out in stores:
                out[i] = old_map[old_pos[scene.key]]
            return 0
        with Image.open(scene.image) as image:
            views = pil_to_views(image)
        for view, (_, _, _, out) in zip(views, stores):
            out[i] = view.permute(1, 2, 0).numpy()
        return 1

    with ThreadPoolExecutor(4) as pool:
        fresh = sum(pool.map(work, range(len(keys))))
    for path, tmp, old_map, out in stores:
        out.flush()
        del out, old_map
        tmp.replace(path)
    index_path.write_text(json.dumps({"keys": keys, "stores": ["images", "crops"],
                                      "shape": [len(keys), *BASE_SIZE, 3], "crop_shape": [len(keys), *CROP_SIZE, 3]}))
    print(f"cache: {len(keys)} scenes ({fresh} decoded)")


if __name__ == "__main__":
    main()
