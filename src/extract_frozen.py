"""Cache frozen DINOv2 ViT-L/14 features of augmented copies of every allowed scene (v5 candidate C1/C2).

For each scene: variant 0 is the clean view (identity warp, as at inference); variants 1.. are augmented with the
v3 training augmentation (camera warp, photometric, JPEG). Renders get 1 + 3 variants, the 30 public photos
1 + 23. For each variant and view (full frame, crop), we store the CLS token and the patch tokens average-pooled
to the 5x9 grid. That is exactly what the v3 read-out consumes (`carla_isu.frozen.pooled_features`).

  python -I src/extract_frozen.py  -> data/frozenL/{feats.npy, index.json}   (~4.7 GB, float16)
"""
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from carla_isu.augment import geometric, photometric  # noqa: E402
from carla_isu.data import DATA, load_scenes  # noqa: E402
from carla_isu.frozen import BACKBONE, DIM, N_CELLS, load_backbone, pooled_features  # noqa: E402
from carla_isu.model import BASE_SIZE, CROP_SIZE, normalize  # noqa: E402

OUT = DATA / "frozenL"
VARIANTS = {"sim": 4, "real": 24}


class Variants(Dataset):
    def __init__(self, pairs):
        index = json.loads((DATA / "cache" / "index.json").read_text())
        (h, w), (ch, cw) = BASE_SIZE, CROP_SIZE
        self.files = [(DATA / "cache" / f"images_{w}x{h}.u8", tuple(index["shape"])),
                      (DATA / "cache" / f"crops_{cw}x{ch}.u8", tuple(index["crop_shape"]))]
        self.pairs, self.maps = pairs, None

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        if self.maps is None:
            self.maps = [np.memmap(p, np.uint8, "r", shape=s) for p, s in self.files]
        pos, variant = self.pairs[i]
        rng = np.random.default_rng(1000003 * pos + variant)
        quality = int(rng.integers(25, 95)) if variant > 0 and rng.random() < 0.5 else 0
        views = []
        for m in self.maps:
            array = np.array(m[pos])
            if quality:
                buffer = io.BytesIO()
                Image.fromarray(array).save(buffer, "JPEG", quality=quality)
                array = np.array(Image.open(buffer).convert("RGB"))
            views.append(torch.from_numpy(array).permute(2, 0, 1))
        return views[0], views[1], torch.tensor(variant)


def main():
    torch.manual_seed(0)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    index = json.loads((DATA / "cache" / "index.json").read_text())
    pos = {k: i for i, k in enumerate(index["keys"])}
    scenes = [s for s in load_scenes() if s.key in pos]
    pairs, keys = [], []
    for variant in range(max(VARIANTS.values())):          # clean variants first, then augmented
        for s in scenes:
            if variant < VARIANTS[s.domain]:
                pairs.append((pos[s.key], variant))
                keys.append([s.key, variant])
    OUT.mkdir(parents=True, exist_ok=True)
    feats = np.lib.format.open_memmap(OUT / "feats.npy", mode="w+", dtype=np.float16, shape=(len(pairs), 2, N_CELLS + 1, DIM))
    backbone = load_backbone(device)
    loader = DataLoader(Variants(pairs), batch_size=32, num_workers=2, shuffle=False)
    done, t0 = 0, time.time()
    with torch.inference_mode():
        for full, crop, variant in loader:
            full, crop = full.to(device), crop.to(device)
            m = (variant > 0).to(device)[:, None, None, None]   # clean (variant 0) or augmented, per sample
            x = normalize(torch.where(m, photometric(geometric(full, 1.0), 1.0), geometric(full, 0)) * 255)
            c = normalize(torch.where(m, photometric(geometric(crop, 1.0), 1.0), geometric(crop, 0)) * 255)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "mps"):
                out = pooled_features(backbone, x, c)        # [B, 2, 46, D]
            feats[done:done + len(full)] = out.float().cpu().numpy().astype(np.float16)
            done += len(full)
            if done % 3200 < 32:
                print(f"{done}/{len(pairs)} {(time.time() - t0) / 60:.1f} min", flush=True)
    feats.flush()
    (OUT / "index.json").write_text(json.dumps({"backbone": BACKBONE, "pairs": keys, "variants": VARIANTS}))
    print(f"saved {len(pairs)} variants to {OUT}", flush=True)


if __name__ == "__main__":
    main()
