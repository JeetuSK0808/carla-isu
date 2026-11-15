"""Save a grid of augmented training inputs (first column: un-augmented) for a visual check."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from carla_isu.augment import geometric, photometric  # noqa: E402
from carla_isu.data import DATA  # noqa: E402

index = json.loads((DATA / "cache" / "index.json").read_text())
images = np.memmap(DATA / "cache" / "images_640x360.u8", np.uint8, "r", shape=tuple(index["shape"]))
keys = index["keys"]
pick = [keys.index("real/sample_00003"), keys.index("base/sample_00003"), keys.index("base/sample_00500")]
torch.manual_seed(int(sys.argv[2]) if len(sys.argv) > 2 else 0)
rows = []
for p in pick:
    base = torch.from_numpy(np.array(images[p])).permute(2, 0, 1).unsqueeze(0).repeat(4, 1, 1, 1)
    x = geometric(base, 1.0)
    x = photometric(x, 1.0)
    x[0] = geometric(base[:1], 0)[0]
    rows.append(torch.cat(list(x), dim=2))
grid = (torch.cat(rows, dim=1).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
Image.fromarray(grid).resize((grid.shape[1] // 2, grid.shape[0] // 2)).save(sys.argv[1], quality=80)
