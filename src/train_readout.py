"""Train the v5 read-out on cached frozen DINOv2-L features (data/frozenL, from src/extract_frozen.py).

Same split, label masking, 10% photo share and loss as src/train.py; only the read-out learns.
  python -I src/train_readout.py --fold 0..4 | all --name frozenL_fold0  -> runs/<name>/readout.pt
Settings fixed before any v5 result: 3,000 steps, batch 256, AdamW lr 1e-3, weight decay 0.05, cosine schedule.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from carla_isu.data import CLASSES, DATA, FEATURES, ROOT, encode, load_scenes, make_splits  # noqa: E402
from carla_isu.frozen import BACKBONE, FrozenReadout  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--real-frac", type=float, default=0.1)
    ap.add_argument("--smooth", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    index = json.loads((DATA / "frozenL" / "index.json").read_text())
    feats = np.load(DATA / "frozenL" / "feats.npy", mmap_mode="r")
    scenes = {s.key: s for s in load_scenes()}
    splits = make_splits(list(scenes.values()))
    sim_val = set(splits["sim_val"])
    if args.fold == "all":
        held_real, sim_val = set(), set()
    else:
        held_real = set(splits["real_folds"][int(args.fold)])
    held_twins = {f"main/{k.split('/')[1]}" for k in held_real}

    def train_scene(key):
        s = scenes[key]
        if key in sim_val or key in held_real:
            return False
        return not (s.domain == "sim" and s.twin in held_twins)

    rows = [i for i, (key, _) in enumerate(index["pairs"]) if key in scenes and train_scene(key)]
    keys = [index["pairs"][i][0] for i in rows]
    targets = np.array([encode(scenes[k].label) for k in keys], dtype=np.float32)
    is_real = np.array([scenes[k].domain == "real" for k in keys])
    real_t = targets[is_real]
    constant = [j for j in range(len(FEATURES)) if len({v for v in real_t[:, j] if v >= 0}) <= 1]
    targets[np.ix_(is_real, constant)] = -1.0          # same photo masking rule as v3
    n_real, n_sim = int(is_real.sum()), int((~is_real).sum())
    p = np.where(is_real, args.real_frac / max(n_real, 1), (1 - args.real_frac) / n_sim)
    p = p / p.sum()
    print(f"{args.name}: {n_sim} render variants + {n_real} photo variants; masked on photos: "
          f"{[FEATURES[j] for j in constant]}", flush=True)

    model = FrozenReadout(len(FEATURES)).to(device)
    decay = [q for n, q in model.named_parameters() if n.startswith("w_")]
    no_decay = [q for n, q in model.named_parameters() if not n.startswith("w_")]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}], lr=args.lr)
    rows = np.array(rows)
    for step in range(args.steps):
        lr = args.lr * (step + 1) / 100 if step < 100 else 0.5 * args.lr * (1 + math.cos(math.pi * (step - 100) / (args.steps - 100)))
        for g in opt.param_groups:
            g["lr"] = lr
        pick = np.sort(rng.choice(len(rows), size=args.batch, p=p))
        x = torch.from_numpy(np.asarray(feats[rows[pick]], dtype=np.float32)).to(device)
        y = torch.from_numpy(targets[pick]).to(device)
        logits = model(x)
        mask = (y >= 0).float()
        target = y.clamp(min=0) * (1 - args.smooth) + 0.5 * args.smooth
        loss = (F.binary_cross_entropy_with_logits(logits, target, reduction="none") * mask).sum() / mask.sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if (step + 1) % 500 == 0:
            print(f"  step {step + 1}/{args.steps} loss {loss.item():.4f}", flush=True)
    out = ROOT / "runs" / args.name
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": {k: v.half() for k, v in model.state_dict().items()}, "backbone": BACKBONE,
                "features": list(FEATURES), "classes": {f: list(CLASSES[f]) for f in FEATURES}, "args": vars(args)},
               out / "readout.pt")
    print(f"saved {out / 'readout.pt'}", flush=True)


if __name__ == "__main__":
    main()
