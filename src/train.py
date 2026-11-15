"""Train ISUNet on synthetic + real scenes.

  --fold 0..4    real-photo CV fold: that fold's photos and their Blender twins are held out
  --fold simonly no real photos in training; all 60 photos (and their twins) held out
  --fold all     everything (the submitted model)
The 250 sim_val renders are held out unless --fold all.

Outputs runs/<name>/: model.pt (fp16 weights + config), preds_<split>.json (probabilities),
log.jsonl. Run under `nice -n 10 caffeinate -dims`.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from carla_isu.augment import geometric, photometric  # noqa: E402
from carla_isu.data import CLASSES, DATA, FEATURES, ROOT, encode, load_scenes, make_splits  # noqa: E402
from carla_isu.model import BASE_SIZE, CROP_SIZE, ISUNet, normalize  # noqa: E402

CACHE = DATA / "cache"


class CachedScenes(Dataset):
    def __init__(self, positions, targets, jpeg_p=0.0, is_real=None):
        index = json.loads((CACHE / "index.json").read_text())
        (h, w), (ch, cw) = BASE_SIZE, CROP_SIZE
        self.files = [(CACHE / f"images_{w}x{h}.u8", tuple(index["shape"])),
                      (CACHE / f"crops_{cw}x{ch}.u8", tuple(index["crop_shape"]))]
        self.positions, self.targets, self.jpeg_p = positions, targets, jpeg_p
        self.is_real = is_real if is_real is not None else [False] * len(positions)
        self.maps = None

    def __len__(self):
        return len(self.positions)

    def __getitem__(self, i):
        if self.maps is None:  # open lazily in each worker
            self.maps = [np.memmap(path, np.uint8, "r", shape=shape) for path, shape in self.files]
        views = []
        quality = int(np.random.randint(25, 95)) if self.jpeg_p and np.random.rand() < self.jpeg_p else 0
        for m in self.maps:
            array = np.array(m[self.positions[i]])
            if quality:
                from PIL import Image
                buffer = io.BytesIO()
                Image.fromarray(array).save(buffer, "JPEG", quality=quality)
                array = np.array(Image.open(buffer).convert("RGB"))
            views.append(torch.from_numpy(array).permute(2, 0, 1))
        return views[0], views[1], torch.tensor(self.targets[i]), torch.tensor(float(self.is_real[i]))


def param_groups(model, lr, head_lr, layer_decay, weight_decay):
    blocks = len(model.backbone.blocks)
    groups = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("backbone."):
            sub = name[len("backbone."):]
            if sub.startswith("blocks."):
                layer = int(sub.split(".")[1]) + 1
            elif sub.startswith(("cls_token", "reg_token", "pos_embed", "patch_embed", "mask_token")):
                layer = 0
            else:
                layer = blocks + 1
            scale, group_lr = layer_decay ** (blocks + 1 - layer), lr
        else:
            layer, scale, group_lr = "head", 1.0, head_lr
        decay = 0.0 if p.ndim == 1 or name.endswith(("pos_embed", "cls_token", "reg_token", "queries")) else weight_decay
        key = (layer, decay)
        if key not in groups:
            groups[key] = {"params": [], "lr": group_lr * scale, "base_lr": group_lr * scale, "weight_decay": decay}
        groups[key]["params"].append(p)
    return list(groups.values())


@torch.no_grad()
def predict(model, loader, device, amp_dtype):
    model.eval()
    probs = []
    for images, crops, _, _ in loader:
        x = normalize(geometric(images.to(device), strength=0) * 255)
        c = normalize(geometric(crops.to(device), strength=0) * 255)
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            probs.append(torch.sigmoid(model(x, c).float()).cpu())
    return torch.cat(probs).numpy()


def quick_metrics(probs, targets):
    t = np.asarray(targets)
    mask = t >= 0
    correct = ((probs >= 0.5) == (t == 1)) & mask
    per_scene = [(c[m].all() if m.any() else True) for c, m in zip(correct, mask)]
    return {"acc": float(correct.sum() / mask.sum()), "exact": float(np.mean(per_scene))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--backbone", default="vit_small_patch14_reg4_dinov2.lvd142m")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=4e-5)
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--layer-decay", type=float, default=0.8)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--real-frac", type=float, default=0.15, help="share of draws that are real photos")
    ap.add_argument("--aug", type=float, default=1.0, help="augmentation strength (0 = none)")
    ap.add_argument("--jpeg-p", type=float, default=0.5)
    ap.add_argument("--smooth", type=float, default=0.05)
    ap.add_argument("--ema", type=float, default=0.998)
    ap.add_argument("--head", default="grid", choices=("grid", "attn"))
    ap.add_argument("--crop-view", type=int, default=1, help="0 = full frame only (design-step ablation)")
    ap.add_argument("--photo-feature-weight", type=float, default=1.0,
                    help="loss weight on real-photo targets of --photo-weight-features (v4 push)")
    ap.add_argument("--photo-weight-features", default="driver_emotion,driver_phone,driver_safety_belt")
    ap.add_argument("--ema-warmup", type=int, default=1, help="0 = constant EMA decay from step 0 (ablation)")
    ap.add_argument("--max-sim", type=int, default=0, help="cap on sim training scenes (0 = all)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=0, help="smoke test: stop after N steps")
    ap.add_argument("--real-mask-constant", type=int, default=1,
                    help="drop real-photo targets of features that are constant across the training photos")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if device.type in ("mps", "cuda") else None

    scenes = load_scenes()
    index = json.loads((CACHE / "index.json").read_text())
    pos = {k: i for i, k in enumerate(index["keys"])}
    scenes = [s for s in scenes if s.key in pos]
    splits = make_splits([s for s in load_scenes()])
    sim_val = set(splits["sim_val"])
    real_all = {k for f in splits["real_folds"] for k in f}
    if args.fold == "all":
        held_real, sim_val = set(), set()
    elif args.fold == "simonly":
        held_real = real_all
    else:
        held_real = set(splits["real_folds"][int(args.fold)])
    held_twins = {f"main/{k.split('/')[1]}" for k in held_real}

    train, tests = [], {"sim_val": [], "real": []}
    for s in scenes:
        if s.key in sim_val:
            tests["sim_val"].append(s)
        elif s.key in held_real:
            tests["real"].append(s)
        elif s.twin in held_twins and s.domain == "sim":
            continue  # Blender twin of a held-out photo
        elif s.domain == "real" and args.fold == "simonly":
            continue
        else:
            train.append(s)
    if args.max_sim:
        rng = np.random.RandomState(args.seed)
        sims = [s for s in train if s.domain == "sim"]
        keep = {s.key for s in rng.permutation(np.array(sims, dtype=object))[: args.max_sim]}
        train = [s for s in train if s.domain == "real" or s.key in keep]
    n_real = sum(s.domain == "real" for s in train)
    n_sim = len(train) - n_real
    print(f"train: {n_sim} sim + {n_real} real; test: {len(tests['sim_val'])} sim_val, {len(tests['real'])} real", flush=True)

    out = ROOT / "runs" / args.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=2))

    targets = [encode(s.label) for s in train]
    if args.real_mask_constant and n_real:
        real_t = np.array([t for t, s in zip(targets, train) if s.domain == "real"])
        constant = [j for j in range(len(FEATURES))
                    if len({v for v in real_t[:, j] if v >= 0}) <= 1]
        print("masked on real photos:", [FEATURES[j] for j in constant], flush=True)
        for t, s in zip(targets, train):
            if s.domain == "real":
                for j in constant:
                    t[j] = -1.0
    ds = CachedScenes([pos[s.key] for s in train], targets, jpeg_p=args.jpeg_p if args.aug > 0 else 0.0,
                      is_real=[s.domain == "real" for s in train])
    weighted = torch.tensor([f in args.photo_weight_features.split(",") for f in FEATURES], device=device)
    if n_real and args.real_frac > 0:
        w_real = args.real_frac / n_real
        w_sim = (1 - args.real_frac) / n_sim
        weights = [w_real if s.domain == "real" else w_sim for s in train]
    else:
        weights = [1.0 if s.domain == "sim" else 0.0 for s in train]
    steps_per_epoch = n_sim // args.batch
    sampler = WeightedRandomSampler(weights, num_samples=steps_per_epoch * args.batch, replacement=True)
    loader = DataLoader(ds, batch_size=args.batch, sampler=sampler, num_workers=args.workers,
                        drop_last=True, persistent_workers=args.workers > 0)
    test_loaders = {
        k: DataLoader(CachedScenes([pos[s.key] for s in v], [encode(s.label) for s in v]), batch_size=64,
                      num_workers=0)
        for k, v in tests.items() if v
    }

    model = ISUNet(args.backbone, len(FEATURES), head=args.head, crop_view=bool(args.crop_view)).to(device)
    print(f"params: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M", flush=True)
    ema = None
    if args.ema:
        import copy
        ema = copy.deepcopy(model).eval()
        for p in ema.parameters():
            p.requires_grad_(False)
    opt = torch.optim.AdamW(param_groups(model, args.lr, args.head_lr, args.layer_decay, args.weight_decay),
                            betas=(0.9, 0.999))
    total = steps_per_epoch * args.epochs
    warmup = min(300, total // 10)

    log = open(out / "log.jsonl", "a")
    step, t0 = 0, time.time()
    for epoch in range(args.epochs):
        model.train()
        running = []
        for images, crops, y, real in loader:
            lr_scale = step / max(1, warmup) if step < warmup else 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))
            for g in opt.param_groups:
                g["lr"] = g["base_lr"] * lr_scale
            images, crops, y = images.to(device), crops.to(device), y.to(device)
            with torch.no_grad():
                x = normalize(photometric(geometric(images, args.aug), args.aug) * 255)
                c = normalize(photometric(geometric(crops, args.aug), args.aug) * 255)
            with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                logits = model(x, c)
            mask = (y >= 0).float()
            target = y.clamp(min=0) * (1 - args.smooth) + 0.5 * args.smooth
            weight = 1 + (args.photo_feature_weight - 1) * real.to(device)[:, None] * weighted[None, :].float()
            loss = (F.binary_cross_entropy_with_logits(logits.float(), target, reduction="none") * mask * weight).sum() / mask.sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if ema is not None:  # EMA with warm-up: decay grows from 0.5 towards args.ema
                decay = min(args.ema, (1 + step) / (10 + step)) if args.ema_warmup else args.ema
                with torch.no_grad():
                    ema_p, live_p = list(ema.parameters()), list(model.parameters())
                    torch._foreach_lerp_(ema_p, live_p, 1 - decay)
            running.append(loss.item())
            step += 1
            if step % 50 == 0:
                print(f"ep {epoch} step {step}/{total} loss {np.mean(running[-50:]):.4f} "
                      f"{(time.time() - t0) / step:.2f}s/step", flush=True)
            if args.max_steps and step >= args.max_steps:
                break
        eval_model = ema if ema is not None else model
        record = {"epoch": epoch, "step": step, "loss": float(np.mean(running)), "elapsed_s": round(time.time() - t0)}
        for k, ld in test_loaders.items():
            probs = predict(eval_model, ld, device, amp_dtype)
            record[k] = quick_metrics(probs, ld.dataset.targets)
        print(json.dumps(record), flush=True)
        log.write(json.dumps(record) + "\n")
        log.flush()
        if args.max_steps and step >= args.max_steps:
            break

    eval_model = ema if ema is not None else model
    state = {k: v.half() if v.is_floating_point() else v for k, v in eval_model.state_dict().items()}
    torch.save({"state_dict": state, "backbone": args.backbone, "head": args.head, "features": list(FEATURES),
                "classes": {f: list(CLASSES[f]) for f in FEATURES}, "args": vars(args)}, out / "model.pt")
    for k, ld in test_loaders.items():
        probs = predict(eval_model, ld, device, amp_dtype)
        keys = [s.key for s in tests[k]]
        (out / f"preds_{k}.json").write_text(json.dumps({key: p.tolist() for key, p in zip(keys, probs)}))
    print(f"saved {out}", flush=True)


if __name__ == "__main__":
    main()
