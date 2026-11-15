"""Team Carla, ISU-Challenge Track B: per-feature classification instead of free-text VQA.

A DINOv2 ViT-S/14 backbone (Apache-2.0, timm) with a per-feature linear read-out over a token grid of
two views (full frame + high-res crop of the rear seats and driver head), fine-tuned on the ISU
synthetic renders and the 30 public real photos with sim-to-real augmentation. One forward pass
answers all scored features; answers are restricted to the options in the evaluation prompt.
Training code: src/train.py in the team repository.

Optional second component (carla_config.json "frozen"): a frozen DINOv2 ViT-L/14 backbone with trained
read-outs of the same form; its logits are averaged with the ViT-S ensemble's using the configured weight.

Robustness of the run itself: an exception in predict() would count as an empty answer, so a failed
GPU forward pass is retried on the CPU, and as a last resort the system answers each feature with
its most frequent training value (carla_config.json).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from evaluator_cli import ISUSystem

from carla_isu.augment import warp_grid
from carla_isu.frozen import FrozenReadout, load_backbone, pooled_features
from carla_isu.model import ISUNet, normalize, pil_to_views

HERE = Path(__file__).resolve().parent
PROMPT_MARKER = "Questions and answer_options: "


def _weights_dir() -> Path:
    for path in (HERE / "weights", Path("/opt/carla/weights")):
        if sorted(path.glob("*.pt")):
            return path
    raise FileNotFoundError(f"no weights in {HERE / 'weights'} or /opt/carla/weights")


class CarlaISUSystem(ISUSystem):
    def __init__(self, device: str = "cuda", weights: list[Path] | None = None, config: dict | None = None):
        if device.startswith("cuda") and not torch.cuda.is_available():
            device = "cpu"
        self.device = torch.device(device)
        # fp16 autocast on the GPU (LayerNorm and softmax stay in fp32); plain fp32 elsewhere
        self.amp = self.device.type == "cuda"
        torch.backends.cudnn.benchmark = True
        if config is None:
            path = HERE / "carla_config.json"
            config = json.loads(path.read_text()) if path.is_file() else {}
        # test-time augmentation: list of (zoom, tx, ty) warps averaged per model; identity by default
        self.tta = [tuple(t) for t in config.get("tta", [[1.0, 0.0, 0.0]])]
        self.fallback = config.get("fallback", {})
        paths = sorted(_weights_dir().glob("*.pt")) if weights is None else list(weights)
        self.states = []
        for path in paths:
            ckpt = torch.load(path, map_location="cpu", weights_only=True)
            self._check_features(ckpt, path)
            self.states.append(ckpt)
        frozen = config.get("frozen")
        self.frozen_weight = float(frozen.get("weight", 0.5)) if frozen else 0.0
        self.frozen_states, self.backbone_state = [], None
        if frozen:
            for head in frozen["heads"]:
                ckpt = torch.load(self._resolve(head), map_location="cpu", weights_only=True)
                self._check_features(ckpt, head)
                self.frozen_states.append(ckpt)
            if frozen.get("backbone"):
                self.backbone_state = torch.load(self._resolve(frozen["backbone"]), map_location="cpu", weights_only=True)
        if not self.states and not self.frozen_states:
            raise ValueError("no models configured")
        self.bundle = self._bundle(self.device)
        self.cpu_bundle = None  # built only if a GPU forward pass ever fails
        self.allowed: dict[str, set[str]] = {}
        self.prompt: str | None = None
        warm = Image.new("RGB", (960, 540), (90, 90, 90))
        for _ in range(3):
            self._probabilities(warm, self.bundle, self.device, self.amp)

    @property
    def models(self) -> list:
        return self.bundle["models"]

    def _check_features(self, ckpt: dict, path) -> None:
        if hasattr(self, "features") and (ckpt["features"], ckpt["classes"]) != (self.features, self.classes):
            raise ValueError(f"{path}: feature set differs from the other checkpoints")
        self.features, self.classes = ckpt["features"], ckpt["classes"]

    @staticmethod
    def _resolve(path: str) -> Path:
        path = Path(path)
        if path.is_absolute():
            return path
        for root in (HERE, Path("/opt/carla")):
            if (root / path).is_file():
                return root / path
        raise FileNotFoundError(path)

    def _bundle(self, device: torch.device) -> dict:
        bundle = {"models": [self._build(ckpt).to(device) for ckpt in self.states], "backbone": None, "heads": []}
        if self.frozen_states:
            bundle["backbone"] = load_backbone(device, self.backbone_state)
            for ckpt in self.frozen_states:
                head = FrozenReadout(len(ckpt["features"]))
                head.load_state_dict({k: v.float() for k, v in ckpt["state_dict"].items()})
                bundle["heads"].append(head.to(device).eval())
        return bundle

    @staticmethod
    def _build(ckpt: dict) -> ISUNet:
        model = ISUNet(ckpt["backbone"], len(ckpt["features"]), pretrained=False, head=ckpt.get("head", "grid"),
                       crop_view="w_crop" in ckpt["state_dict"])
        model.load_state_dict({k: v.float() for k, v in ckpt["state_dict"].items()})
        return model.eval()

    def set_prompt(self, prompt: str) -> None:
        """Keep the answer options of the evaluation prompt; answers are restricted to them."""
        self.prompt = prompt
        try:
            options = json.loads(prompt.rsplit(PROMPT_MARKER, 1)[1])
            self.allowed = {k: {str(v).strip().upper() for v in vals} for k, vals in options.items()}
        except (IndexError, ValueError, AttributeError):
            self.allowed = {}

    def name(self) -> str:
        return "carla-dinov2s-featureheads"

    @torch.inference_mode()
    def _probabilities(self, image: Image.Image, bundle: dict, device, amp: bool) -> list[float]:
        full, crop = pil_to_views(image, device)
        n = len(self.tta)
        zoom, tx, ty = (torch.tensor([t[i] for t in self.tta], dtype=torch.float32, device=device) for i in range(3))
        grid = warp_grid(n, device, zoom=zoom, k=0.0, tx=tx, ty=ty)
        sample = torch.nn.functional.grid_sample
        x = sample(full.unsqueeze(0).float().expand(n, -1, -1, -1) / 255, grid, mode="bilinear",
                   padding_mode="zeros", align_corners=False)
        c = sample(crop.unsqueeze(0).float().expand(n, -1, -1, -1) / 255, grid, mode="bilinear",
                   padding_mode="zeros", align_corners=False)
        x, c = normalize(x * 255), normalize(c * 255)
        parts = []
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            if bundle["models"]:
                parts.append((1.0, torch.stack([m(x, c).float().mean(0) for m in bundle["models"]]).mean(0)))
            if bundle["heads"]:
                feats = pooled_features(bundle["backbone"], x, c).float()
                frozen = torch.stack([h(feats).mean(0) for h in bundle["heads"]]).mean(0)
                parts.append((self.frozen_weight if bundle["models"] else 1.0, frozen))
        if len(parts) == 2:
            logits = (1 - parts[1][0]) * parts[0][1] + parts[1][0] * parts[1][1]
        else:
            logits = parts[0][1]
        return torch.sigmoid(logits).tolist()

    def probabilities(self, image: Image.Image) -> list[float]:
        try:
            return self._probabilities(image, self.bundle, self.device, self.amp)
        except Exception as error:  # noqa: BLE001 - an exception would cost every answer for this image
            print(f"carla: {self.device} forward failed ({type(error).__name__}); retrying on CPU", file=sys.stderr)
            if self.cpu_bundle is None:
                self.cpu_bundle = self._bundle(torch.device("cpu"))
            return self._probabilities(image, self.cpu_bundle, torch.device("cpu"), False)

    def predict(self, image: Image.Image) -> dict[str, Any]:
        try:
            probs = self.probabilities(image)
        except Exception as error:  # noqa: BLE001
            print(f"carla: CPU forward failed too ({type(error).__name__}); using fallback answers", file=sys.stderr)
            return {f: v for f, v in self.fallback.items() if not self.allowed or f in self.allowed}
        answers = {}
        for feature, p in zip(self.features, probs):
            negative, positive = self.classes[feature]
            ranked = [positive, negative] if p >= 0.5 else [negative, positive]
            allowed = self.allowed.get(feature)
            if allowed:
                ranked = [v for v in ranked if v in allowed] or ranked
            answers[feature] = ranked[0]
        return answers


def create_system(device: str) -> CarlaISUSystem:
    return CarlaISUSystem(device)
