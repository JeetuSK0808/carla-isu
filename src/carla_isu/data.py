"""Scene index, label encoding and splits for ISU-Challenge Track B.

Scenes come from three sources:
  base   : data/hf-main      images/sample_XXXXX_sim.png  (1,060 Blender renders)
  real   : data/hf-main      real/sample_XXXXX_real.jpg   (60 photos; sim twins are sample_00000-00059)
  ext    : data/hf-extended  images/sample_XXXX_sim.png   (5,000 Blender renders)

Competition rule (site FAQ since 22 Oct 2026, commit da969c3): only the photos sample_00000-00029 may be
used. sample_00030-00059 are the withheld Track B test photos, so load_scenes drops those photos AND
their Blender twins (renders of the same scene configurations) from everything.

Every Track B feature is binary. Gated features (e.g. the codriver's emotion) are null in the
label when their gate is absent; the official evaluator skips null labels, so they are trained
with a masked loss and always predicted at inference.
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"

# Same tuple as TRACK_B_FEATURES in upstream/starterkit/track_b/track_b_evaluator.py (31 features since the
# organisers' evaluation release, starter kit 1c96d19; the first release scored 23).
FEATURES = (
    "driver_gender", "driver_tshirt_color", "driver_emotion", "driver_phone", "driver_safety_belt",
    "passenger_codriver", "passenger_codriver_gender", "passenger_codriver_tshirt_color",
    "passenger_codriver_emotion", "codriver_safety_belt",
    "passenger_rear_seat_left", "passenger_rear_left_gender", "passenger_rear_left_tshirt_color",
    "passenger_rear_left_emotion", "passenger_rear_left_safety_belt",
    "passenger_rear_seat_right", "passenger_rear_right_gender", "passenger_rear_right_tshirt_color",
    "passenger_rear_right_emotion", "passenger_rear_right_safety_belt",
    "phone_codriver_seat", "phone_codriver_seat_color",
    "colabottle_codriver_seat", "colacan_codriver_seat",
    "suitcase", "suitcase_color", "suitcase_location", "suitcase_pose",
    "baby_seat", "baby_seat_orientation", "baby",
)

# Allowed values per feature (participant_starter.ipynb feature table). Index 1 is the positive class.
CLASSES = {
    "driver_gender": ("FEMALE", "MALE"),
    "driver_tshirt_color": ("BLACK", "WHITE"),
    "passenger_codriver_gender": ("FEMALE", "MALE"),
    "passenger_codriver_tshirt_color": ("BLACK", "WHITE"),
    "passenger_rear_left_gender": ("FEMALE", "MALE"),
    "passenger_rear_right_gender": ("FEMALE", "MALE"),
    "passenger_rear_right_emotion": ("SERIOUS", "HAPPY"),
    "suitcase_color": ("ANTRACITE", "YELLOW"),
    "driver_emotion": ("SERIOUS", "HAPPY"),
    "passenger_codriver_emotion": ("SERIOUS", "HAPPY"),
    "passenger_rear_left_emotion": ("SERIOUS", "HAPPY"),
    "passenger_rear_left_tshirt_color": ("BLACK", "WHITE"),
    "passenger_rear_right_tshirt_color": ("BLACK", "WHITE"),
    "phone_codriver_seat_color": ("BLACK", "WHITE"),
    "suitcase_location": ("REAR_SEAT", "CO_DRIVER_SEAT"),
    "suitcase_pose": ("FLAT", "UPWARDS"),
    "baby_seat_orientation": ("FRONT_FACING", "REAR_FACING"),
}
for _f in FEATURES:
    CLASSES.setdefault(_f, ("NO", "YES"))

# Feature -> the occupancy/presence feature that must be YES for it to be labelled.
GATES = {
    "passenger_codriver_gender": "passenger_codriver",
    "passenger_codriver_tshirt_color": "passenger_codriver",
    "passenger_rear_left_gender": "passenger_rear_seat_left",
    "passenger_rear_right_gender": "passenger_rear_seat_right",
    "passenger_rear_right_emotion": "passenger_rear_seat_right",
    "suitcase_color": "suitcase",
    "passenger_codriver_emotion": "passenger_codriver",
    "codriver_safety_belt": "passenger_codriver",
    "passenger_rear_left_tshirt_color": "passenger_rear_seat_left",
    "passenger_rear_left_emotion": "passenger_rear_seat_left",
    "passenger_rear_left_safety_belt": "passenger_rear_seat_left",
    "passenger_rear_right_tshirt_color": "passenger_rear_seat_right",
    "passenger_rear_right_safety_belt": "passenger_rear_seat_right",
    "phone_codriver_seat_color": "phone_codriver_seat",
    "suitcase_location": "suitcase",
    "suitcase_pose": "suitcase",
    "baby_seat_orientation": "baby_seat",
    "baby": "baby_seat",
}


WITHHELD_STEMS = frozenset(f"sample_{i:05d}" for i in range(30, 60))


@dataclass(frozen=True)
class Scene:
    key: str          # unique id, e.g. "base/sample_00003", "real/sample_00003", "ext/sample_0042"
    domain: str       # "sim" or "real"
    source: str       # "base", "real" or "ext"
    stem: str         # label stem
    image: Path
    label: dict

    @property
    def twin(self) -> str:
        """Scene-configuration id shared by a real photo and its Blender twin."""
        return f"main/{self.stem}" if self.source in ("base", "real") else f"ext/{self.stem}"


def encode(label: dict) -> list[float]:
    """Binary targets per feature; -1 marks a null (unscored) label."""
    out = []
    for feature in FEATURES:
        value = label.get(feature)
        if value is None:
            out.append(-1.0)
            continue
        value = str(value).strip().upper()
        if value not in CLASSES[feature]:
            raise ValueError(f"{feature}: unexpected value {value!r}")
        out.append(float(CLASSES[feature].index(value)))
    return out


def load_scenes(data_dir: Path = DATA) -> list[Scene]:
    scenes = []
    main, ext = data_dir / "hf-main", data_dir / "hf-extended"
    for label_path in sorted((main / "labels").glob("sample_*.json")):
        stem = label_path.stem
        if stem in WITHHELD_STEMS:
            continue  # withheld test photo and its twin: never loaded
        label = json.loads(label_path.read_text())
        sim = main / "images" / f"{stem}_sim.png"
        real = main / "real" / f"{stem}_real.jpg"
        if sim.exists():
            scenes.append(Scene(f"base/{stem}", "sim", "base", stem, sim, label))
        if real.exists():
            scenes.append(Scene(f"real/{stem}", "real", "real", stem, real, label))
    for label_path in sorted((ext / "labels").glob("sample_*.json")):
        stem, label = label_path.stem, json.loads(label_path.read_text())
        sim = ext / "images" / f"{stem}_sim.png"
        if sim.exists():
            scenes.append(Scene(f"ext/{stem}", "sim", "ext", stem, sim, label))
    return scenes


def make_splits(scenes: list[Scene], n_folds: int = 5, n_sim_val: int = 250, seed: int = 0) -> dict:
    """Fixed evaluation splits.

    sim_val : n_sim_val base renders without a real twin (sample_00060+), never trained on in CV runs.
    real_folds : n_folds folds over the 30 public real photos. A fold's photos AND their Blender twins
                 are left out of that fold's training run.
    """
    rng = random.Random(seed)
    base_plain = sorted(s.key for s in scenes if s.source == "base" and int(s.stem.split("_")[1]) >= 60)
    sim_val = sorted(rng.sample(base_plain, n_sim_val))
    real = sorted(s.key for s in scenes if s.source == "real")
    rng.shuffle(real)
    folds = [sorted(real[i::n_folds]) for i in range(n_folds)]
    return {"seed": seed, "sim_val": sim_val, "real_folds": folds}
