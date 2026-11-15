"""Per-feature value counts of the Track B features in a label folder."""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "upstream/starterkit/track_b"))
from track_b_evaluator import TRACK_B_FEATURES  # noqa: E402

for folder in sys.argv[1:]:
    paths = sorted(Path(folder).glob("*.json"))
    counts = defaultdict(Counter)
    per_scene = []
    for p in paths:
        lab = json.loads(p.read_text())
        n = 0
        for f in TRACK_B_FEATURES:
            v = lab.get(f)
            counts[f][str(v).upper() if v is not None else "null"] += 1
            n += v is not None
        per_scene.append(n)
        counts["env"][lab.get("env")] += 1
    print(f"== {folder}: {len(paths)} scenes, scored features/scene mean {sum(per_scene)/len(per_scene):.2f}")
    for f in TRACK_B_FEATURES + ("env",):
        print(f"  {f:36s} {dict(counts[f].most_common())}")
