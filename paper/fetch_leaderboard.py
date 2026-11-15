"""Fetch team carla's official Track B result from the organisers' public leaderboard data.

  .venv/bin/python -I paper/fetch_leaderboard.py      -> paper/leaderboard_carla.json

Keeps only our own best scored entry (the leaderboard ranks each team by the feature accuracy of its best
submission), its rank, the number of ranked teams and how many of them score 1.0. No other team's numbers are
stored. Read-only GET of https://raw.githubusercontent.com/isu-challenge/isu-challenge.github.io/main/data/leaderboard.json
(the data behind https://isu-challenge.github.io). The paper only reports these numbers; nothing is tuned on them.
"""
from __future__ import annotations

import json
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

URL = "https://raw.githubusercontent.com/isu-challenge/isu-challenge.github.io/main/data/leaderboard.json"
TEAM = "carla"
OUT = Path(__file__).resolve().parent / "leaderboard_carla.json"


def main():
    with urllib.request.urlopen(URL, timeout=30) as response:
        board = json.load(response)
    track_b = [e for e in board["entries"] if str(e.get("track", "")).lower() in ("b", "track_b")]
    best: dict[str, dict] = {}
    for entry in track_b:
        team = entry.get("team_id") or entry.get("display_name")
        if team not in best or entry["metrics"]["accuracy"] > best[team]["metrics"]["accuracy"]:
            best[team] = entry
    ranking = sorted(best.values(), key=lambda e: -e["metrics"]["accuracy"])
    ours = best.get(TEAM)
    if ours is None:
        raise SystemExit(f"no scored Track B entry for team {TEAM!r}")
    rank = 1 + sum(e["metrics"]["accuracy"] > ours["metrics"]["accuracy"] for e in ranking)
    result = {
        "source": URL,
        "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "leaderboard_updated_at": board.get("updated_at"),
        "team": TEAM,
        "entry": {k: ours.get(k) for k in ("pull_request", "commit", "evaluated_at", "hardware", "evaluator_ref", "metrics")},
        "our_scored_entries": sum((e.get("team_id") or e.get("display_name")) == TEAM for e in track_b),
        "rank": rank,
        "teams": len(ranking),
        "teams_at_1": sum(e["metrics"]["accuracy"] == 1.0 for e in ranking),
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    m = result["entry"]["metrics"]
    print(f"carla: accuracy {m['accuracy']:.4f} ({m['correct_features']}/{m['evaluated_features']}), "
          f"rank {rank} of {result['teams']} ({result['teams_at_1']} at 1.0), PR #{result['entry']['pull_request']}, "
          f"{result['entry']['evaluated_at']} -> {OUT.name}")


if __name__ == "__main__":
    main()
