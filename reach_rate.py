"""How often does a dragon have a pearl within reach (BFS <= 3 in its window), us vs them, rounds 0-150?"""
import collections
import json
import os
import sys

from obsfeat import features, parse_block
from replay_state import game_info, turns


def main():
    agg = collections.defaultdict(collections.Counter)
    for path in sys.argv[1:]:
        idx = json.load(open(os.path.join(os.path.dirname(path), "index.json"), encoding="utf-8"))
        us = idx["us"].upper()
        info = game_info(path)
        W, H = info["W"], info["H"]
        mp_ = info["map"]
        for t in turns(path):
            if t.round > 150:
                continue
            side = "us" if t.team == us else "them"
            f = features(parse_block(t.text, W, H), t.did, t.team)
            c = agg[(mp_, side)]
            c["turns"] += 1
            c["reach"] += f["pearl_d"] is not None and f["pearl_d"] <= 3
            c["visible"] += f["n_pearls"] > 0
            c["pearls_in_view"] += f["n_pearls"]
            c["ate"] += t.ate
    for (mp_, side), c in sorted(agg.items()):
        n = max(1, c["turns"])
        print(f"{mp_:14s} {side:4s} turns {c['turns']:6d}  pearl in view {c['visible'] / n:5.0%}  within 3 {c['reach'] / n:5.0%}  "
              f"pearls/view {c['pearls_in_view'] / n:4.2f}  ate/turn {c['ate'] / n:.3f}")


if __name__ == "__main__":
    main()
