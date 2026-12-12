"""Late-game economy (rounds LO..HI) of the games in a list (LEDGER_FILE json from loss_analysis.py): per side,
dragons on average, pearls eaten per dragon-round, spawned pearls with a dragon of the side within 2 at spawn time
(near2), share of the spawned pearls each side ate, per map.

  LEDGER_FILE=loss_growth.json python late_econ.py [LO] [HI]
"""
import collections
import json
import os
import statistics as st
import sys

from mech_positions import tdist
from replay_state import events, turns


def main():
    lo = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    hi = int(sys.argv[2]) if len(sys.argv) > 2 else 499
    games = json.load(open(os.environ.get("LEDGER_FILE", "loss_growth.json"), encoding="utf-8"))
    acc = collections.defaultdict(collections.Counter)
    for g in games:
        us = json.load(open(os.path.join(os.path.dirname(g["path"]), "index.json"), encoding="utf-8"))["us"]
        mt, _, _, evs = events(g["path"])
        W, H = int(mt.split()[1]), int(mt.split()[2])
        heads = collections.defaultdict(lambda: collections.defaultdict(list))
        for t in turns(g["path"], render_text=False):
            if lo <= t.round <= hi:
                side = "us" if t.team == us else "them"
                heads[t.round][side].append(t.head)
                acc[(g["map"], side)]["dragon-rounds"] += 1
                acc[(g["map"], side)]["ate"] += t.ate or 0
        rnd, after_death = -1, False
        for ev in evs:
            if ev[0] == "round":
                rnd = ev[1] if ev[1] is not None else rnd + 1
                after_death = False
            elif ev[0] in ("action", "update", "turn"):
                after_death = False
            elif ev[0] == "death":
                after_death = True
            elif ev[0] == "tile" and ev[2] and not after_death and lo <= rnd <= hi:
                c = ev[1][1] * W + ev[1][0]
                for side in ("us", "them"):
                    acc[(g["map"], side)]["spawns"] += 1
                    acc[(g["map"], side)]["near2"] += any(tdist(h, c, W, H) <= 2 for h in heads[rnd][side])
        acc[(g["map"], "us")]["games"] += 1
        acc[(g["map"], "them")]["games"] += 1
    rounds = hi - lo + 1
    for m in sorted({k[0] for k in acc}):
        for side in ("us", "them"):
            a = acc[(m, side)]
            n = a["games"] or 1
            print(f"  {m:16s} {side:4s}: dragons {a['dragon-rounds'] / n / rounds:5.1f}  ate/dragon-round {a['ate'] / max(1, a['dragon-rounds']):.3f}  "
                  f"ate per round {a['ate'] / n / rounds:5.2f}  near2 {a['near2'] / max(1, a['spawns']):5.1%}")


if __name__ == "__main__":
    main()
