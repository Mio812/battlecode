"""Opening (rounds LO..HI) of one map in our ladder games: per side, share of dragon-turns engaged (an enemy head
within 3), mean distance to the nearest enemy head, pearls eaten per dragon-turn, and a dragon within 2 of each
spawning pearl (near2) - where are our dragons looking while theirs eat?

  python opening_focus.py MAP DIR [DIR ...]
"""
import collections
import json
import os
import sys

from mech_positions import spawn_events, tdist
from replay_state import events, turns

LO, HI = 5, 40


def main():
    mp_, dirs = sys.argv[1].lower(), sys.argv[2:]
    c = collections.Counter()
    for d in dirs:
        idx = json.load(open(os.path.join(d, "index.json"), encoding="utf-8"))
        us = idx["us"]
        for gid, g in idx["games"].items():
            if g["map"].lower() != mp_:
                continue
            p = os.path.join(d, gid + ".replay")
            if not os.path.exists(p):
                continue
            mt = events(p)[0]
            W, H = int(mt.split()[1]), int(mt.split()[2])
            rows = collections.defaultdict(list)
            for t in turns(p, render_text=False):
                if t.round > HI:
                    break
                rows[t.round].append((t.team, t.head, t.ate or 0))
            _, _, _, sp = spawn_events(p)
            for r in range(LO, HI + 1):
                for team, head, ate in rows.get(r, []):
                    side = "us" if team == us else "them"
                    enemy = [tdist(head, h2, W, H) for t2, h2, _ in rows.get(r - 1, []) if t2 != team]
                    dmin = min(enemy) if enemy else 99
                    c[side + " turns"] += 1
                    c[side + " engaged"] += dmin <= 3
                    c[side + " dist"] += min(dmin, 20)
                    c[side + " ate"] += ate
            for r, cell in sp:
                if LO <= r <= HI:
                    for side, team in (("us", us), ("them", "B" if us == "A" else "A")):
                        c[side + " spawns"] += 1
                        c[side + " near2"] += any(tdist(h, cell, W, H) <= 2 for t2, h, _ in rows.get(r, []) if t2 == team)
    for side in ("us", "them"):
        n = c[side + " turns"] or 1
        print(f"{side:4s}: engaged {c[side + ' engaged'] / n:5.1%}  mean distance to the nearest enemy head {c[side + ' dist'] / n:4.1f}  "
              f"ate per dragon-turn {c[side + ' ate'] / n:.3f}  near2 {c[side + ' near2'] / max(1, c[side + ' spawns']):5.1%}")


if __name__ == "__main__":
    main()
