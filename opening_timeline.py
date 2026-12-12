"""Opening timeline of one map in our ladder games: every 5 rounds up to UPTO, both sides' dragons, total length,
splits, deaths by cause (head-on split into 'we moved' / 'they moved'), eaten.

  python opening_timeline.py MAP DIR [DIR ...]
"""
import collections
import json
import os
import statistics as st
import sys

from replay_state import turns

UPTO = 60


def main():
    mp_, dirs = sys.argv[1].lower(), sys.argv[2:]
    rows = collections.defaultdict(lambda: collections.defaultdict(list))
    n_games = 0
    for d in dirs:
        idx = json.load(open(os.path.join(d, "index.json"), encoding="utf-8"))
        us = idx["us"]
        for gid, g in idx["games"].items():
            if g["map"].lower() != mp_:
                continue
            p = os.path.join(d, gid + ".replay")
            if not os.path.exists(p):
                continue
            n_games += 1
            deaths = []
            snap = collections.defaultdict(lambda: collections.Counter())
            team = {}
            for t in turns(p, render_text=False, deaths=deaths):
                if t.round > UPTO:
                    break
                team[t.did] = t.team
                b = t.round // 5
                side = "us" if t.team == us else "them"
                if t.round % 5 == 0:
                    snap[b][side + " dragons"] += 1
                    snap[b][side + " length"] += t.length
                if t.action == "split":
                    snap[b][side + " splits"] += 1
                snap[b][side + " ate"] += t.ate or 0
            for rnd, did, tm, L, cause, head, cur in deaths:
                if rnd > UPTO:
                    continue
                side = "us" if tm == us else "them"
                if cause == "head-on":
                    mover = "own" if cur == did else ("mate" if team.get(cur) == tm else "enemy")
                    snap[rnd // 5][side + " head-on by " + mover] += 1
                else:
                    snap[rnd // 5][side + " " + cause[:5]] += 1
            for b, c in snap.items():
                for k, v in c.items():
                    rows[b][k].append(v)
    print(f"{mp_}: {n_games} games (means per game; 'head-on by own' = the dying dragon moved into the head)")
    for b in sorted(rows):
        c = rows[b]
        f = lambda k: sum(c.get(k, [])) / n_games
        print(f"  r{b * 5:3d}-{b * 5 + 4:3d}: dragons {f('us dragons'):4.1f}/{f('them dragons'):4.1f}  length {f('us length'):5.1f}/{f('them length'):5.1f}  "
              f"ate {f('us ate'):4.1f}/{f('them ate'):4.1f}  splits {f('us splits'):3.1f}/{f('them splits'):3.1f}  "
              f"us died: ho-own {f('us head-on by own'):3.1f} ho-enemy {f('us head-on by enemy'):3.1f} other {f('us wall') + f('us other') + f('us self'):3.1f} | "
              f"them died: ho-own {f('them head-on by own'):3.1f} ho-enemy {f('them head-on by enemy'):3.1f}")


if __name__ == "__main__":
    main()
