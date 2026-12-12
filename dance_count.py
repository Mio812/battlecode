"""Champion 'wall handovers' per map in round-500 games of our ladder battles: from round 350, our longest dragon
changes id and the old one died by 'wall' (the 2-long head left by a split-reversal at a dead end), and whether it
died inside a dead-end branch; plus our champion length at 350/400/450/499 (medians).

  python dance_count.py DIR [DIR ...]
"""
import collections
import json
import os
import statistics as st
import sys

from deadends import dead_ends
from mapdata_build import decode
from replay_state import turns


def main():
    by_map = collections.Counter()
    in_dead = collections.Counter()
    games = collections.Counter()
    champ = collections.defaultdict(lambda: collections.defaultdict(list))
    cache = {}
    for d in sys.argv[1:]:
        idx = json.load(open(os.path.join(d, "index.json"), encoding="utf-8"))
        us = idx["us"]
        for gid, g in idx["games"].items():
            p = os.path.join(d, gid + ".replay")
            if not os.path.exists(p):
                continue
            f = os.path.join("maps_ladder", g["map"].lower().replace(" ", "_") + ".map")
            if f not in cache:
                cache[f] = dead_ends(decode(f)) if os.path.exists(f) else set()
            dead = cache[f]
            deaths = []
            rows = collections.defaultdict(dict)
            last = 0
            for t in turns(p, render_text=False, deaths=deaths):
                last = max(last, t.round)
                if t.round >= 349 and t.team == us:
                    rows[t.round][t.did] = t.length
            if last < 499:
                continue
            games[g["map"]] += 1
            for r in (350, 400, 450, 499):
                if rows.get(r):
                    champ[g["map"]][r].append(max(rows[r].values()))
            fate = {did: (rnd, cause, head) for rnd, did, tm, L, cause, head, cur in deaths if tm == us}
            prev = None
            for r in sorted(rows):
                if not rows[r]:
                    continue
                L, did = max((v, k) for k, v in rows[r].items())
                if prev and did != prev[1] and L < prev[0]:
                    f_ = fate.get(prev[1])
                    if f_ and f_[1] == "wall":
                        by_map[g["map"]] += 1
                        in_dead[g["map"]] += f_[2] in dead
                prev = (L, did)
    for m in sorted(games):
        n = games[m]
        cc = champ[m]
        print(f"  {m:18s} {n} round-500 games: wall handovers {by_map[m] / n:5.1f}/game ({in_dead[m] / max(1, by_map[m]):.0%} in dead ends)   "
              f"champion r350 {st.median(cc[350]) if cc[350] else 0:.0f}  r400 {st.median(cc[400]) if cc[400] else 0:.0f}  "
              f"r450 {st.median(cc[450]) if cc[450] else 0:.0f}  end {st.median(cc[499]) if cc[499] else 0:.0f}")


if __name__ == "__main__":
    main()
