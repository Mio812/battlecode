"""Where do long dragons walk when no enemy is near? For dragons of length >= MINL in rounds FROM..499 with no enemy
head within 3: the walls around the head tile (0 = open ... 3 = pocket), whether the head is in a dead-end branch,
and the free tiles within 2 steps (walls only, bodies ignored), top teams vs us.

  python openness_study.py DIR [DIR ...]
"""
import collections
import multiprocessing as mp
import os
import sys

from deadends import dead_ends
from mapdata_build import decode
from mech_positions import tdist
from replay_state import events, turns
from top_econ import jobs_for

MINL, FROM = 10, 250
_M = {}


def mapinfo(name):
    f = os.path.join("maps_ladder", str(name).lower().replace(" ", "_") + ".map")
    if f not in _M:
        if not os.path.exists(f):
            _M[f] = None
        else:
            m = decode(f)
            walls = collections.Counter()
            for (c, d) in m["kelp"]:
                walls[c] += 1
            _M[f] = (m["W"], m["H"], walls, dead_ends(m))
    return _M[f]


def one(job):
    path, meta = job
    info = mapinfo(meta["map"])
    if info is None:
        return None
    W, H, walls, dead = info
    rows = collections.defaultdict(list)
    for t in turns(path, render_text=False):
        if t.round >= FROM - 1:
            rows[t.round].append((t.team, t.head, t.length))
    out = collections.Counter()
    for r, lst in rows.items():
        if r < FROM:
            continue
        prev = rows.get(r - 1, [])
        for team, head, L in lst:
            if L < MINL:
                continue
            if any(t2 != team and tdist(head, h2, W, H) <= 3 for t2, h2, _ in prev):
                continue
            who = "us" if meta["team" + team + "Id"] == 939 else "top"
            out[(who, "n")] += 1
            out[(who, "walls" + str(min(walls[head], 3)))] += 1
            out[(who, "dead")] += head in dead
    return out


def main():
    jobs = [j for d in sys.argv[1:] for j in jobs_for(d)]
    with mp.Pool(14) as pool:
        tot = sum((c for c in pool.map(one, jobs, chunksize=4) if c), collections.Counter())
    for who in ("top", "us"):
        n = tot[(who, "n")] or 1
        print(f"{who}: {n} long-dragon turns without an enemy within 3 (rounds {FROM}+, length >= {MINL}): walls around the head "
              + " ".join(f"{k}:{tot[(who, 'walls' + str(k))] / n:.1%}" for k in range(4))
              + f"  in a dead-end branch {tot[(who, 'dead')] / n:.1%}")


if __name__ == "__main__":
    main()
