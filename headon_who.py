"""Head-on deaths of ours: whose move caused them (the dragon whose turn it was) - a teammate, an enemy, or itself.

  python headon_who.py DIR [DIR ...]
"""
import collections
import json
import multiprocessing as mp
import os
import sys

from replay_state import turns


def one(job):
    path, us, map_name = job
    deaths = []
    team = {}
    for t in turns(path, render_text=False, deaths=deaths):
        team[t.did] = t.team
    c = collections.Counter()
    for rnd, did, tm, L, cause, head, cur in deaths:
        if tm != us or cause != "head-on":
            continue
        if cur == did:
            who = "its own move"
        elif cur is None:
            who = "unknown"
        else:
            who = "teammate's move" if team.get(cur) == us else "enemy's move"
        c[(map_name, who, "L<=2" if L <= 2 else "L3+")] += 1
    return c


def main():
    jobs = []
    for d in sys.argv[1:]:
        idx = json.load(open(os.path.join(d, "index.json"), encoding="utf-8"))
        for gid, g in idx["games"].items():
            p = os.path.join(d, gid + ".replay")
            if os.path.exists(p):
                jobs.append((p, idx["us"], g["map"]))
    with mp.Pool(14) as pool:
        tot = sum(pool.map(one, jobs), collections.Counter())
    games = collections.Counter(m for _, _, m in jobs)
    maps = sorted({k[0] for k in tot})
    for m in maps:
        print(f"{m:18s} ({games[m]} games): " + "  ".join(
            f"{who} {sum(v for k, v in tot.items() if k[0] == m and k[1] == who) / games[m]:.1f}"
            for who in ("its own move", "teammate's move", "enemy's move", "unknown")))


if __name__ == "__main__":
    main()
