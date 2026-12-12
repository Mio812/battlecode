"""Same situation, different decisions: an enemy head within 3 steps at the start of a dragon's turn. Per group
(our length bucket x distance x enemy longer/shorter), what the dragon did (approach / keep / retreat the distance to
that head's position, sprint, split) and whether it died within 2 rounds (any cause / head-on), for the top teams'
dragons vs ours.

  python situation_study.py [--team 939] DIR [DIR ...]       (sides of team 939 = "us", all others = "top")
"""
import collections
import multiprocessing as mp
import sys

from mech_positions import tdist
from replay_state import events, turns
from top_econ import jobs_for

OURS = 939
MAPS = None
LO, HI = 0, 499


def _init(maps, lo, hi):
    global MAPS, LO, HI
    MAPS, LO, HI = maps, lo, hi


def lb(L):
    return "L2-3" if L <= 3 else ("L4-6" if L <= 6 else ("L7-12" if L <= 12 else "L13+"))


def one(job):
    path, meta = job
    if MAPS and str(meta.get("map", "")).lower() not in MAPS:
        return collections.Counter()
    mt = events(path)[0]
    W, H = int(mt.split()[1]), int(mt.split()[2])
    deaths = []
    rows = collections.defaultdict(list)            # round -> [(team, did, head, length, action, arg)]
    for t in turns(path, render_text=False, deaths=deaths):
        rows[t.round].append((t.team, t.did, t.head, t.length, t.action, t.arg))
    died = {}
    for rnd, did, team, L, cause, head, cur in deaths:
        died[did] = (rnd, cause)
    nxt = {}
    for r, lst in rows.items():
        for team, did, head, L, a, g in lst:
            nxt[(did, r)] = head
    out = collections.Counter()
    for r, lst in rows.items():
        if r < LO or r > HI:
            continue
        prev = rows.get(r - 1)
        if not prev:
            continue
        for team, did, head, L, a, g in lst:
            enemies = [(tdist(head, h2, W, H), h2, L2) for t2, d2, h2, L2, _, _ in prev if t2 != team]
            enemies = [e for e in enemies if e[0] <= 3]
            if not enemies:
                continue
            d0, eh, el = min(enemies)
            tid = meta["team" + team + "Id"]
            who = "us" if tid == OURS else "top"
            nh = nxt.get((did, r + 1))
            if a == "move" and g and len(g) > 1:
                act = "sprint"
            elif a == "split":
                act = "split"
            elif nh is None:
                act = "died/other"
            else:
                d1 = tdist(nh, eh, W, H)
                act = "approach" if d1 < d0 else ("retreat" if d1 > d0 else "keep")
            dd = died.get(did)
            dead = dd is not None and r <= dd[0] <= r + 2
            headon = dead and dd[1] == "head-on"
            key = (who, lb(L), d0, "enemy longer" if el > L else "enemy not longer")
            out[key + (act,)] += 1
            out[key + ("n",)] += 1
            out[key + ("dead",)] += dead
            out[key + ("headon",)] += headon
    return out


def main():
    global MAPS, LO, HI
    args = sys.argv[1:]
    while args and args[0].startswith("--"):
        a = args.pop(0)
        if a.startswith("--maps="):
            MAPS = set(x.strip().lower() for x in a[7:].split(","))
        elif a.startswith("--rounds="):
            LO, HI = map(int, a[9:].split("-"))
    jobs = [j for d in args for j in jobs_for(d)]
    with mp.Pool(14, initializer=_init, initargs=(MAPS, LO, HI)) as pool:
        tot = sum(pool.map(one, jobs, chunksize=4), collections.Counter())
    groups = sorted({k[:4] for k in tot})
    print(f"{len(jobs)} games. enemy head within 3 at the start of the turn: what the dragon did, and died within 2 rounds")
    for g in groups:
        if g[0] != "top":
            continue
        for who in ("top", "us"):
            k = (who,) + g[1:]
            n = tot[k + ("n",)]
            if n < 100:
                continue
            acts = "  ".join(f"{a} {tot[k + (a,)] / n:4.0%}" for a in ("approach", "keep", "retreat", "sprint", "split"))
            print(f"{who:3s} {g[1]:6s} d={g[2]} {g[3]:16s} n={n:6d}  {acts}   died {tot[k + ('dead',)] / n:5.1%} "
                  f"(head-on {tot[k + ('headon',)] / n:5.1%})")


if __name__ == "__main__":
    main()
