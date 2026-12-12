"""Pearls eaten per dragon-turn, us vs them, per map, over our scrim replays (production decides both game types)."""
import collections
import json
import multiprocessing as mp
import os
import sys

from replay_state import turns


def one(job):
    path, us, mp_ = job
    eat, tt = collections.Counter(), collections.Counter()
    early_eat, early_tt = collections.Counter(), collections.Counter()
    for t in turns(path, render_text=False):
        side = "us" if t.team == us else "them"
        eat[side] += t.ate
        tt[side] += 1
        if t.round < 150:
            early_eat[side] += t.ate
            early_tt[side] += 1
    return mp_, eat, tt, early_eat, early_tt


def main():
    battles = sys.argv[1:]
    jobs = []
    for b in battles:
        idx = json.load(open(os.path.join("our_replays", b, "index.json"), encoding="utf-8"))
        for gid, g in idx["games"].items():
            p = os.path.join("our_replays", b, gid + ".replay")
            if os.path.exists(p):
                jobs.append((p, idx["us"].upper(), g["map"]))
    with mp.Pool(12) as pool:
        res = pool.map(one, jobs)
    agg = collections.defaultdict(lambda: [collections.Counter() for _ in range(4)])
    for mp_, e, t, ee, et in res:
        for i, c in enumerate((e, t, ee, et)):
            agg[mp_][i].update(c)
    for mp_, (e, t, ee, et) in sorted(agg.items()):
        r = lambda a, b, s: a[s] / max(1, b[s])
        print(f"{mp_:18s} eat/dragon-turn us {r(e, t, 'us'):.3f} them {r(e, t, 'them'):.3f} | first 150 rounds us "
              f"{r(ee, et, 'us'):.3f} them {r(ee, et, 'them'):.3f} | dragon-turns us {t['us']} them {t['them']}")


if __name__ == "__main__":
    main()
