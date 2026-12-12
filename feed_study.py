"""How do teams feed their champion? Round-500 games, rounds FROM..499, per team: deaths (cause, length) and how far
each died from the team's longest dragon's head that round; what the longest dragon ate; big split-reversals.

  python feed_study.py [--from 330] DIR [DIR ...]
"""
import argparse
import collections
import multiprocessing as mp
import statistics as st

from mech_positions import tdist
from replay_state import events, turns
from top_econ import jobs_for


def one(job):
    path, meta, start = job
    mt = events(path)[0]
    W, H = int(mt.split()[1]), int(mt.split()[2])
    deaths = []
    rows = collections.defaultdict(list)           # round -> [(team, did, head, length, ate, action, arg)]
    last = 0
    for t in turns(path, render_text=False, deaths=deaths):
        last = max(last, t.round)
        if t.round >= start:
            rows[t.round].append((t.team, t.did, t.head, t.length, t.ate or 0, t.action, t.arg))
    if last < 499:
        return None
    out = {}
    for side in "AB":
        champ_ate = 0
        big_splits = 0
        for r in range(start, 500):
            mine = [x for x in rows.get(r, []) if x[0] == side]
            if not mine:
                continue
            top = max(mine, key=lambda x: x[3])
            champ_ate += top[4]
            big_splits += sum(1 for x in mine if x[5] == "split" and x[6] and x[3] >= 6 and x[6] >= x[3] - 3)
        d_dist = collections.Counter()
        causes = collections.Counter()
        lens = []
        for rnd, did, team, L, cause, head, cur in deaths:
            if team != side or rnd < start:
                continue
            mine = [x for x in rows.get(rnd, []) if x[0] == side and x[1] != did]
            if mine and head is not None:
                top = max(mine, key=lambda x: x[3])
                dd = tdist(head, top[2], W, H)
                d_dist["adjacent(<=2)" if dd <= 2 else ("near(3-5)" if dd <= 5 else "far(6+)")] += 1
            causes[cause] += 1
            lens.append(L)
        out[side] = {"team": meta["team" + side + "Id"], "name": meta["team" + side], "won": meta["winner"] == side.lower(),
                     "deaths": sum(causes.values()), "causes": causes, "dist": d_dist,
                     "lost": sum(lens), "champ_ate": champ_ate, "big_splits": big_splits}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--from", dest="start", type=int, default=330)
    a = ap.parse_args()
    jobs = [(p, m, a.start) for d in a.dirs for p, m in jobs_for(d)]
    with mp.Pool(14) as pool:
        res = [r for r in pool.map(one, jobs, chunksize=4) if r]
    per = collections.defaultdict(list)
    for r in res:
        for v in r.values():
            per[(v["team"], v["name"])].append(v)
    print(f"{len(res)} round-500 games, rounds {a.start}-499, per game (means)")
    for (tid, name), vs in sorted(per.items(), key=lambda kv: -sum(v["won"] for v in kv[1]) / len(kv[1])):
        if len(vs) < 4:
            continue
        n = len(vs)
        dist = collections.Counter()
        causes = collections.Counter()
        for v in vs:
            dist.update(v["dist"])
            causes.update(v["causes"])
        tot = sum(dist.values()) or 1
        print(f"{str(name)[:20]:20s} n {n:3d} win {sum(v['won'] for v in vs) / n:4.2f}  deaths {sum(v['deaths'] for v in vs) / n:5.1f} "
              f"lost {sum(v['lost'] for v in vs) / n:5.1f}  champion ate {sum(v['champ_ate'] for v in vs) / n:5.1f}  "
              f"big split-reversals {sum(v['big_splits'] for v in vs) / n:4.1f}  died vs longest head: " +
              " ".join(f"{k} {v / tot:.0%}" for k, v in sorted(dist.items())) + "  causes: " +
              ",".join(f"{k[:5]} {v / n:.1f}" for k, v in causes.most_common(4)))


if __name__ == "__main__":
    main()
