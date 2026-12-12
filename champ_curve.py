"""Round-500 games: each side's LONGEST dragon (whatever its id - split-reversals hand the body to a new id), its total
length and dragon count at checkpoints; medians per team.

  python champ_curve.py DIR [DIR ...]
"""
import collections
import multiprocessing as mp
import statistics as st
import sys

from replay_state import turns
from top_econ import jobs_for

CK = (150, 200, 250, 300, 350, 400, 420, 450, 480, 499)


def one(job):
    path, meta = job
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    last = 0
    for t in turns(path, render_text=False):
        last = max(last, t.round)
        if t.round in CK:
            by[t.round][t.team].append(t.length)
    if last < 499:
        return None
    return {side: {"team": meta["team" + side + "Id"], "name": meta["team" + side], "won": meta["winner"] == side.lower(),
                   "long": {c: max(by[c][side]) if by[c][side] else 0 for c in CK},
                   "total": {c: sum(by[c][side]) for c in CK}, "n": {c: len(by[c][side]) for c in CK}}
            for side in "AB"}


def main():
    jobs = [j for d in sys.argv[1:] for j in jobs_for(d)]
    with mp.Pool(14) as pool:
        res = [r for r in pool.map(one, jobs, chunksize=4) if r]
    per = collections.defaultdict(list)
    for r in res:
        for v in r.values():
            per[(v["team"], v["name"])].append(v)
    print(f"{len(res)} round-500 games; medians per team: longest dragon (total length / dragons) at each round")
    print(f"{'team':20s} {'n':>3s} {'win':>5s}  " + " ".join(f"{'r' + str(c):>13s}" for c in CK))
    for (tid, name), vs in sorted(per.items(), key=lambda kv: -sum(v["won"] for v in kv[1]) / len(kv[1])):
        if len(vs) < 4:
            continue
        cells = []
        for c in CK:
            cells.append(f"{st.median(v['long'][c] for v in vs):4.0f}({st.median(v['total'][c] for v in vs):4.0f}/"
                         f"{st.median(v['n'][c] for v in vs):2.0f})")
        print(f"{str(name)[:20]:20s} {len(vs):3d} {sum(v['won'] for v in vs) / len(vs):5.2f}  " + " ".join(f"{x:>13s}" for x in cells))


if __name__ == "__main__":
    main()
