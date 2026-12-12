"""How do teams grow the dragon that decides round 500? For every game that went to round 500, per side: the
champion = that side's longest dragon at the end. Its length at checkpoints, when it was born (split child or start),
its last voluntary split, and how much it ate per window - vs the team's second-longest at the end.

  python champ_study.py DIR [DIR ...]            (top_collect dirs or our_replays/<battle> dirs, as top_econ.py)
"""
import collections
import multiprocessing as mp
import statistics as st
import sys

from replay_state import turns
from top_econ import jobs_for

CK = (100, 200, 250, 300, 350, 400, 420, 450, 480)


def one(job):
    path, meta = job
    length = collections.defaultdict(dict)      # did -> round -> length
    team, born, splits, ate = {}, {}, collections.defaultdict(list), collections.defaultdict(lambda: collections.Counter())
    last = 0
    for t in turns(path, render_text=False):
        last = max(last, t.round)
        length[t.did][t.round] = t.length
        team[t.did] = t.team
        born[t.did] = t.born_round
        if t.action == "split":
            splits[t.did].append(t.round)
        if t.ate:
            ate[t.did][t.round // 50] += t.ate
    if last < 499:
        return None
    out = {}
    for side in "AB":
        alive = [(length[d].get(last, 0), d) for d in length if team[d] == side and last in length[d]]
        if not alive:
            continue
        alive.sort(reverse=True)
        L, d = alive[0]
        second = alive[1][0] if len(alive) > 1 else 0
        out[side] = {"team": meta["team" + side + "Id"], "name": meta["team" + side], "won": meta["winner"] == side.lower(),
                     "final": L, "second": second, "born": born[d] if born[d] is not None else 0,
                     "last_split": max(splits[d]) if splits[d] else -1,
                     "at": {c: length[d].get(c) for c in CK}, "ate": dict(ate[d]), "n_end": len(alive)}
    return out


def main():
    jobs = [j for d in sys.argv[1:] for j in jobs_for(d)]
    with mp.Pool(14) as pool:
        res = [r for r in pool.map(one, jobs, chunksize=4) if r]
    per = collections.defaultdict(list)
    for r in res:
        for side, v in r.items():
            per[(v["team"], v["name"])].append(v)
    rows = sorted(per.items(), key=lambda kv: -sum(v["won"] for v in kv[1]) / len(kv[1]))
    print(f"{len(res)} games that went to round 500. Champion = the longest dragon at the end (medians)")
    print(f"{'team':20s} {'n':>3s} {'win':>5s} {'final':>6s} {'2nd':>5s} {'born':>5s} {'lastsplit':>9s}  " +
          " ".join(f"{'L@' + str(c):>6s}" for c in CK) + "   ate per 50 rounds (0-49, 50-99, ...)")
    for (tid, name), vs in rows:
        if len(vs) < 3:
            continue
        med = lambda xs: st.median(xs) if xs else float("nan")
        at = []
        for c in CK:
            xs = [v["at"][c] for v in vs if v["at"].get(c) is not None]
            at.append(f"{med(xs):6.1f}" if xs else "     -")
        ate = [med([v["ate"].get(k, 0) for v in vs]) for k in range(10)]
        print(f"{str(name)[:20]:20s} {len(vs):3d} {sum(v['won'] for v in vs) / len(vs):5.2f} {med([v['final'] for v in vs]):6.1f} "
              f"{med([v['second'] for v in vs]):5.1f} {med([v['born'] for v in vs]):5.0f} {med([v['last_split'] for v in vs]):9.0f}  " +
              " ".join(at) + "   " + " ".join(f"{a:.0f}" for a in ate))


if __name__ == "__main__":
    main()
