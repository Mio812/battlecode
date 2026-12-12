"""Per team on one map, from the real ladder games we hold: median total length / longest dragon / dragon count at
every checkpoint, the material share, and the win rate - so a team's plan over the game can be compared with ours.
Optionally only the teams named.

  python team_curves.py MAP_NAME [--teams=Z-A,SHINK AI 6500,...] [--min=6] DIR [DIR ...]
"""
import collections
import multiprocessing as mp
import statistics as st
import sys

from replay_state import turns
from top_econ import jobs_for

CK = (0, 50, 100, 150, 200, 250, 300, 350, 400, 425, 450, 475, 499)


def one(job):
    path, meta = job
    tot = collections.defaultdict(collections.Counter)
    lng = collections.defaultdict(collections.Counter)
    cnt = collections.defaultdict(collections.Counter)
    seen = collections.defaultdict(set)
    try:
        for t in turns(path, render_text=False):
            if t.round in CK and t.did not in seen[t.round]:
                seen[t.round].add(t.did)
                tot[t.round][t.team] += t.length
                lng[t.round][t.team] = max(lng[t.round][t.team], t.length)
                cnt[t.round][t.team] += 1
    except Exception:
        return None
    out = []
    for side in "AB":
        other = "B" if side == "A" else "A"
        out.append({"team": meta.get("team" + side), "won": (meta.get("winner") or "").upper() == side,
                    "curve": {r: (tot[r][side], lng[r][side], cnt[r][side], tot[r][other], lng[r][other])
                              for r in tot}})
    return out


def main():
    args = sys.argv[1:]
    name = args[0]
    teams = next((a[8:].split(",") for a in args if a.startswith("--teams=")), None)
    mn = int(next((a[6:] for a in args if a.startswith("--min=")), 6))
    dirs = [a for a in args[1:] if not a.startswith("--")]
    jobs = [(p, m) for d in dirs for p, m in jobs_for(d) if m.get("map") == name]
    with mp.Pool(14) as pool:
        res = [x for r in pool.map(one, jobs, chunksize=4) if r for x in r]
    by = collections.defaultdict(list)
    for r in res:
        by[r["team"]].append(r)
    order = sorted(by, key=lambda t: -sum(r["won"] for r in by[t]) / len(by[t]))
    for tm in order:
        rs = by[tm]
        if (teams and tm not in teams) or len(rs) < mn:
            continue
        w = sum(r["won"] for r in rs) / len(rs)
        print(f"{tm}  ({len(rs)} games, won {w:.0%})   median: our total / our longest / our dragons  ||  "
              f"opponent total / opponent longest")
        for rr in CK:
            xs = [r["curve"][rr] for r in rs if rr in r["curve"]]
            if len(xs) < max(3, len(rs) // 3):
                continue
            m = [st.median(x[i] for x in xs) for i in range(5)]
            print(f"   r{rr:3d}: {m[0]:5.0f} {m[1]:4.0f} {m[2]:4.0f}  ||  {m[3]:5.0f} {m[4]:4.0f}   (n={len(xs)})")


if __name__ == "__main__":
    main()
