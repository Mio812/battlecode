"""Pair the head-on deaths of real games into collision events (same round, heads on the same or adjacent cells):
ours vs theirs (a trade), ours vs ours (FRIENDLY - pure loss), theirs vs theirs; with lengths. Per map and phase.

  python headon_pairs.py [--team=Z-A] DIR [DIR ...]
"""
import collections
import multiprocessing as mp
import sys

from replay_state import events, turns
from top_econ import jobs_for

PH = ((0, 99, "0-99"), (100, 299, "100-299"), (300, 499, "300+"))


def tor(a, b, W, H):
    ax, ay, bx, by = a % W, a // W, b % W, b // W
    dx, dy = abs(ax - bx), abs(ay - by)
    return min(dx, W - dx) + min(dy, H - dy)


def one(job):
    path, meta, want = job
    us = next((s for s in "AB" if meta.get("team" + s) == want or
               (want == "Z-A" and meta.get("team" + s + "Id") == 939)), None)
    if us is None:
        return None
    try:
        mt, _, _, _ = events(path)
        W, H = int(mt.split()[1]), int(mt.split()[2])
        deaths = []
        for t in turns(path, render_text=False, deaths=deaths):
            pass
        hd = [d for d in deaths if d[4] == "head-on" and d[5] is not None]
        by_round = collections.defaultdict(list)
        for d in hd:
            by_round[d[0]].append(d)
        out = collections.Counter()
        for rnd, ds in by_round.items():
            ph = next(p for a, b, p in PH if a <= rnd <= b)
            used = set()
            for i, a in enumerate(ds):
                if i in used:
                    continue
                j = next((j for j in range(i + 1, len(ds)) if j not in used and tor(a[5], ds[j][5], W, H) <= 1), None)
                if j is None:
                    out[(ph, "unpaired", "us" if a[2] == us else "them")] += 1
                    continue
                used.update((i, j))
                b = ds[j]
                kind = ("friendly us" if a[2] == us and b[2] == us else
                        "friendly them" if a[2] != us and b[2] != us else "trade")
                out[(ph, kind)] += 1
                if kind == "friendly us":
                    out[(ph, kind, "len")] += a[3] + b[3]
                elif kind == "trade":
                    mine, theirs = (a, b) if a[2] == us else (b, a)
                    out[(ph, "trade", "len us")] += mine[3]
                    out[(ph, "trade", "len them")] += theirs[3]
        return meta.get("map"), out
    except Exception:
        return None


def main():
    args = sys.argv[1:]
    want = next((a[7:] for a in args if a.startswith("--team=")), "Z-A")
    dirs = [a for a in args if not a.startswith("--")]
    jobs = [(p, m, want) for d in dirs for p, m in jobs_for(d)]
    with mp.Pool(14) as pool:
        res = [r for r in pool.map(one, jobs, chunksize=2) if r]
    agg = collections.defaultdict(collections.Counter)
    n = collections.Counter()
    for m, c in res:
        agg[m].update(c)
        agg["ALL"].update(c)
        n[m] += 1
        n["ALL"] += 1
    print("head-on collisions per game: trades (ours vs theirs, length ours/theirs), FRIENDLY among ours (length lost), "
          "friendly among theirs")
    for m in sorted(agg, key=lambda k: (k != "ALL", k)):
        c, k = agg[m], n[m]
        cells = []
        for a, b, ph in PH:
            cells.append(f"{ph}: trade {c[(ph, 'trade')] / k:4.1f} ({c[(ph, 'trade', 'len us')] / k:4.1f}/"
                         f"{c[(ph, 'trade', 'len them')] / k:4.1f})  FRIENDLY us {c[(ph, 'friendly us')] / k:4.1f} "
                         f"({c[(ph, 'friendly us', 'len')] / k:4.1f})  friendly them {c[(ph, 'friendly them')] / k:4.1f}")
        print(f"{m:18s} {k:3d} games | " + " | ".join(cells))


if __name__ == "__main__":
    main()
