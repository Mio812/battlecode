"""Where do the TRAPPED deaths (no free neighbour) come from? Each trapped death of a side in real games, in order of
precedence:
  newborn         its first turn after a split (born boxed in)
  reversal head   it had just split off the rest of its body (k >= L-3): the stuck head piece of a split-reversal
  pocket/dead end its head was in a pocket (cut off by one cell) or a dead-end branch
  open            boxed in by bodies (or walls) in the open
with length lost; ours next to the opponents', per map, per game.

  python trapped_kinds.py [--team=Z-A] DIR [DIR ...]
"""
import collections
import functools
import multiprocessing as mp
import sys

from deadends import dead_ends
from mapdata_build import DX, DY, decode_text, portal_exit
from replay_state import events, turns
from top_econ import jobs_for
from trap_study import pocket_sizes


@functools.lru_cache(maxsize=16)
def geo(mt):
    md = decode_text(mt)
    return md, pocket_sizes(md), dead_ends(md)


def one(job):
    path, meta, want = job
    us = next((s for s in "AB" if meta.get("team" + s) == want or
               (want == "Z-A" and meta.get("team" + s + "Id") == 939)), None)
    if us is None:
        return None
    try:
        mt, _, _, _ = events(path)
        md, pk, dead = geo(mt)
        W, H = md["W"], md["H"]
        last = {}                                   # did -> (action, arg, length) of its previous turn
        out = {"us": collections.Counter(), "them": collections.Counter()}
        for t in turns(path, render_text=True):
            prev = last.get(t.did)
            last[t.did] = (t.action, t.arg, t.length)
            if t.outcome in ("alive", "no valid action") or t.action == "suicide":
                continue
            lines = t.text.split("\n")
            i = next(k for k, l in enumerate(lines) if l.startswith("DRAGON_BODIES"))
            n = int(lines[i].split()[1])
            occ = set()
            for b in lines[i + 1:i + 1 + n]:
                tm, did, x, y, dd, h = b.split()
                occ.add(int(y) * W + int(x))
            free = 0
            for k in range(4):
                if (t.head, k) in md["kelp"]:
                    continue
                nx = portal_exit(md, t.head, k) if (t.head, k) in md["portal"] else \
                    ((t.head // W + DY[k]) % H) * W + (t.head % W + DX[k]) % W
                if nx is not None and nx not in occ:
                    free += 1
            if free:
                continue
            if t.proc_turn == 0 and t.born_round > 0:
                kind = "newborn"
            elif prev and prev[0] == "split" and str(prev[1]).isdigit() and int(prev[1]) >= prev[2] - 3:
                kind = "reversal head"
            elif t.head in pk or t.head in dead:
                kind = "pocket/dead end"
            else:
                kind = "open"
            who = "us" if t.team == us else "them"
            out[who][kind] += 1
            out[who][(kind, "len")] += t.length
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
    agg = collections.defaultdict(lambda: {"us": collections.Counter(), "them": collections.Counter()})
    n = collections.Counter()
    for m, out in res:
        n[m] += 1
        n["ALL"] += 1
        for w in out:
            agg[m][w].update(out[w])
            agg["ALL"][w].update(out[w])
    kinds = ("newborn", "reversal head", "pocket/dead end", "open")
    print("trapped deaths per game by kind: count/length, us | them")
    for m in sorted(agg, key=lambda k: (k != "ALL", k)):
        k = n[m]
        print(f"{m:18s} {k:3d} games  " + "  ".join(
            f"{kind}: {agg[m]['us'][kind] / k:5.1f}/{agg[m]['us'][(kind, 'len')] / k:5.1f} | "
            f"{agg[m]['them'][kind] / k:5.1f}/{agg[m]['them'][(kind, 'len')] / k:5.1f}" for kind in kinds))


if __name__ == "__main__":
    main()
