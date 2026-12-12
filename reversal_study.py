"""Champion split-reversals in real games. A split-reversal = a dragon splits off a short head piece and the long tail
part (reversed) carries on: split(k) with k >= L - 3. For the side's LONGEST dragon from round FROM on, per side and
map: reversals per game, length given up (the head pieces), and "pendulum" episodes (reversals no more than GAP
rounds apart), plus where the head was at each reversal:
  corridor   a dead-end cell (outside the 2-core)
  room S<L   a cell behind a bridge (single-edge entrance) whose side of the map has fewer cells than the dragon's
             length - a long dragon that walks in can only get out by reversing
  open       anything else (a split-reversal forced by bodies)
Maps are read from each replay (the ladder maps differ from maps/).

  python reversal_study.py [--from 250] [--gap 12] DIR [DIR ...]      (our_replays/<battle> or top_collect dirs)
"""
import argparse
import collections
import multiprocessing as mp
import statistics as st

from deadends import dead_ends
from mapdata_build import decode_text
from replay_state import events, turns
from top_econ import jobs_for


def room_sizes(m):
    """cell -> number of cells on its side of the nearest bridge (the whole map for the main region)."""
    from deadends import neighbours
    N = m["W"] * m["H"]
    nb = {c: set(neighbours(m, c)) for c in range(N)}
    for c in list(nb):
        for n in nb[c]:
            nb[n].add(c)
    nb = {c: sorted(v - {c}) for c, v in nb.items()}
    live = [c for c in range(N) if nb[c]]
    disc, low, bridges, t = {}, {}, set(), 0
    for root in live:
        if root in disc:
            continue
        disc[root] = low[root] = t
        t += 1
        stack = [(root, -1, iter(nb[root]))]
        while stack:
            v, parent, it = stack[-1]
            advanced = False
            for w in it:
                if w == parent:
                    continue
                if w not in disc:
                    disc[w] = low[w] = t
                    t += 1
                    stack.append((w, v, iter(nb[w])))
                    advanced = True
                    break
                low[v] = min(low[v], disc[w])
            if not advanced:
                stack.pop()
                if stack:
                    u = stack[-1][0]
                    low[u] = min(low[u], low[v])
                    if low[v] > disc[u]:
                        bridges.add((u, v))
                        bridges.add((v, u))
    comp = {}
    sizes = []
    for c in live:
        if c in comp:
            continue
        k = len(sizes)
        comp[c] = k
        stack, n = [c], 0
        while stack:
            x = stack.pop()
            n += 1
            for y in nb[x]:
                if y not in comp and (x, y) not in bridges:
                    comp[y] = k
                    stack.append(y)
        sizes.append(n)
    tree = collections.defaultdict(set)
    for (u, v) in bridges:
        tree[comp[u]].add(comp[v])
    root = max(range(len(sizes)), key=lambda k: sizes[k])
    sub = list(sizes)
    order, par = [root], {root: None}
    for k in order:
        for j in tree[k]:
            if j not in par:
                par[j] = k
                order.append(j)
    for k in reversed(order):
        if par[k] is not None:
            sub[par[k]] += sub[k]
    total = sum(sizes)
    return {c: (total if comp[c] == root else sub[comp[c]]) for c in live}


def one(job):
    path, meta, start, gap = job
    mt, _, _, _ = events(path)
    m = decode_text(mt)
    dead = dead_ends(m)
    room = room_sizes(m)
    length = {}
    team = {}
    revs = collections.defaultdict(list)          # side -> [(round, L, kept, where)]
    last_round = 0
    final_long = collections.Counter()
    for t in turns(path, render_text=False):
        team[t.did] = t.team
        length[t.did] = t.length
        last_round = max(last_round, t.round)
        if t.round < start or t.action != "split" or not t.arg:
            continue
        side_long = max((L for d, L in length.items() if team[d] == t.team and d != t.did), default=0)
        if t.length < side_long:
            continue                               # not the side's longest dragon
        k = int(t.arg) if str(t.arg).isdigit() else None
        if k is None or k < t.length - 3:
            continue
        h = t.head
        where = "corridor" if h in dead else ("room S<L" if room.get(h, 10 ** 6) < t.length else "open")
        revs[t.team].append((t.round, t.length, t.length - k, where))
    return {"path": path, "map": m.get("name", meta.get("map")), "meta": meta, "revs": dict(revs),
            "last": last_round}


def episodes(rv, gap):
    out, cur = [], []
    for r in rv:
        if cur and r[0] - cur[-1][0] > gap:
            out.append(cur)
            cur = []
        cur.append(r)
    if cur:
        out.append(cur)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--from", dest="start", type=int, default=250)
    ap.add_argument("--gap", type=int, default=12)
    a = ap.parse_args()
    jobs = [(p, meta, a.start, a.gap) for d in a.dirs for p, meta in jobs_for(d)]
    with mp.Pool(14) as pool:
        res = pool.map(one, jobs)
    per = collections.defaultdict(lambda: collections.defaultdict(list))
    where = collections.defaultdict(collections.Counter)
    for r in res:
        meta = r["meta"]
        us = "A" if meta.get("teamAId") == 939 else ("B" if meta.get("teamBId") == 939 else None)
        mp_name = meta.get("map") or r["map"]
        for side in ("A", "B"):
            who = ("us" if side == us else "them") if us else side
            rv = r["revs"].get(side, [])
            eps = [e for e in episodes(rv, a.gap) if len(e) >= 3]
            per[mp_name][who].append((len(rv), sum(x[2] for x in rv), sum(e[-1][0] - e[0][0] for e in eps),
                                      max((e[-1][0] - e[0][0] for e in eps), default=0)))
            for x in rv:
                where[who][x[3]] += 1
    print(f"{len(res)} games, rounds {a.start}+: split-reversals of the side's longest dragon, per game "
          f"(pendulum = 3+ reversals no more than {a.gap} rounds apart)")
    print(f"  {'map':18s} {'side':5s} {'games':>5s} {'revs':>6s} {'len lost':>8s} {'pendulum rounds':>15s} "
          f"{'games w/ 30+ rd pendulum':>24s}")
    for mp_name in sorted(per):
        for who in sorted(per[mp_name]):
            xs = per[mp_name][who]
            n = len(xs)
            print(f"  {mp_name[:18]:18s} {who:5s} {n:5d} {st.mean(x[0] for x in xs):6.1f} {st.mean(x[1] for x in xs):8.1f} "
                  f"{st.mean(x[2] for x in xs):15.1f} {sum(1 for x in xs if x[3] >= 30):14d} of {n}")
    for who in sorted(where):
        tot = sum(where[who].values())
        print(f"  where {who}'s champion reversed: " + ", ".join(f"{k} {v / tot:.0%}" for k, v in where[who].most_common())
              + f"  (n={tot})")


if __name__ == "__main__":
    main()
