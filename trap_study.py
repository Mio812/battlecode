"""Do long dragons walk into places they cannot turn round in? A POCKET is a set of cells cut off from the rest of the
map by a single cell (an articulation vertex of the walkable grid; portals count as passages). A dragon of length L
whose head enters a pocket of fewer than L-1 cells cannot get its head back out through the cut cell (its own neck
is there until the tail has passed), so it can only leave by a split-reversal (or die). Dead-end corridors are the
1-wide special case; the comb niches of Slithery Fight are 2-3 cell pockets that the old dead-end test missed.

For the side's LONGEST dragon (L >= MINL) from round FROM on, per map and side: trap entries per game (a move from
outside into a pocket smaller than L-1), what followed each entry (split-reversal / death / got out), pearls eaten
inside, and the share of the longest dragon's split-reversals that happened with the head in such a pocket.

  python trap_study.py [--from 250] [--minl 10] DIR [DIR ...]
"""
import argparse
import collections
import functools
import multiprocessing as mp

from deadends import neighbours
from mapdata_build import decode_text
from replay_state import events, turns
from top_econ import jobs_for


def pocket_sizes(m):
    """cell -> size of the smallest pocket containing it (cells cut off by one articulation vertex); absent = none."""
    N = m["W"] * m["H"]
    nb = {c: set(neighbours(m, c)) for c in range(N)}
    for c in list(nb):
        for n in nb[c]:
            nb[n].add(c)
    nb = {c: sorted(v - {c}) for c, v in nb.items()}
    live = [c for c in range(N) if nb[c]]
    disc, low, arts, t = {}, {}, set(), 0
    for root in live:
        if root in disc:
            continue
        disc[root] = low[root] = t
        t += 1
        children = 0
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
                    if v == root:
                        children += 1
                    stack.append((w, v, iter(nb[w])))
                    advanced = True
                    break
                low[v] = min(low[v], disc[w])
            if not advanced:
                stack.pop()
                if stack:
                    u = stack[-1][0]
                    low[u] = min(low[u], low[v])
                    if u != root and low[v] >= disc[u]:
                        arts.add(u)
        if children > 1:
            arts.add(root)
    pocket = {}
    for a in arts:
        seen = {a}
        comps = []
        for s in nb[a]:
            if s in seen:
                continue
            comp, stack = [], [s]
            seen.add(s)
            while stack:
                x = stack.pop()
                comp.append(x)
                for y in nb[x]:
                    if y not in seen:
                        seen.add(y)
                        stack.append(y)
            comps.append(comp)
        if len(comps) < 2:
            continue
        comps.sort(key=len)
        for comp in comps[:-1]:                   # everything but the main part behind this cut cell
            k = len(comp)
            for c in comp:
                if k < pocket.get(c, 10 ** 9):
                    pocket[c] = k
    return pocket


@functools.lru_cache(maxsize=32)
def pockets_for(map_text):
    return pocket_sizes(decode_text(map_text))


def one(job):
    path, meta, start, minl = job
    mt, _, _, _ = events(path)
    pocket = pockets_for(mt)
    team, length, head = {}, {}, {}
    inside = {}                                   # did -> dict(entry round, length, ate, pocket size)
    out = collections.defaultdict(lambda: collections.Counter())
    revs = collections.defaultdict(lambda: collections.Counter())
    deaths = []
    nd = 0
    inpk = collections.Counter()                  # side -> rounds its longest dragon's head sat in a too-small pocket
    lng = collections.defaultdict(dict)           # side -> {400: L, 499: L}
    for t in turns(path, render_text=False, deaths=deaths):
        while nd < len(deaths):                   # a death since the last turn: close open trap visits
            rnd, did, tm, L, cause, hd, cur = deaths[nd]
            nd += 1
            if did in inside:
                out[tm]["died inside"] += 1
                inside.pop(did)
        team[t.did] = t.team
        prev_head = head.get(t.did)
        head[t.did] = t.head
        length[t.did] = t.length
        v = inside.get(t.did)
        if v is not None:
            if pocket.get(t.head, 10 ** 9) >= v["L"] - 1:
                out[t.team]["walked out"] += 1
                out[t.team]["ate inside"] += v["ate"]
                inside.pop(t.did)
                v = None
        if t.round < start:
            continue
        longest = t.length >= max((L for d, L in length.items() if team[d] == t.team and d != t.did), default=0)
        if longest:
            if t.round in (400, 499):
                lng[t.team][t.round] = max(lng[t.team].get(t.round, 0), t.length)
            if t.length >= minl and pocket.get(t.head, 10 ** 9) < t.length - 1:
                inpk[t.team] += 1
        if v is not None:
            v["ate"] += t.ate
            if t.action == "split":
                out[t.team]["reversed"] += 1
                out[t.team]["ate inside"] += v["ate"]
                inside.pop(t.did)
        if t.action == "split" and str(t.arg).isdigit() and int(t.arg) >= t.length - 3 and longest \
                and t.length >= minl:
            revs[t.team]["in pocket" if pocket.get(t.head, 10 ** 9) < t.length - 1 else "elsewhere"] += 1
        if t.action == "move" and longest and t.length >= minl and t.did not in inside:
            pass
        # entry detection: this turn's head is inside a pocket too small, last turn's was not
        if longest and t.length >= minl and t.did not in inside and prev_head is not None:
            if pocket.get(t.head, 10 ** 9) < t.length - 1 <= pocket.get(prev_head, 10 ** 9) - 0:
                inside[t.did] = {"L": t.length, "ate": t.ate, "round": t.round}
                out[t.team]["entries"] += 1
    return {"meta": meta, "out": {k: dict(v) for k, v in out.items()}, "revs": {k: dict(v) for k, v in revs.items()},
            "inpk": dict(inpk), "lng": {k: dict(v) for k, v in lng.items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--from", dest="start", type=int, default=250)
    ap.add_argument("--minl", type=int, default=10)
    ap.add_argument("--by-team", action="store_true", help="group sides by team name (and show win rates)")
    ap.add_argument("--map", default=None)
    ap.add_argument("--min", type=int, default=8)
    a = ap.parse_args()
    jobs = [(p, meta, a.start, a.minl) for d in a.dirs for p, meta in jobs_for(d)
            if a.map is None or meta.get("map") == a.map]
    with mp.Pool(14) as pool:
        res = pool.map(one, jobs, chunksize=2)
    if a.by_team:
        by = collections.defaultdict(list)
        sides = []
        for r in res:
            meta = r["meta"]
            for side in "AB":
                name = "Z-A" if meta.get("team" + side + "Id") == 939 else meta.get("team" + side)
                rv = r["revs"].get(side, {})
                row = {"won": (meta.get("winner") or "").upper() == side, "map": meta.get("map"),
                       "entries": r["out"].get(side, {}).get("entries", 0), "rev_in": rv.get("in pocket", 0),
                       "rev_all": rv.get("in pocket", 0) + rv.get("elsewhere", 0), "inpk": r["inpk"].get(side, 0),
                       "c400": r["lng"].get(side, {}).get(400), "c499": r["lng"].get(side, {}).get(499)}
                by[(meta.get("map"), name)].append(row)
                sides.append(row)
        for mp_name in sorted({k[0] for k in by}):
            ss = [x for x in sides if x["map"] == mp_name and x["c499"] is not None]
            print(f"\n{mp_name}: {len(ss)} sides that reached round 499 (rounds {a.start}+, longest dragon L >= {a.minl})")
            for lo, hi in ((0, 1), (1, 5), (5, 15), (15, 999)):
                sel = [x for x in ss if lo <= x["rev_in"] < hi]
                if sel:
                    g = [x["c499"] - x["c400"] for x in sel if x["c400"] is not None]
                    print(f"  split-reversals in a too-small pocket [{lo},{hi}): {len(sel)} sides win "
                          f"{sum(x['won'] for x in sel) / len(sel):.0%}, champion growth 400-499 median "
                          f"{sorted(g)[len(g) // 2] if g else float('nan')}")
            rows = []
            for (m, name), xs in by.items():
                if m != mp_name or len(xs) < a.min:
                    continue
                k = len(xs)
                g = [x["c499"] - x["c400"] for x in xs if x["c400"] is not None and x["c499"] is not None]
                rows.append((sum(x["won"] for x in xs) / k, name, k, sum(x["entries"] for x in xs) / k,
                             sum(x["rev_in"] for x in xs) / k, sum(x["rev_all"] for x in xs) / k,
                             sum(x["inpk"] for x in xs) / k, sorted(g)[len(g) // 2] if g else float("nan")))
            print(f"  {'team':22s} {'n':>3s} {'win':>4s} | {'pocket entries':>14s} {'rev in pocket':>13s} {'rev all':>7s} "
                  f"{'rounds in pocket':>16s} | growth 400-499")
            for w, name, k, e, ri, ra, ip, g in sorted(rows, key=lambda x: -x[0]):
                print(f"  {str(name)[:22]:22s} {k:3d} {w:4.0%} | {e:14.1f} {ri:13.1f} {ra:7.1f} {ip:16.1f} | {g:6}")
        return
    agg = collections.defaultdict(lambda: collections.defaultdict(collections.Counter))
    n = collections.defaultdict(collections.Counter)
    for r in res:
        meta = r["meta"]
        us = "A" if meta.get("teamAId") == 939 else ("B" if meta.get("teamBId") == 939 else None)
        mp_name = meta.get("map")
        for side in "AB":
            who = ("us" if side == us else "them") if us else side
            n[mp_name][who] += 1
            for k, v in r["out"].get(side, {}).items():
                agg[mp_name][who][k] += v
            for k, v in r["revs"].get(side, {}).items():
                agg[mp_name][who]["rev " + k] += v
    print(f"{len(res)} games, rounds {a.start}+, the side's longest dragon with L >= {a.minl}: per game")
    print(f"  {'map':18s} {'side':5s} {'entries':>7s} {'->reversed':>10s} {'->died':>7s} {'->out':>6s} "
          f"{'ate inside':>10s} {'reversals in pocket / all':>26s}")
    tot = collections.defaultdict(collections.Counter)
    for mp_name in sorted(agg):
        for who in sorted(agg[mp_name]):
            c, k = agg[mp_name][who], n[mp_name][who]
            for key, v in c.items():
                tot[who][key] += v
            tot[who]["games"] += k
            ra, rb = c["rev in pocket"], c["rev in pocket"] + c["rev elsewhere"]
            print(f"  {mp_name[:18]:18s} {who:5s} {c['entries'] / k:7.1f} {c['reversed'] / k:10.1f} "
                  f"{c['died inside'] / k:7.2f} {c['walked out'] / k:6.1f} {c['ate inside'] / k:10.1f} "
                  f"{ra / k:12.1f} / {rb / k:5.1f}")
    for who in sorted(tot):
        c, k = tot[who], tot[who]["games"]
        print(f"  ALL {who:5s}: entries {c['entries'] / k:.1f}, reversed {c['reversed'] / k:.1f}, died {c['died inside'] / k:.2f},"
              f" out {c['walked out'] / k:.1f}, ate inside {c['ate inside'] / k:.1f}; reversals in a pocket "
              f"{c['rev in pocket'] / k:.1f} of {(c['rev in pocket'] + c['rev elsewhere']) / k:.1f}")


if __name__ == "__main__":
    main()
