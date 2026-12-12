"""Generate compact per-map data files for the bot (v5+), from the verified decoder.

Output: <bot>/mapdb/<name>.txt with these lines
  K <kelp sides, BOTH sides of every edge: cell*4+dir ...>  (loaded with one C-level set.update)
  P <portal sides: cell*4+dir pid ...>                (both sides listed, as decoded)
  H <64 hottest spawn tiles: cell lo+hi ...>          (precomputed so each new dragon does not sort)
  S <W*H ints: lo+hi of the tile's spawn gap, 0 = never spawns>
  RA <cell> / DA <W*H ints>   team A's feeding rendezvous and every tile's walking distance to it (-1 = none)
  RB <cell> / DB <W*H ints>   the same for team B
  F <W*H ints>                walking distance to the nearest rich spawn tile (food field; -1 = unreachable)
  X <cells>                   traps: dead ends (outside the 2-core: no turning round inside) without a fountain
and prints the size -> names index to paste into the bot.
  python gen_mapdb.py BOTDIR
Rendezvous: in our half (closer to our starting heads than to theirs), open (many tiles within 3 steps) and
near pearls (spawn rate within 5 steps), not far from home. A Python BFS costs ~20M judge points per 32x32 map,
so the bot must not compute these distances itself.
"""
import collections
import os
import sys

from deadends import trap_cells

from mapdata_build import DX, DY, decode

LADDER = ["autarky", "big_empty", "default", "default_small", "devil", "dilemma",
          "queen_of_spades", "schooltime", "stronghold", "trauma", "trophy",
          "portals", "slithery_fight"]          # added to the ladder pool on 2026-09-26 (GET /maps)


def bfs(m, sources, limit=None):
    """Walking distance over the map (kelp and portals block; wrap-around) from any of `sources`."""
    W, H = m["W"], m["H"]
    dist = {s: 0 for s in sources}
    q = collections.deque(sources)
    while q:
        c = q.popleft()
        if limit is not None and dist[c] >= limit:
            continue
        x, y = c % W, c // W
        for d in range(4):
            if (c, d) in m["kelp"] or (c, d) in m["portal"]:
                continue
            n = ((y + DY[d]) % H) * W + (x + DX[d]) % W
            if n not in dist:
                dist[n] = dist[c] + 1
                q.append(n)
    return dist


def rendezvous(m, team):
    W, H = m["W"], m["H"]
    ours = [y * W + x for t, segs in m["dragons"] if t == team for (x, y) in segs[:1]]
    theirs = [y * W + x for t, segs in m["dragons"] if t != team for (x, y) in segs[:1]]
    du, dt = bfs(m, ours), bfs(m, theirs)
    rate = {c: 2.0 / (lo + hi) for c, (lo, hi) in m["spawn"].items()}
    best, best_s = None, None
    for c in du:
        if c in dt and du[c] >= dt[c]:          # not in our half (unreachable without portals = ours)
            continue
        near3 = bfs(m, [c], 3)
        if len(near3) < 18:                     # a champion must be able to turn and circle there (max 25)
            continue
        near5 = bfs(m, [c], 5)
        s = len(near3) + 10.0 * sum(rate.get(n, 0.0) for n in near5) - 0.2 * du[c]
        if best_s is None or s > best_s:
            best, best_s = c, s
    return best


def food_field(m):
    """Walking distance (walls and portals respected) from every tile to the nearest rich spawn tile (rate at
    least FOOD_FRAC of the map's best). On Trauma the food sits in fountain corridors behind a wall: moving
    'closer as the crow flies' presses dragons against that wall, following this field walks round it."""
    rate = {c: 2.0 / (lo + hi) for c, (lo, hi) in m["spawn"].items()}
    if not rate:
        return [-1] * (m["W"] * m["H"])
    top = max(rate.values())
    # richer tiles count as closer: a source starts at FOOD_PEN * (1 - rate/top) extra steps (Trophy: the (5,30)
    # centre beats the (1,100) handles, which the unweighted field sent our dragons to while the top team ate
    # in the centre)
    src = {c: int(round(FOOD_PEN * (1.0 - r / top))) for c, r in rate.items() if r >= FOOD_FRAC * top}
    dist = bfs_portals(m, src)
    return [dist.get(c, -1) for c in range(m["W"] * m["H"])]


FOOD_FRAC = 0.25
FOOD_PEN = 8


def bfs_portals(m, sources):
    """Walking distance where a portal side is a passage to the tile beyond its partner (the engine's rule).
    `sources` is a list (all start at 0) or a dict source -> starting cost (a bucket-queue Dijkstra)."""
    from mapdata_build import portal_exit
    W, H = m["W"], m["H"]
    start = sources if isinstance(sources, dict) else {s: 0 for s in sources}
    dist = {}
    buckets = collections.defaultdict(list)
    for s, k in start.items():
        buckets[k].append(s)
    k = 0
    top = max(buckets) if buckets else 0
    while k <= top:
        for c in buckets.pop(k, []):
            if c in dist:
                continue
            dist[c] = k
            x, y = c % W, c // W
            for d in range(4):
                if (c, d) in m["kelp"]:
                    continue
                if (c, d) in m["portal"]:
                    n = portal_exit(m, c, d)
                    if n is None:
                        continue
                else:
                    n = ((y + DY[d]) % H) * W + (x + DX[d]) % W
                if n not in dist:
                    buckets[k + 1].append(n)
                    top = max(top, k + 1)
        k += 1
    return dist


def main():
    bot = sys.argv[1]
    out_dir = os.path.join(bot, "mapdb")
    os.makedirs(out_dir, exist_ok=True)
    by_size = collections.defaultdict(list)
    for name in LADDER:
        m = decode(os.path.join("maps", name + ".map"))
        W, H = m["W"], m["H"]
        # canonical side = the one with the smaller (cell, dir) of the pair
        seen, kel = set(), []
        for c, d in sorted(m["kelp"]):
            if (c, d) in seen:
                continue
            x, y = c % W, c // W
            dx, dy = (0, 1, 0, -1)[d], (-1, 0, 1, 0)[d]
            other = (((y + dy) % H) * W + (x + dx) % W, (d + 2) % 4)
            seen.add((c, d))
            seen.add(other)
            kel.append(c * 4 + d)
        por = " ".join(f"{c * 4 + d} {pid}" for (c, d), pid in sorted(m["portal"].items()))
        spawn = [0] * (W * H)
        for c, (lo, hi) in m["spawn"].items():
            spawn[c] = lo + hi
        hot = sorted((s, c) for c, s in enumerate(spawn) if s > 0)[:64]   # smallest lo+hi = spawns most often
        rv = {}
        for team, tag in ((0, "A"), (1, "B")):
            r = rendezvous(m, team)
            dist = bfs(m, [r]) if r is not None else {}
            rv[tag] = (r, [dist.get(c, -1) for c in range(W * H)])
        with open(os.path.join(out_dir, name + ".txt"), "w", encoding="utf-8") as fh:
            both = sorted(c * 4 + d for c, d in m["kelp"])     # BOTH sides: the bot loads with one set.update
            fh.write("K " + " ".join(map(str, both)) + "\n")
            fh.write("P " + por + "\n")
            fh.write("H " + " ".join(f"{c} {s}" for s, c in hot) + "\n")
            fh.write("S " + " ".join(map(str, spawn)) + "\n")
            for tag in "AB":
                r, dl = rv[tag]
                fh.write(f"R{tag} {r if r is not None else -1}\n")
                fh.write(f"D{tag} " + " ".join(map(str, dl)) + "\n")
            fh.write("F " + " ".join(map(str, food_field(m))) + "\n")
            fh.write("X " + " ".join(map(str, sorted(trap_cells(m)))) + "\n")
        by_size[(W, H)].append(name)
        ra, rb = rv["A"][0], rv["B"][0]
        print(f"{name:16s} {W}x{H}  kelp edges {len(kel):4d}  portal sides {len(m['portal']):3d}  "
              f"rendezvous A {(ra % W, ra // W) if ra is not None else None} B {(rb % W, rb // W) if rb is not None else None}  "
              f"file {os.path.getsize(os.path.join(out_dir, name + '.txt')) / 1024:.1f} KB")
    print("MAPS_BY_SIZE =", dict(by_size))


if __name__ == "__main__":
    main()
