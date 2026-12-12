"""Region assignment data: the map's pearl production clustered into K zones, written into a bot's mapdb as
  ZA c1 w1 c2 w2 ...     zone centres (cells) and integer weights for team A (production, mildly preferring zones
  ZB ...                 near the team's starting heads - walking distance), the same for team B
Why: top teams' dragons together SEE 17-30% more of the map's production than ours (ladder, 120 games) - pearls
nobody passes sit on their tile and every later spawn attempt there fails (2/3 of all attempts). Local repulsion did
not raise our coverage (53-56% whatever its weight); spreading the team over the productive zones should.

  python zones.py BOTDIR          (appends/replaces the ZA/ZB lines of BOTDIR/mapdb/*.txt)
"""
import math
import os
import random
import sys

from gen_mapdb import bfs_portals as bfs
from mapdata_build import decode


def rates_of(m):
    W, H = m["W"], m["H"]
    return {c: 2.0 / (lo + hi) for c, (lo, hi) in m["spawn"].items() if lo + hi > 0}


def torus_d2(a, b, W, H):
    dx = abs(a % W - b % W)
    dy = abs(a // W - b // W)
    dx, dy = min(dx, W - dx), min(dy, H - dy)
    return dx * dx + dy * dy


def kmeans(rates, W, H, k, iters=30, seed=1):
    cells = list(rates)
    rng = random.Random(seed)
    # k-means++ style start, weighted by production
    centres = [max(cells, key=lambda c: rates[c])]
    while len(centres) < k:
        d = [min(torus_d2(c, z, W, H) for z in centres) * rates[c] for c in cells]
        tot = sum(d)
        if tot <= 0:
            break
        r = rng.random() * tot
        for c, w in zip(cells, d):
            r -= w
            if r <= 0:
                centres.append(c)
                break
    for _ in range(iters):
        groups = {z: [] for z in centres}
        for c in cells:
            groups[min(centres, key=lambda z: torus_d2(c, z, W, H))].append(c)
        new = []
        for z, g in groups.items():
            if not g:
                continue
            # the production-weighted medoid: the member minimising weighted distance to the others (on the torus)
            best = min(g, key=lambda c: sum(rates[o] * torus_d2(c, o, W, H) for o in g))
            new.append(best)
        if set(new) == set(centres):
            break
        centres = new
    groups = {z: [] for z in centres}
    for c in cells:
        groups[min(centres, key=lambda z: torus_d2(c, z, W, H))].append(c)
    return [(z, sum(rates[c] for c in g)) for z, g in groups.items() if g]


def main():
    bot = sys.argv[1]
    d = os.path.join(bot, "mapdb")
    for f in sorted(os.listdir(d)):
        name = f[:-4]
        src = os.path.join("maps", name + ".map")
        if not os.path.exists(src):
            continue
        m = decode(src)
        W, H = m["W"], m["H"]
        rates = rates_of(m)
        if not rates:
            continue
        k = 8 if W * H <= 600 else (12 if W * H <= 1300 else 16)
        lines = []
        nz = []
        for tag, team in (("ZA", 0), ("ZB", 1)):
            # only what this team can walk to (portals followed): Portals splits the map in two halves
            starts = [segs[0][1] * W + segs[0][0] for t, segs in m["dragons"] if t == team]
            dist = bfs(m, starts)
            reach = {c: r for c, r in rates.items() if c in dist}
            zones = kmeans(reach, W, H, min(k, len(reach))) if reach else []
            nz.append(len(zones))
            lam = (W + H) / 2.0
            ws = [(z, max(1, int(1000 * prod * math.exp(-dist[z] / lam)))) for z, prod in zones]
            lines.append(tag + " " + " ".join(f"{z} {w}" for z, w in ws))
        path = os.path.join(d, f)
        old = [l for l in open(path, encoding="utf-8").read().splitlines() if not l.startswith(("ZA ", "ZB "))]
        open(path, "w", encoding="utf-8", newline="\n").write("\n".join(old + lines) + "\n")
        print(f"{name:16s} {W}x{H}: zones A {nz[0]} B {nz[1]}, production {sum(rates.values()):.3f}/round  "
              f"A weights {lines[0][3:60]}...")


if __name__ == "__main__":
    main()
