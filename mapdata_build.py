"""Decode .map files into the bot's own representation, and verify it against what the engine really shows dragons.

Map-file edges (docs, Map Files): rows of horizontal edges (a tile row's NORTH side) alternate with rows of
vertical edges (a tile row's WEST side); each row is W+1 long; index = row * (W+1) + x, rows 0..2H.
  row 2y   -> north side of tile (x, y)     == south side of tile (x, y-1)
  row 2y+1 -> west side of tile (x, y)      == east side of tile (x-1, y)
Wrap: y == H means row 0's north side, x == W means column 0's west side.
Our representation (bot): cell = y*W + x ; dir 0 N, 1 E, 2 S, 3 W ; an edge is stored from both sides.
"""
import os
import sys

DX = (0, 1, 0, -1)
DY = (-1, 0, 1, 0)
OPP = (2, 3, 0, 1)


def decode(path):
    with open(path, encoding="utf-8") as fh:
        return decode_text(fh.read(), os.path.basename(path)[:-4])


def decode_text(text, name="?"):
    W = H = None
    tiles, edges, dragons = [], [], []
    for line in text.splitlines():
        p = line.split()
        if not p:
            continue
        if p[0] == "MAP":
            W, H = int(p[1]), int(p[2])
        elif p[0] == "TILE":
            tiles.append((int(p[1]), int(p[2]), int(p[3]), int(p[4])))
        elif p[0] == "EDGE":
            edges.append((int(p[1]), int(p[2]), int(p[3])))
        elif p[0] == "DRAGON":
            team, n = int(p[1]), int(p[2])
            xy = list(map(int, p[3:3 + 2 * n]))
            dragons.append((team, [(xy[2 * i], xy[2 * i + 1]) for i in range(n)]))

    def cell(x, y):
        return (y % H) * W + (x % W)

    kelp, portal = set(), {}
    for idx, kind, pid in edges:
        if kind == 0:
            continue
        row, x = divmod(idx, W + 1)
        y, vertical = divmod(row, 2)
        if not vertical:                                # north side of (x, y)
            if x >= W:
                continue
            a, da = cell(x, y), 0
        else:                                           # west side of (x, y)
            if y >= H:
                continue
            a, da = cell(x, y), 3
        ax, ay = a % W, a // W
        b = cell(ax + DX[da], ay + DY[da])
        pair = ((a, da), (b, OPP[da]))
        if kind == 1:
            kelp.update(pair)
        elif kind == 2:
            for side in pair:
                portal[side] = pid
    spawn = {cell(x, y): (lo, hi) for x, y, lo, hi in tiles if hi > 0}
    return {"name": name, "W": W, "H": H, "kelp": kelp, "portal": portal, "spawn": spawn, "dragons": dragons}


def portal_exit(m, c, d):
    """Tile reached by stepping from cell c in direction d through the portal on that side: out of the partner
    edge (same id, same orientation), continuing in direction d."""
    pid = m["portal"][(c, d)]
    for (c2, d2), p2 in m["portal"].items():
        if p2 == pid and d2 == d and c2 != c:
            x, y = c2 % m["W"], c2 // m["W"]
            return ((y + DY[d]) % m["H"]) * m["W"] + (x + DX[d]) % m["W"]
    return None


def window_edges(inp, W, H):
    """Parse one engine round block the way the bot does -> set of kelp (cell,dir) and portal (cell,dir)->id."""
    lines = [l for l in inp.splitlines() if l.strip()]
    i = 0
    assert lines[i].startswith("ROUND"), lines[:3]
    i += 4                                              # ROUND, DIR, LENGTH, UNIT_COUNT
    assert lines[i].startswith("NUM_MSGS"), lines[i]
    i += 1 + int(lines[i].split()[1])                   # NUM_MSGS k, then k values
    if lines[i].startswith("ECHOES"):                   # only once the bot has asked for protocol 3
        i += 1
    tile = lines[i:i + 49]
    i += 49
    nb = int(lines[i].split()[1])
    i += 1 + nb
    el = lines[i:i + 15]
    cells = []
    for t in tile:
        x, y, _, _ = t.split()
        cells.append(int(y) * W + int(x))
    hz = " ".join(el[:8]).split()
    vt = " ".join(el[8:]).split()
    kelp, portal, seen = set(), {}, set()
    for k in range(49):
        r, c = divmod(k, 7)
        cc = cells[k]
        es = (hz[r * 7 + c], vt[r * 8 + c + 1], hz[(r + 1) * 7 + c], vt[r * 8 + c])
        for d in range(4):
            seen.add((cc, d))
            if es[d] == "w":
                kelp.add((cc, d))
            elif es[d] != ".":
                portal[(cc, d)] = int(es[d])
    return kelp, portal, seen


if __name__ == "__main__":
    for f in sys.argv[1:]:
        m = decode(f)
        print(m["name"], m["W"], m["H"], "kelp sides", len(m["kelp"]), "portal sides", len(m["portal"]),
              "spawn tiles", len(m["spawn"]), "dragons", len(m["dragons"]))
