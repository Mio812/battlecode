"""Dead-end cells of a map: everything outside the 2-core of the walkable grid (walls = kelp; portals count as
passages to their partner). A dragon can never turn round inside them (reversing = moving into its own neck), so a
dragon too short to split (L < 4) that walks in is lost; longer ones can only escape by a split-reversal.
  python deadends.py MAP [MAP ...]      prints how many cells are dead ends and draws them."""
import collections
import sys

from mapdata_build import DX, DY, decode, portal_exit


def neighbours(m, c):
    W, H = m["W"], m["H"]
    x, y = c % W, c // W
    out = []
    for d in range(4):
        if (c, d) in m["kelp"]:
            continue
        if (c, d) in m["portal"]:
            n = portal_exit(m, c, d)
            if n is not None:
                out.append(n)
            continue
        out.append(((y + DY[d]) % H) * W + (x + DX[d]) % W)
    return out


def dead_ends(m):
    W, H = m["W"], m["H"]
    nbrs = {c: set(neighbours(m, c)) for c in range(W * H)}
    for c in list(nbrs):                      # make the relation symmetric (portal exits can be one-way looking)
        for n in nbrs[c]:
            nbrs[n].add(c)
    deg = {c: len(v) for c, v in nbrs.items()}
    q = collections.deque(c for c, k in deg.items() if k <= 1)
    dead = set()
    while q:
        c = q.popleft()
        if c in dead:
            continue
        dead.add(c)
        for n in nbrs[c]:
            if n not in dead:
                deg[n] -= 1
                if deg[n] <= 1:
                    q.append(n)
    return dead


def trap_cells(m, rich=0.5):
    """Dead ends a dragon should not enter: dead-end branches WITHOUT a rich spawn tile. A branch holding a fountain
    (spawn rate >= rich pearls/round, e.g. Autarky's and Dilemma's corridors) is worth entering and leaving by a
    split-reversal - the top teams farm exactly those."""
    dead = dead_ends(m)
    W, H = m["W"], m["H"]
    rate = {c: 2.0 / (lo + hi) for c, (lo, hi) in m["spawn"].items()}
    comp, out = {}, set()
    for c in dead:
        if c in comp:
            continue
        stack, members = [c], []
        comp[c] = True
        while stack:
            x = stack.pop()
            members.append(x)
            for n in neighbours(m, x):
                if n in dead and n not in comp:
                    comp[n] = True
                    stack.append(n)
        if max(rate.get(x, 0.0) for x in members) < rich:
            out.update(members)
    return out


if __name__ == "__main__":
    for name in sys.argv[1:]:
        m = decode(f"maps/{name}.map")
        dead = dead_ends(m)
        print(f"{name}: {len(dead)} dead-end cells of {m['W'] * m['H']}, {len(trap_cells(m))} of them traps")
