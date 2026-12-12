"""Situation features of one round block (what a dragon could see), for reading intent out of decisions.

All distances are inside the 7x7 window, walls and bodies respected, bodies treated as static (a snapshot).
"""
from collections import deque

LET = "NESW"
DX = (0, 1, 0, -1)
DY = (-1, 0, 1, 0)
OPP = (2, 3, 0, 1)


def parse_block(text, W, H):
    L_ = text.split("\n")
    rnd = int(L_[0].split()[1])
    facing = "NESW".index(L_[1].split()[1])
    length = int(L_[2].split()[1])
    units = int(L_[3].split()[1])
    nm = int(L_[4].split()[1])
    i = 5 + nm
    echoes = None
    if L_[i].startswith("ECHOES"):
        echoes = list(map(int, L_[i].split()[1:]))
        i += 1
    win, pearls, ptime = [], set(), {}
    for k in range(49):
        x, y, hp, pt = L_[i + k].split()
        c = int(y) * W + int(x)
        win.append(c)
        if hp == "1":
            pearls.add(c)
        ptime[c] = int(pt)
    i += 49
    nb = int(L_[i].split()[1])
    occ = {}
    for line in L_[i + 1:i + 1 + nb]:
        t, did, x, y, f, ih = line.split()
        occ[int(y) * W + int(x)] = (t, int(did), "NESW".index(f), ih == "1")
    i += 1 + nb
    el = L_[i:i + 15]
    hz = " ".join(el[:8]).split()
    vt = " ".join(el[8:]).split()
    wall, portal = set(), set()
    for k in range(49):
        r, cc = divmod(k, 7)
        c = win[k]
        es = (hz[r * 7 + cc], vt[r * 8 + cc + 1], hz[(r + 1) * 7 + cc], vt[r * 8 + cc])
        for d in range(4):
            if es[d] == "w":
                wall.add(c * 4 + d)
            elif es[d] != ".":
                portal.add(c * 4 + d)
    return {"round": rnd, "facing": facing, "L": length, "units": units, "msgs": nm, "echoes": echoes,
            "win": win, "inwin": set(win), "pearls": pearls, "ptime": ptime, "occ": occ, "wall": wall,
            "portal": portal, "head": win[24], "W": W, "H": H}


def nbr(c, d, W, H):
    x, y = c % W, c // W
    return ((y + DY[d]) % H) * W + (x + DX[d]) % W


def tdist(a, b, W, H):
    ax, ay, bx, by = a % W, a // W, b % W, b // W
    dx, dy = abs(ax - bx), abs(ay - by)
    return min(dx, W - dx) + min(dy, H - dy)


def bfs(o, start, blocked):
    """Distances from start inside the window (walls, portals and `blocked` cells stop it)."""
    W, H = o["W"], o["H"]
    dist = {start: 0}
    q = deque([start])
    while q:
        c = q.popleft()
        for d in range(4):
            if c * 4 + d in o["wall"] or c * 4 + d in o["portal"]:
                continue
            n = nbr(c, d, W, H)
            if n in dist or n not in o["inwin"] or n in blocked:
                continue
            dist[n] = dist[c] + 1
            q.append(n)
    return dist


def features(o, did, team):
    """Per-direction facts plus situation summary for the dragon `did` of `team`."""
    W, H = o["W"], o["H"]
    head, occ = o["head"], o["occ"]
    enemy_heads = [c for c, v in occ.items() if v[3] and v[0] != team]
    ally_heads = [c for c, v in occ.items() if v[3] and v[0] == team and v[1] != did]
    enemy_len = {}
    for c, v in occ.items():
        if v[0] != team:
            enemy_len[v[1]] = enemy_len.get(v[1], 0) + 1
    blocked = set(occ)
    blocked.discard(head)
    pd = bfs(o, head, blocked)
    pearl_d = min((pd[p] for p in o["pearls"] if p in pd), default=None)
    per_dir = []
    for d in range(4):
        side = head * 4 + d
        n = nbr(head, d, W, H)
        if side in o["wall"]:
            what = "K"
        elif side in o["portal"]:
            what = "P"
        elif n in occ:
            t, oid, _, ih = occ[n]
            what = ("S" if oid == did else ("a" if ih else "A")) if t == team else ("H" if ih else "E")
        else:
            what = "F"
        dn = bfs(o, n, blocked) if what == "F" else {}
        per_dir.append({
            "what": what,
            "pearl": n in o["pearls"],
            "to_pearl": (pearl_d is not None and what == "F" and
                         min((dn[p] for p in o["pearls"] if p in dn), default=99) == pearl_d - 1),
            "area": len(dn),
            "eh_adj": sum(1 for eh in enemy_heads if tdist(eh, n, W, H) == 1) if what == "F" else 0,
            "ah_adj": sum(1 for ah in ally_heads if tdist(ah, n, W, H) == 1) if what == "F" else 0,
            "d_eh": min((tdist(eh, n, W, H) for eh in enemy_heads), default=None),
        })
    return {
        "round": o["round"], "L": o["L"], "units": o["units"], "facing": o["facing"],
        "pearl_d": pearl_d, "n_pearls": len(o["pearls"]),
        "n_eh": len(enemy_heads), "d_eh": min((tdist(eh, head, W, H) for eh in enemy_heads), default=None),
        "n_ah": len(ally_heads), "enemy_vis_len": max(enemy_len.values(), default=0),
        "n_ally_seg": sum(1 for v in occ.values() if v[0] == team and v[1] != did),
        "n_enemy_seg": sum(1 for v in occ.values() if v[0] != team),
        "dirs": per_dir,
    }
