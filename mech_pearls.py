"""The life of every pearl in games against strong teams: when and where it appears, how far each side's nearest
dragon was at that moment (walking distance: kelp respected, the map wraps, portals followed), who eats it, how fast,
and how many dragons of the eater's team were closing in on it (duplicate chasing).

Pearls dropped by deaths are kept apart from pearls that spawn (the engine emits a death's drops right after it).

  python mech_pearls.py BATTLE [BATTLE ...]      (battles under our_replays/, we are the side in index.json)
"""
import collections
import json
import multiprocessing as mp
import os
import sys
from collections import deque

from mapdata_build import decode_text, portal_exit
from replay_state import events, turns

DX = (0, 1, 0, -1)
DY = (-1, 0, 1, 0)


def dist_field(md, src):
    W, H = md["W"], md["H"]
    kelp, portal = md["kelp"], md["portal"]
    dist = {src: 0}
    q = deque([src])
    while q:
        c = q.popleft()
        for d in range(4):
            if (c, d) in kelp:
                continue
            if (c, d) in portal:
                n = portal_exit(md, c, d)
                if n is None:
                    continue
            else:
                n = ((c // W + DY[d]) % H) * W + (c % W + DX[d]) % W
            if n not in dist:
                dist[n] = dist[c] + 1
                q.append(n)
    return dist


def one(job):
    path, us = job
    them = "B" if us == "A" else "A"
    map_text, _, _, evs = events(path)
    md = decode_text(map_text)
    W = md["W"]
    # heads of every dragon at each round (start of its turn) and each turn's owner
    heads = collections.defaultdict(dict)          # round -> did -> (team, cell)
    team_of = {}
    for t in turns(path, render_text=False):
        heads[t.round][t.did] = (t.team, t.head)
        team_of[t.did] = t.team
    pearls = {}                                    # cell -> dict (spawn round, kind, nearest distances)
    out = []
    rnd, last_actor, after_death = -1, None, False
    for ev in evs:
        k = ev[0]
        if k == "round":
            rnd = ev[1] if ev[1] is not None else rnd + 1
            last_actor, after_death = None, False
        elif k == "action":
            last_actor, after_death = ev[1], False
        elif k == "death":
            after_death = True
        elif k == "tile":
            c = ev[1][1] * W + ev[1][0]
            if ev[2]:                               # a pearl appears
                kind = "drop" if after_death else "spawn"
                rec = {"round": rnd, "kind": kind, "cell": c}
                if kind == "spawn" and rnd >= 0:
                    df = dist_field(md, c)
                    hs = heads.get(rnd) or heads.get(rnd - 1) or {}
                    for side in (us, them):
                        ds = sorted(df.get(cell, 999) for did, (tm, cell) in hs.items() if tm == side)
                        rec["d_" + ("us" if side == us else "them")] = ds[0] if ds else 999
                        rec["n3_" + ("us" if side == us else "them")] = sum(1 for x in ds if x <= 3)
                        rec["n_" + ("us" if side == us else "them")] = len(ds)
                pearls[c] = rec
            else:                                   # a pearl disappears: eaten by the dragon that just acted
                rec = pearls.pop(c, None)
                if rec is None:
                    continue
                eater = team_of.get(last_actor) if last_actor is not None else None
                rec["eaten_by"] = "us" if eater == us else ("them" if eater == them else "none")
                rec["after"] = rnd - rec["round"]
                out.append(rec)
    return out


def opening(sp):
    """Per 25 rounds of the first 150: spawns each side was nearest to, per dragon, and what it ate of them."""
    print("  opening, per 25 rounds (spawned pearls):  nearer-us / nearer-them   dragons us/them   "
          "nearer-per-dragon us/them   within-2-steps us/them")
    for b in range(6):
        g = [p for p in sp if b * 25 <= p["round"] < (b + 1) * 25]
        if not g:
            continue
        nu = sum(1 for p in g if p["d_us"] < p["d_them"])
        nt = sum(1 for p in g if p["d_us"] > p["d_them"])
        du = sum(p["n_us"] for p in g) / len(g)
        dt = sum(p["n_them"] for p in g) / len(g)
        w2u = sum(1 for p in g if p["d_us"] <= 2) / len(g)
        w2t = sum(1 for p in g if p["d_them"] <= 2) / len(g)
        print(f"    rounds {b * 25:3d}-{b * 25 + 24:3d}: {nu:6d} / {nt:6d}   {du:5.1f} / {dt:5.1f}   "
              f"{nu / max(1e-9, du):7.0f} / {nt / max(1e-9, dt):7.0f}   {w2u:.1%} / {w2t:.1%}")


def main():
    jobs = []
    for b in sys.argv[1:]:
        idx = json.load(open(os.path.join("our_replays", b, "index.json"), encoding="utf-8"))
        for gid in idx["games"]:
            p = os.path.join("our_replays", b, gid + ".replay")
            if os.path.exists(p):
                jobs.append((p, idx["us"]))
    with mp.Pool(14) as pool:
        res = pool.map(one, jobs)
    allp = [p for g in res for p in g]
    sp = [p for p in allp if p["kind"] == "spawn" and "d_us" in p]
    print(f"{len(jobs)} games: {len(allp)} pearls eaten ({len(sp)} spawned, {len(allp) - len(sp)} dropped by deaths)")
    tot = collections.Counter(p["eaten_by"] for p in allp)
    print("  eaten by:", dict(tot))
    print("  spawned pearls, by who was nearer when it appeared (walking distance):")
    for label, cond in (("we were nearer", lambda p: p["d_us"] < p["d_them"]),
                        ("equal", lambda p: p["d_us"] == p["d_them"]),
                        ("they were nearer", lambda p: p["d_us"] > p["d_them"])):
        g = [p for p in sp if cond(p)]
        if not g:
            continue
        c = collections.Counter(p["eaten_by"] for p in g)
        dus = sum(min(p["d_us"], 50) for p in g) / len(g)
        dth = sum(min(p["d_them"], 50) for p in g) / len(g)
        print(f"    {label:17s} {len(g):6d} pearls  we got {c['us'] / len(g):.1%}  they got {c['them'] / len(g):.1%}"
              f"   mean distance us {dus:.1f} them {dth:.1f}")
    for side in ("us", "them"):
        g = [p for p in sp if p["eaten_by"] == side]
        if g:
            near = sum(1 for p in g if p["d_" + side] <= 3) / len(g)
            steps = sum(p["after"] for p in g) / len(g)
            crowd = sum(p["n3_" + side] for p in g) / len(g)
            print(f"  pearls {side:4s} ate: {len(g):6d}, rounds from spawn to eaten {steps:.1f}, "
                  f"nearest {side} dragon within 3 steps at spawn: {near:.0%}, "
                  f"{side} dragons within 3 steps at spawn (crowding): {crowd:.2f}")
    opening(sp)
    # closeness distribution at spawn: how often does each side have a dragon right next to a pearl as it appears
    for side in ("us", "them"):
        for r in (0, 1, 2):
            f = sum(1 for p in sp if p["d_" + side] <= r) / len(sp)
            print(f"  {side:4s} dragon within {r} step(s) of a pearl the moment it spawns: {f:.1%}")


if __name__ == "__main__":
    main()
