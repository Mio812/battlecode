"""Autopsy of head-on deaths in the opening (rounds <= UPTO) of the war maps: for every dragon killed in a head-on,
rebuild its LAST decision from the exact view it received (7x7 window: bodies, heads, walls) plus every dragon's
true length from the replay, and classify:

  own move    it moved its head into an enemy head itself (a trade it chose; lengths compared)
  unseen      the killer's head was outside its view at that decision (a sprint from beyond 3 tiles)
  avoidable   the killer was in view and it had a non-fatal step outside the sprint reach of every enemy head in view
  cornered    the killer was in view and every non-fatal step was inside some enemy's reach
  friendly    killed by a teammate's move

Reach of an enemy head = free-path distance (inside the view) <= its true length - 1 (a sprint of n steps needs
length > n; one step is always possible).

  python opening_autopsy.py [--maps=default,devil,trophy] [--upto=100] DIR [DIR ...]
"""
import collections
import multiprocessing as mp
import sys

from death_scene import parse
from replay_state import turns
from top_econ import jobs_for

OURS = 939
MAPS = {"default", "devil", "trophy"}
UPTO = 100
DIRS = ((0, -1), (1, 0), (0, 1), (-1, 0))          # N E S W


def _init(maps, upto):
    global MAPS, UPTO
    MAPS, UPTO = maps, upto


def local_occ(x0, y0, bodies, W, H):
    occ = {}
    for tm, did, x, y, f, head in bodies:
        occ[((x - x0) % W, (y - y0) % H)] = (tm, did, head)
    return occ


def edge_blocked(hz, vt, cx, cy, d):
    """wall or portal on side d of window cell (cx, cy)"""
    if d == 0:
        e = hz[cy][cx]
    elif d == 2:
        e = hz[cy + 1][cx]
    elif d == 3:
        e = vt[cy][cx]
    else:
        e = vt[cy][cx + 1]
    return e != "."


def reach_set(start, reach, occ, hz, vt):
    """window cells an enemy head at `start` can put its head on next move: free path of <= reach steps; the last
    step may land on an occupied cell (that is the strike)."""
    out = set()
    frontier = [start]
    seen = {start: 0}
    while frontier:
        nxt = []
        for c in frontier:
            k = seen[c]
            if k >= reach:
                continue
            cx, cy = c
            for d, (dx, dy) in enumerate(DIRS):
                if edge_blocked(hz, vt, cx, cy, d):
                    continue
                n = (cx + dx, cy + dy)
                if not (0 <= n[0] < 7 and 0 <= n[1] < 7) or n in seen:
                    continue
                seen[n] = k + 1
                out.add(n)
                if n not in occ:
                    nxt.append(n)
        frontier = nxt
    return out


def one(job):
    path, meta = job
    if str(meta.get("map", "")).lower() not in MAPS:
        return collections.Counter()
    from replay_state import events
    mt = events(path)[0]
    W, H = int(mt.split()[1]), int(mt.split()[2])
    deaths = []
    last_turn = {}
    length_at = {}
    team_of = {}
    try:
        for t in turns(path, render_text=True, deaths=deaths):
            if t.round > UPTO + 1:
                break
            last_turn[t.did] = t
            length_at[(t.did, t.round)] = t.length
            team_of[t.did] = t.team
    except Exception:
        return collections.Counter()
    out = collections.Counter()
    for rnd, did, team, L, cause, head, cur in deaths:
        if rnd > UPTO or cause != "head-on":
            continue
        who = "us" if meta["team" + team + "Id"] == OURS else "top"
        if cur is not None and cur != did and team_of.get(cur) == team:
            out[(who, "friendly")] += 1
            continue
        t = last_turn.get(did)
        if t is None or t.text is None:
            out[(who, "no view")] += 1
            continue
        try:
            x0, y0, tiles, bodies, hz, vt = parse(t.text)
        except Exception:
            out[(who, "no view")] += 1
            continue
        occ = local_occ(x0, y0, bodies, W, H)
        if cur == did:
            # it moved into a head itself: whose, and how long was it?
            other = [d2 for (r2, d2, tm2, L2, c2, h2, cur2) in deaths if r2 == rnd and cur2 == did and d2 != did]
            ol = length_at.get((other[0], rnd), 0) if other else 0
            tag = "own move: into a longer enemy" if ol > L else ("own move: into a shorter enemy" if ol < L else
                                                                    "own move: into an equal enemy")
            out[(who, tag)] += 1
            continue
        # killed by an enemy's move: was the killer in view at the last decision?
        killer_cell = None
        for (lx, ly), (tm, d2, hd) in occ.items():
            if d2 == cur and hd:
                killer_cell = (lx, ly)
        if killer_cell is None or not (0 <= killer_cell[0] < 7 and 0 <= killer_cell[1] < 7):
            out[(who, "unseen")] += 1
            continue
        # every enemy head in view and its reach (true length - 1, at least one step)
        reach_cells = set()
        for (lx, ly), (tm, d2, hd) in occ.items():
            if hd and tm != team and 0 <= lx < 7 and 0 <= ly < 7:
                el = length_at.get((d2, t.round), length_at.get((d2, t.round - 1), 2))
                reach_cells |= reach_set((lx, ly), max(1, el - 1), occ, hz, vt)
        safe_alt = False
        for d, (dx, dy) in enumerate(DIRS):
            if edge_blocked(hz, vt, 3, 3, d):
                continue
            n = (3 + dx, 3 + dy)
            if n in occ:
                continue
            if n not in reach_cells:
                safe_alt = True
        out[(who, "avoidable" if safe_alt else "cornered")] += 1
    return out


def main():
    global MAPS, UPTO
    args = sys.argv[1:]
    while args and args[0].startswith("--"):
        a = args.pop(0)
        if a.startswith("--maps="):
            MAPS = set(x.strip().lower() for x in a[7:].split(","))
        elif a.startswith("--upto="):
            UPTO = int(a[7:])
    jobs = [j for d in args for j in jobs_for(d)]
    with mp.Pool(14, initializer=_init, initargs=(MAPS, UPTO)) as pool:
        tot = sum(pool.map(one, jobs, chunksize=2), collections.Counter())
    games = collections.Counter()
    for p, m in jobs:
        if str(m.get("map", "")).lower() in MAPS:
            games["all"] += 1
    print(f"head-on deaths in rounds <= {UPTO} on {sorted(MAPS)} ({games['all']} games)")
    for who in ("top", "us"):
        n = sum(v for k, v in tot.items() if k[0] == who) or 1
        print(f"  {who}: {n} deaths")
        for k, v in sorted(((k[1], v) for k, v in tot.items() if k[0] == who), key=lambda kv: -kv[1]):
            print(f"      {k:32s} {v:5d}  {v / n:5.1%}")


if __name__ == "__main__":
    main()
