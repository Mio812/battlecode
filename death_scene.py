"""What exactly did our dragons see on the turn they died? For every death of ours (length >= MINLEN, first 150 rounds)
parse the exact round block the dragon received and classify its four moves: wall / portal / own body / ally head /
ally body / enemy head / enemy body / free. A death with a free move left is a decision error; one without is a trap -
and then: what closed the last exit (a teammate, an enemy, walls)?

  python death_scene.py [--minlen 3] [--cause wall] DIR [DIR ...]      (our_replays/<battle> dirs)
"""
import argparse
import collections
import json
import multiprocessing as mp
import os

from deadends import dead_ends
from mapdata_build import decode
from replay_state import turns

DIRS = "NESW"


def parse(text):
    lines = [l for l in text.splitlines() if l.strip()]
    i = 0
    while not lines[i].startswith("NUM_MSGS"):
        i += 1
    i += 1 + int(lines[i].split()[1])
    if lines[i].startswith("ECHOES"):
        i += 1
    tiles = [tuple(map(int, l.split())) for l in lines[i:i + 49]]
    i += 49
    nb = int(lines[i].split()[1])
    bodies = []
    for l in lines[i + 1:i + 1 + nb]:
        tm, did, x, y, f, head = l.split()
        bodies.append((tm, int(did), int(x), int(y), f, head == "1"))
    i += 1 + nb
    hz = [l.split() for l in lines[i:i + 8]]
    vt = [l.split() for l in lines[i + 8:i + 15]]
    x0, y0 = tiles[0][0], tiles[0][1]
    return x0, y0, tiles, bodies, hz, vt


def scene(t, W, H):
    x0, y0, tiles, bodies, hz, vt = parse(t.text)
    occ = {}
    for tm, did, x, y, f, head in bodies:
        occ[((x - x0) % W, (y - y0) % H)] = (tm, did, head)
    edge = {"N": hz[3][3], "S": hz[4][3], "W": vt[3][3], "E": vt[3][4]}
    step = {"N": (3, 2), "S": (3, 4), "W": (2, 3), "E": (4, 3)}
    out = {}
    for d in DIRS:
        e = edge[d]
        if e == "w":
            out[d] = "wall"
            continue
        if e != ".":
            out[d] = "portal"
            continue
        o = occ.get(step[d])
        if o is None:
            out[d] = "free"
        elif o[1] == t.did:
            out[d] = "own body"
        elif o[0] == t.team:
            out[d] = "ally head" if o[2] else "ally body"
        else:
            out[d] = "enemy head" if o[2] else "enemy body"
    return out


def one(job):
    path, us, minlen, cause, maxlen = job
    W = H = None
    dead = None
    res = []
    for t in turns(path, render_text=True):
        if W is None:
            from replay_state import events
            mt = events(path)[0]
            W, H = int(mt.split()[1]), int(mt.split()[2])
            name = next((l.split(None, 1)[1] for l in mt.splitlines() if l.startswith("MAP_NAME")), "?")
            f = os.path.join("maps_ladder", name.lower().replace(" ", "_") + ".map")
            dead = dead_ends(decode(f)) if os.path.exists(f) else set()
        if t.round >= 150 or t.team != us or t.length < minlen or t.length > maxlen or t.outcome in (None, "alive"):
            continue
        if cause and t.outcome != cause:
            continue
        try:
            sc = scene(t, W, H)
        except Exception:
            continue
        moved = (t.arg or "?")[:1] if t.action == "move" else t.action
        res.append({"map": name, "in_dead": t.head in dead, "round": t.round, "L": t.length, "cause": t.outcome, "scene": sc, "moved": moved,
                    "action": t.action, "arg": t.arg})
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--minlen", type=int, default=3)
    ap.add_argument("--cause", default="wall")
    ap.add_argument("--maxlen", type=int, default=999)
    a = ap.parse_args()
    jobs = []
    for d in a.dirs:
        idx = json.load(open(os.path.join(d, "index.json"), encoding="utf-8"))
        for gid in idx["games"]:
            p = os.path.join(d, gid + ".replay")
            if os.path.exists(p):
                jobs.append((p, idx["us"], a.minlen, a.cause, a.maxlen))
    with mp.Pool(14) as pool:
        res = [r for rs in pool.map(one, jobs) for r in rs]
    n_games = len(jobs)
    print(f"{len(res)} deaths ({a.cause or 'any cause'}, length {a.minlen}..{a.maxlen}, first 150 rounds) in {n_games} games")
    trapped = [r for r in res if "free" not in r["scene"].values()]
    print(f"  a free move was left: {len(res) - len(trapped)}   trapped (no free move): {len(trapped)}")
    kinds = collections.Counter()
    for r in trapped:
        blockers = collections.Counter(v for v in r["scene"].values())
        kinds[" + ".join(f"{k} x{n}" if n > 1 else k for k, n in sorted(blockers.items()))] += 1
    print("  trapped - the four sides:")
    for k, v in kinds.most_common(12):
        print(f"     {v:4d}  {k}")
    has = collections.Counter()
    for r in trapped:
        vals = set(r["scene"].values())
        has["a teammate closes a side"] += bool(vals & {"ally head", "ally body"})
        has["an enemy closes a side"] += bool(vals & {"enemy head", "enemy body"})
        has["only walls / own body"] += not (vals & {"ally head", "ally body", "enemy head", "enemy body", "portal"})
    for k, v in has.items():
        print(f"     {k}: {v}")
    for label, sel in (("teammate closes a side", lambda r: set(r["scene"].values()) & {"ally head", "ally body"}),
                       ("only walls / own body", lambda r: not (set(r["scene"].values()) - {"wall", "own body"}))):
        rs = [r for r in trapped if sel(r)]
        print(f"  {label}: {len(rs)}, of them inside a dead-end branch: {sum(r['in_dead'] for r in rs)}")
        print("     by map: " + ", ".join(f"{m} {n}" for m, n in collections.Counter(r["map"] for r in rs).most_common()))
    free = [r for r in res if "free" in r["scene"].values()]
    if free:
        print("  deaths WITH a free move (what the dragon did):")
        c = collections.Counter((r["action"], str(r["arg"])[:4]) for r in free)
        for k, v in c.most_common(8):
            print(f"     {v:4d}  {k}")
        for r in free[:5]:
            print("     e.g.", r)


if __name__ == "__main__":
    main()
