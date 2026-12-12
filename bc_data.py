"""Behaviour-cloning data: the ladder's top teams' decisions in context.

For every turn of an expert team (Elo >= MIN_ELO) in top_replays/, the exact round block the dragon received (rebuilt
by replay_state, verified 0-diff against the engine) is turned into features, and the action it took into a label.
The features are computed from the round block text only (plus our offline food field for the identified map), so
the C++ bot can compute exactly the same ones at run time.

  python bc_data.py [MIN_ELO] [MAX_PER_GAME]     -> bc/<game>.npz  (grid uint8 [n,C,7,7], scal float32 [n,S],
                                                    y int8 [n] (0-3 first step N/E/S/W, 4 split, 5 suicide/none),
                                                    sprint int8 [n], meta: round/L/team)
"""
import json
import multiprocessing as mp
import os
import random
import sys

import numpy as np

from obsfeat import parse_block
from replay_state import game_info, turns

C_GRID = 20
N_SCAL = 32
MAPS = ["autarky", "big_empty", "default", "default_small", "devil", "dilemma", "portals", "queen_of_spades",
        "schooltime", "slithery_fight", "stronghold", "trauma", "trophy"]
MAP_ALIAS = {"prisoners_dilemma": "dilemma"}
FOOD = {}


def map_key(name):
    k = (name or "").lower().replace(" ", "_")
    return MAP_ALIAS.get(k, k)


def food_field(name):
    if name not in FOOD:
        FOOD[name] = None
        p = os.path.join("v7", "mapdb", name + ".txt")
        if os.path.exists(p):
            for line in open(p, encoding="utf-8"):
                if line.startswith("F "):
                    FOOD[name] = list(map(int, line[2:].split()))
    return FOOD[name]


def features(o, did, team, mapname):
    """Grid channels (7x7, row-major from the window's top-left) + scalars, from one parsed round block."""
    W, H = o["W"], o["H"]
    win, occ = o["win"], o["occ"]
    g = np.zeros((C_GRID, 49), dtype=np.uint8)
    # which visible segments are tails (no segment of the same dragon points at them)
    pointed = set()
    for c, v in occ.items():
        if not v[3]:
            x, y = c % W, c // W
            dx, dy = ((0, -1), (1, 0), (0, 1), (-1, 0))[v[2]]
            pointed.add((v[1], ((y + dy) % H) * W + (x + dx) % W))
    food = food_field(mapname)
    for i, c in enumerate(win):
        for d in range(4):
            if c * 4 + d in o["wall"]:
                g[d, i] = 1                                   # 0-3 kelp on N/E/S/W side
            if c * 4 + d in o["portal"]:
                g[4 + d, i] = 1                               # 4-7 portal on N/E/S/W side
        if c in o["pearls"]:
            g[8, i] = 1                                       # 8 pearl
        t = o["ptime"].get(c, -1)
        if t < 0:
            g[10, i] = 1                                      # 10 never spawns
        else:
            g[9, i] = max(0, 20 - min(t, 20)) * 12            # 9 spawning soon (0..240)
        v = occ.get(c)
        if v:
            mine = v[0] == team
            if v[1] == did:
                g[11, i] = 1 if not v[3] else 0              # 11 our own body (the head is the centre)
            elif mine:
                g[13 if v[3] else 12, i] = 1                 # 12 ally body, 13 ally head
            else:
                g[15 if v[3] else 14, i] = 1                 # 14 enemy body, 15 enemy head
            if not v[3] and (v[1], c) not in pointed:
                g[16, i] = 1                                  # 16 a tail (frees next)
            if v[3] and v[1] != did:
                g[17, i] = 1 + v[2]                           # 17 another head's facing (1..4)
        if food and 0 <= food[c]:
            g[18, i] = min(food[c], 60) * 4                   # 18 food-field distance (0..240), 0 = none known
        else:
            g[19, i] = 1                                      # 19 no food field here
    s = np.zeros(N_SCAL, dtype=np.float32)
    s[0] = min(o["L"], 60) / 20.0
    s[1] = o["units"] / 64.0
    s[2] = o["round"] / 500.0
    s[3 + o["facing"]] = 1.0                                  # 3-6 facing
    s[7] = 1.0 if o["L"] >= 4 else 0.0                        # can split / sprint twice
    s[8] = min(o["msgs"], 10) / 10.0
    if o["echoes"]:
        for k in range(5):
            s[9 + k] = min(o["echoes"][k], 4) / 4.0           # 9-13 sonar echoes
    if mapname in MAPS:
        s[14 + MAPS.index(mapname)] = 1.0                     # 14-26 map
    s[27] = 1.0 if team == "A" else 0.0
    return g.reshape(C_GRID, 7, 7), s


def label(t):
    """0-3: first step N/E/S/W (a move or a sprint), 4: split (legal), 5: suicide / illegal split / no action."""
    if t.action == "move" and t.arg and t.arg[0] in "NESW":
        return "NESW".index(t.arg[0]), int(len(t.arg) > 1)
    if t.action == "split" and t.arg is not None and t.arg >= 2 and t.length - t.arg >= 2:
        return 4, 0
    return 5, 0


def one(job):
    gid, path, sides, mapname, cap, seed = job
    out = os.path.join("bc", gid + ".npz")
    if os.path.exists(out):
        return gid, -1
    try:
        info = game_info(path)
        W, H = info["W"], info["H"]
        rows = []
        for t in turns(path):
            if t.team not in sides:
                continue
            rows.append(t)
        rnd = random.Random(seed)
        if len(rows) > cap:
            rare = [t for t in rows if t.action != "move" or (t.arg and len(t.arg) > 1)]
            common = [t for t in rows if not (t.action != "move" or (t.arg and len(t.arg) > 1))]
            keep = max(0, cap - len(rare))
            rows = rare + rnd.sample(common, min(keep, len(common)))
        G, S, Y, SP, M = [], [], [], [], []
        for t in rows:
            o = parse_block(t.text, W, H)
            g, s = features(o, t.did, t.team, mapname)
            y, sp = label(t)
            G.append(g)
            S.append(s)
            Y.append(y)
            SP.append(sp)
            M.append((t.round, t.length, 0 if t.team == "A" else 1))
        if not G:
            return gid, 0
        np.savez_compressed(out, grid=np.stack(G), scal=np.stack(S), y=np.array(Y, np.int8),
                            sprint=np.array(SP, np.int8), meta=np.array(M, np.int16))
        return gid, len(G)
    except Exception as exc:
        return gid, f"error {exc!r}"[:200]


def main():
    min_elo = int(sys.argv[1]) if len(sys.argv) > 1 else 1950
    cap = int(sys.argv[2]) if len(sys.argv) > 2 else 6000
    idx = json.load(open("top_replays/index.json", encoding="utf-8"))
    os.makedirs("bc", exist_ok=True)
    jobs = []
    for gid, r in sorted(idx.items()):
        sides = [s for s in "AB" if (r.get("elo" + s) or 0) >= min_elo]
        if not sides:
            continue
        jobs.append((gid, os.path.join("top_replays", gid + ".replay"), sides, map_key(r["map"]), cap, int(gid)))
    print(f"{len(jobs)} games with an expert side (Elo >= {min_elo})", flush=True)
    total = 0
    with mp.Pool(14) as pool:
        for gid, n in pool.imap_unordered(one, jobs):
            if isinstance(n, int) and n > 0:
                total += n
            if not isinstance(n, int):
                print(gid, n, flush=True)
    print("samples written this run:", total)


if __name__ == "__main__":
    main()
