"""Behaviour-cloning data v4: the top teams' decisions under the 10-01 rules (queens, free steps), for a sparring
partner that plays like them and for a learned prior in our bot.

Inputs are map-blind, so the same features exist on any map and match what the bot computes with BC_BLIND_FEAT 1:
  - no spawn countdowns (replays since 1.2.x carry none: every tile renders -1, channel 10 = 1, channel 9 = 0)
  - no offline food field (channel 18 = 0, channel 19 = 1) and no map one-hot (scalars 14-26 = 0)
  - no head position (scalars 28-31 = 0), no sonar message count / echoes (scalars 8-13 = 0)
Labels: first step N/E/S/W (multi-step moves decoded in full since the replay_state fix), 4 split, 5 suicide / none;
sprint = the move took 2+ steps.

  python bc4_data.py TEAM_IDS SRC_DIR [SRC_DIR ...]   -> bc4/<game>_<side>.npz
  (TEAM_IDS comma-separated: only those teams' sides; CAP per side via env BC_CAP, default 2500)
"""
import json
import multiprocessing as mp
import os
import random
import sys

import numpy as np

import bc_data
from obsfeat import parse_block
from replay_state import game_info, turns

OUT = os.environ.get("BC_OUT_DIR", "bc4")
CAP = int(os.environ.get("BC_CAP", 2500))


def blind_features(o, did, team):
    g, s = bc_data.features(o, did, team, "__blind__")   # unknown name: no food field, no map one-hot
    g = g.reshape(bc_data.C_GRID, 49)
    g[9, :] = 0                                        # no countdowns (replays carry none)
    g[10, :] = 1
    g[18, :] = 0
    g[19, :] = 1
    s[8:14] = 0.0                                     # sonar: each team's own protocol
    s[14:27] = 0.0
    s[28:32] = 0.0
    s[28] = 1.0 if did in (0, 1) else 0.0              # the queen
    return g.reshape(bc_data.C_GRID, 7, 7), s


def one(job):
    gid, side, path, seed = job
    out = os.path.join(OUT, f"{gid}_{side}.npz")
    if os.path.exists(out):
        return gid, -1
    try:
        info = game_info(path)
        W, H = info["W"], info["H"]
        rows = [t for t in turns(path) if t.team == side]
        rnd = random.Random(seed)
        if len(rows) > CAP:
            rare = [t for t in rows if t.action != "move" or (t.arg and len(t.arg) > 1)]
            common = [t for t in rows if not (t.action != "move" or (t.arg and len(t.arg) > 1))]
            if len(rare) > CAP // 2:
                rare = rnd.sample(rare, CAP // 2)
            rows = rare + rnd.sample(common, min(max(0, CAP - len(rare)), len(common)))
        G, S, Y, SP, M = [], [], [], [], []
        for t in rows:
            o = parse_block(t.text, W, H)
            g, s = blind_features(o, t.did, t.team)
            y, sp = bc_data.label(t)
            G.append(g)
            S.append(s)
            Y.append(y)
            SP.append(sp)
            M.append((t.round, t.length))
        if not G:
            return gid, 0
        np.savez_compressed(out, grid=np.stack(G), scal=np.stack(S), y=np.array(Y, np.int8),
                            sprint=np.array(SP, np.int8), meta=np.array(M, np.int16))
        return gid, len(G)
    except Exception as exc:
        return gid, f"error {exc!r}"[:200]


def main():
    teams = {int(x) for x in sys.argv[1].split(",")}
    os.makedirs(OUT, exist_ok=True)
    jobs = []
    seen = set()
    for d in sys.argv[2:]:
        idx = json.load(open(os.path.join(d, "index.json"), encoding="utf-8"))
        if "games" in idx:                             # our_replays battle dir: the opponent side only
            opp_id = idx.get("opponentId")
            if opp_id not in teams:
                continue
            side = "B" if idx["us"] == "A" else "A"
            for gid in idx["games"]:
                p = os.path.join(d, gid + ".replay")
                if os.path.exists(p) and (gid, side) not in seen:
                    seen.add((gid, side))
                    jobs.append((gid, side, p, hash((gid, side)) & 0xFFFF))
            continue
        for gid, m in idx.items():                     # top_live / sprint_fetch format
            p = os.path.join(d, gid + ".replay")
            if not os.path.exists(p):
                continue
            for side, key in (("A", "teamAId"), ("B", "teamBId")):
                if m.get(key) in teams and (gid, side) not in seen:
                    seen.add((gid, side))
                    jobs.append((gid, side, p, hash((gid, side)) & 0xFFFF))
    print(f"{len(jobs)} sides to extract", flush=True)
    n = 0
    with mp.Pool(int(os.environ.get("PROCS", 14))) as pool:
        for gid, k in pool.imap_unordered(one, jobs):
            if isinstance(k, int) and k > 0:
                n += k
            elif isinstance(k, str):
                print(gid, k, flush=True)
    print(f"done: {n} samples", flush=True)


if __name__ == "__main__":
    main()
