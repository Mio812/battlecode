"""Behaviour-cloning data v2: the CURRENT top teams only (top_collect.py -> top_live/), fresh games.

Differences from bc_data.py (which took every side rated >= 1950 in yesterday's 4-hour snapshot - only ~31% of it
from today's top 5, none from #2 Vibing++):
  - only sides whose team was ranked <= MAX_RANK when the game was collected
  - features = rl_env.observe (bc_data.features + the head's position, scalars 28-31), exactly what RL_MODE computes
  - each sample keeps its team id, submission, result and map, so training can weight wins and compare teams

  python bc_data2.py [MAX_RANK] [CAP_PER_SIDE]      -> bc2/<game>_<side>.npz
"""
import json
import multiprocessing as mp
import os
import random
import sys

import numpy as np

import bc_data
import rl_env
from obsfeat import parse_block
from replay_state import game_info, turns

SRC = "top_live"
HIST = os.environ.get("BC_HIST") == "1"          # + the dragon's own memory (rl_env.DragonHistory), 37 scalars
OUT = "bc3" if HIST else "bc2"


def one(job):
    gid, side, path, mapname, cap, seed, meta = job
    out = os.path.join(OUT, f"{gid}_{side}.npz")
    if os.path.exists(out):
        return gid, -1
    try:
        info = game_info(path)
        W, H = info["W"], info["H"]
        rows = [t for t in turns(path) if t.team == side]
        rnd = random.Random(seed)
        hist_at = {}
        if HIST:                                  # memory as of each turn, from every turn (kept or not)
            hs = {}
            for t in rows:
                o = parse_block(t.text, W, H)
                h = hs.get(t.did)
                if h is None:
                    h = hs[t.did] = rl_env.DragonHistory(t.born_round if t.born_round is not None else t.round)
                hist_at[id(t)] = rl_env.hist_features(h, o)
                a = bc_data.label(t)[0]
                rl_env.hist_step(h, o, a)
                if t.ate:
                    h.last_eat = t.round
        if len(rows) > cap:
            rare = [t for t in rows if t.action != "move" or (t.arg and len(t.arg) > 1)]
            common = [t for t in rows if not (t.action != "move" or (t.arg and len(t.arg) > 1))]
            rows = rare + rnd.sample(common, min(max(0, cap - len(rare)), len(common)))
        G, S, Y, SP, M = [], [], [], [], []
        for t in rows:
            o = parse_block(t.text, W, H)
            g, s = rl_env.observe(o, t.did, t.team, mapname)
            if HIST:
                s = np.concatenate([s, hist_at[id(t)]])
            y, sp = bc_data.label(t)
            G.append(g)
            S.append(s)
            Y.append(y)
            SP.append(sp)
            M.append((t.round, t.length))
        if not G:
            return gid, 0
        np.savez_compressed(out, grid=np.stack(G), scal=np.stack(S), y=np.array(Y, np.int8),
                            sprint=np.array(SP, np.int8), meta=np.array(M, np.int16),
                            info=np.array([meta["team_id"], meta["sub"], meta["won"], meta["rank"]], np.int32))
        return gid, len(G)
    except Exception as exc:
        return gid, f"error {exc!r}"[:200]


def main():
    max_rank = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    cap = int(sys.argv[2]) if len(sys.argv) > 2 else 8000
    idx = json.load(open(os.path.join(SRC, "index.json"), encoding="utf-8"))
    os.makedirs(OUT, exist_ok=True)
    jobs = []
    for gid, r in sorted(idx.items()):
        for s in "AB":
            rk = r.get("rank" + s)
            if rk is None or rk > max_rank:
                continue
            w = (r.get("winner") or "").upper()
            meta = {"team_id": r["team" + s + "Id"], "sub": r.get("sub" + s) or 0,
                    "won": 1 if w == s else (0 if w in "AB" and w else 2), "rank": rk}
            jobs.append((gid, s, os.path.join(SRC, gid + ".replay"), bc_data.map_key(r["map"]), cap, int(gid), meta))
    print(f"{len(jobs)} top-{max_rank} sides in {len(idx)} games", flush=True)
    total = 0
    with mp.Pool(14) as pool:
        for gid, n in pool.imap_unordered(one, jobs):
            if isinstance(n, int) and n > 0:
                total += n
            elif not isinstance(n, int):
                print(gid, n, flush=True)
    print("samples written this run:", total)


if __name__ == "__main__":
    main()
