"""Evaluate a learned danger net in several settings against the hand bot (v24 base) on the same fixed held-out games:
win rate, our long dragons (any logged decision at >= LEARN_MINL) killed head-on per game, and our CHAMPION (a logged
decision as champion) killed head-on per game.

  python learn_eval.py WEIGHTS name:scale:champx [name:scale:champx ...]
"""
import json
import multiprocessing as mp
import os
import sys

import learn_train as LT
import learn_fit as LF

SEEDS = tuple(int(x) for x in os.environ.get("EVAL_SEEDS", "71000,71001,71002").split(","))


def writer(d, cfg, mode, scale, champx, wfile):
    spec = LF.writer(d, cfg, mode, scale, wfile)
    with open(os.path.join(d, "params.txt"), "a") as f:
        f.write(f"LEARN_CHAMP_X {champx}\n")
    return spec


def champ_headon(g):
    ids = set()
    for line in g.get("logs", []):
        x = line.split()
        n, k = int(x[2]), int(x[3])
        pos = 5 + k * (2 + LT.LK)
        if float(x[pos + 2 + 25]) > 0.5:                 # feature 25: we were the champion at that step
            ids.add(int(x[1]))
    return sum(1 for did in ids if g["deaths"].get(did, (0, ""))[1] == "H")


def main():
    wfile = sys.argv[1]
    confs = [("hand", 1000.0, 1.0, None)]
    for a in sys.argv[2:]:
        name, sc, cx = a.split(":")
        confs.append((name, float(sc), float(cx), wfile))
    cfg = json.load(open(LT.BASE_CFG))
    out = {}
    with mp.Pool(LT.WORKERS) as pool:
        for name, sc, cx, w in confs:
            spec = writer(os.path.join("learn_runs", "eval_" + name), cfg, 1, sc, cx, w)
            tasks = [{"me": spec, "opp": o, "map": m, "seed": s, "side": side}
                     for o in LT.OPPS for m in LT.MAPS for s in SEEDS for side in "AB"]
            res = [g for g in pool.map(LT.play, tasks, chunksize=1) if "error" not in g]
            n = max(1, len(res))
            out[name] = {"win": round(sum(g["res"] == 1 for g in res) / n, 4), "games": len(res),
                         "longH": round(sum(LF.long_headon(g) for g in res) / n, 3),
                         "champH": round(sum(champ_headon(g) for g in res) / n, 3)}
            print(name, json.dumps(out[name]), flush=True)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
