"""Strength check in the official engine: a policy (greedy, masked as deployed) against fixed opponents on every
ladder map, fixed seeds, both sides - comparable across models.

  python rl_eval.py MODEL.pt|.npz OPP [OPP ...] [--seeds 11 12]
OPP: another model (.pt/.npz), or proc:EXE (a compiled bot, one process per dragon, e.g. proc:rl_opp/v62c.exe)
"""
import argparse
import collections
import multiprocessing as mp
import os

import numpy as np

from rl_worker import worker_game

MAPS = ["autarky", "default", "devil", "dilemma", "portals", "queen_of_spades", "schooltime", "slithery_fight",
        "trauma", "trophy"]


def to_npz(path):
    if path.startswith("proc:") or path.endswith(".npz"):
        return path
    import torch
    sd = torch.load(path, map_location="cpu")
    out = os.path.splitext(path)[0] + ".npz"
    np.savez(out, **{k: v.numpy() for k, v in sd.items()})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("opps", nargs="+")
    ap.add_argument("--seeds", nargs="*", type=int, default=[11, 12])
    ap.add_argument("--workers", type=int, default=15)
    a = ap.parse_args()
    me = to_npz(a.model)
    opps = [to_npz(o) for o in a.opps]
    tasks = [{"learner": me, "learner_greedy": True, "opp": o, "opp_greedy": True, "selfplay": False, "map": m,
              "seed": s, "side": side, "record": False, "tag": o}
             for o in opps for m in MAPS for s in a.seeds for side in "AB"]
    with mp.Pool(a.workers) as pool:
        res = pool.map(worker_game, tasks, chunksize=1)
    for o in opps:
        rs = [g for g in res if g["tag"] == o]
        won = sum(1 for g in rs if g["winner"] == g["side"])
        by = collections.defaultdict(lambda: [0, 0])
        for g in rs:
            by[g["map"]][0] += g["winner"] == g["side"]
            by[g["map"]][1] += 1
        print(f"{os.path.basename(a.model)} vs {os.path.basename(o)}: {won}/{len(rs)}   " +
              " ".join(f"{m[:8]} {w}/{n}" for m, (w, n) in sorted(by.items())), flush=True)


if __name__ == "__main__":
    main()
