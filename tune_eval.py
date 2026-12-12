"""A bigger, fixed check of a tuned parameter set: our C++ bot with PARAMS.json against the default v6.2 (and more
opponents) on every map, SEEDS seeds, both sides. Against the default the reference is exactly 50%: two identical
deterministic bots win one side each per map and seed.

  python tune_eval.py PARAMS.json [N_SEEDS] [OPP ...]      (OPP default: proc:rl_opp/v62.exe)
"""
import collections
import json
import multiprocessing as mp
import os
import sys

from rl_worker import worker_game
from tune import MAPS, write_params


def main():
    params = json.load(open(sys.argv[1]))
    n_seeds = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    opps = sys.argv[3:] or ["proc:rl_opp/v62.exe"]
    me = write_params(os.path.join("tune_runs", "_eval", os.path.splitext(os.path.basename(sys.argv[1]))[0]), params)
    maps = os.environ.get("EVAL_MAPS", ",".join(MAPS)).split(",")
    seed0 = int(os.environ.get("EVAL_SEED0", 1000))      # a fresh seed range = games never used to choose anything
    tasks = [{"learner": me, "opp": o, "opp_greedy": True, "selfplay": False, "map": m, "seed": seed0 + s,
              "side": side, "record": False, "tag": o, "cand": 0}
             for o in opps for m in maps for s in range(n_seeds) for side in "AB"]
    with mp.Pool(int(os.environ.get("EVAL_WORKERS", 15))) as pool:
        res = pool.map(worker_game, tasks, chunksize=1)
    for o in opps:
        rs = [g for g in res if g["tag"] == o]
        won = sum(1 for g in rs if g["winner"] == g["side"])
        draw = sum(1 for g in rs if g["winner"] is None)
        by = collections.defaultdict(lambda: [0, 0])
        for g in rs:
            by[g["map"]][0] += g["winner"] == g["side"]
            by[g["map"]][1] += 1
        m100 = sum((g["g100"] or [0, 0])[0 if g["side"] == "A" else 1] for g in rs) / len(rs)
        m100o = sum((g["g100"] or [0, 0])[1 if g["side"] == "A" else 0] for g in rs) / len(rs)
        print(f"{os.path.basename(sys.argv[1])} vs {os.path.basename(o)}: {won}/{len(rs)} ({won / len(rs):.3f}), "
              f"draws {draw}, material at round 100 {m100:.1f} vs {m100o:.1f}")
        print("   " + "  ".join(f"{m[:8]} {w}/{n}" for m, (w, n) in sorted(by.items())), flush=True)


if __name__ == "__main__":
    main()
