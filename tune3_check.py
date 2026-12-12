"""Fresh-seed check of a tune3 parameter set: its opening economy vs candidate A on games never used before
(held-out opponents, both sides, the 8 trained maps), as a paired gain."""
import json
import multiprocessing as mp
import os
import sys

import numpy as np

import tune3
from rl_worker import worker_econ


def main():
    params = json.load(open(sys.argv[1]))
    seed0 = int(sys.argv[2]) if len(sys.argv) > 2 else 20000
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    a = tune3.write_params(os.path.join("tune_runs", "_check", "A"), {})
    c = tune3.write_params(os.path.join("tune_runs", "_check", "C"), params)
    tasks = [{"learner": L, "opp": o, "map": m, "seed": seed0 + s, "side": side, "tag": tag, "cand": 0}
             for tag, L in (("A", a), ("C", c)) for o in tune3.HOLDOUT for m in tune3.MAPS for s in range(n)
             for side in "AB"]
    with mp.Pool(int(os.environ.get("CHECK_WORKERS", 8))) as pool:
        res = pool.map(worker_econ, tasks, chunksize=1)
    key = lambda t, r: (t["opp"], r["map"], r["seed"], r["side"])
    A = {key(t, r): r for t, r in zip(tasks, res) if t["tag"] == "A"}
    C = {key(t, r): r for t, r in zip(tasks, res) if t["tag"] == "C"}
    d = np.array([tune3.econ(C[k]) - tune3.econ(A[k]) for k in A])
    print(f"{os.path.basename(sys.argv[1])} vs candidate A on {len(d)} fresh games (seeds {seed0}+): "
          f"gain {d.mean():+.4f} +- {d.std() / np.sqrt(len(d)):.4f}   "
          f"share {np.mean([C[k]['share'] for k in A]):.3f} vs {np.mean([A[k]['share'] for k in A]):.3f}   "
          f"coverage {np.mean([C[k]['cov'] for k in A]):.3f} vs {np.mean([A[k]['cov'] for k in A]):.3f}")


if __name__ == "__main__":
    main()
