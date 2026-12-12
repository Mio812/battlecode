"""Equivalence check: per-map overrides (tune2.write_params) must play exactly like candidate A (BC_MAPS_MASK)."""
import multiprocessing as mp

import tune
import tune2
from rl_worker import worker_game


def main():
    a = tune.write_params("tune_runs/_eval/eqA", {"BC_MAPS_MASK": 4112})
    b = tune2.write_params("tune_runs/_eval/eqB", {})
    tasks = [{"learner": L, "opp": "proc:rl_opp/v8bc.exe", "opp_greedy": True, "selfplay": False, "map": m,
              "seed": 3000 + s, "side": side, "record": False, "tag": tag, "cand": 0}
             for tag, L in (("mask", a), ("override", b)) for m in ("devil", "trophy", "portals")
             for s in range(3) for side in "AB"]
    with mp.Pool(15) as pool:
        res = pool.map(worker_game, tasks, chunksize=1)

    def key(g):
        return g["map"], g["seed"], g["side"]
    A = {key(g): (g["winner"], g["rounds"], g["final"]) for g in res if g["tag"] == "mask"}
    B = {key(g): (g["winner"], g["rounds"], g["final"]) for g in res if g["tag"] == "override"}
    print(f"identical games: {sum(1 for k in A if A[k] == B.get(k))}/{len(A)}")
    for k in A:
        if A[k] != B.get(k):
            print("  differs", k, A[k], B.get(k))


if __name__ == "__main__":
    main()
