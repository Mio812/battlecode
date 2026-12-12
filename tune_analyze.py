"""Why did the search stop? Signal or noise, and where.

  python tune_analyze.py RUN
1. drift: the centre's move between checkpoints (every 10 generations) - consistent directions (cosine > ~0.3)
   mean the search follows something real; a random walk in 49 dimensions gives cosines near 0 (+-0.15)
2. gradient estimates (grads.jsonl): mean cosine between generations, and first half vs second half
3. the 200-game evaluations per map; the parameters that moved most
"""
import glob
import json
import os
import sys

import numpy as np

import tune


def cos(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na and nb else 0.0


def main():
    run = os.path.join("tune_runs", sys.argv[1])
    cps = sorted(glob.glob(os.path.join(run, "center_*.json")))
    th = [(int(os.path.basename(p)[7:11]), tune.encode(json.load(open(p)))) for p in cps]
    th = [(0, tune.encode({}))] + th
    print("1. drift between checkpoints (generation: size of move, cosine with the previous move)")
    prev = None
    for (g0, a), (g1, b) in zip(th, th[1:]):
        d = b - a
        print(f"   {g0:3d} -> {g1:3d}: |move| {np.linalg.norm(d):.3f}" +
              (f"   cos with previous {cos(d, prev):+.2f}" if prev is not None else ""))
        prev = d
    gp = os.path.join(run, "grads.jsonl")
    if os.path.exists(gp):
        G = np.array([json.loads(l)["grad"] for l in open(gp)])
        if len(G) >= 4:
            cs = [cos(G[i], G[j]) for i in range(len(G)) for j in range(i + 1, len(G))]
            h = len(G) // 2
            print(f"2. {len(G)} gradient estimates: mean pairwise cosine {np.mean(cs):+.3f} "
                  f"(noise ~ 0 +- {1 / np.sqrt(G.shape[1]):.2f}), first half vs second half {cos(G[:h].sum(0), G[h:].sum(0)):+.2f}")
    print("3. evaluations against the default v6.2 (200 games, 50% = no change)")
    for l in open(os.path.join(run, "log.jsonl")):
        r = json.loads(l)
        if "vs_v62_by_map" in r:
            print(f"   gen {r['gen']:3d}: {r['vs_v62']}  " + " ".join(f"{k[:8]} {v}" for k, v in r["vs_v62_by_map"].items())
                  + (f"   STOP: {r['stop']}" if "stop" in r else ""))
    last = th[-1][1]
    moved = sorted(((abs(x - y), n) for x, y, (n, *_) in zip(last, th[0][1], tune.PARAMS)), reverse=True)[:10]
    now = tune.decode(last)
    print("4. parameters that moved most:", ", ".join(f"{n} {d:.2f} -> {now[n]}" for d, n in moved))


if __name__ == "__main__":
    main()
