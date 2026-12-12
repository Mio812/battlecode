"""Learn what kills our dragons, from our own games in the official engine (new rules), instead of hand rules:

  collect  - our bot plays (moves sampled at LEARN_TEMP around its own choice, a share of the decisions logged with
             every candidate's features) against the pool;
  label    - each logged decision: did this dragon die within K_DEATH rounds, not deliberately (engine death codes
             H head-on, W kelp, O another body, S itself)? - an event of the game, nothing we decide;
  fit      - the move net (the same 28 -> 24 -> 1 net the bot runs) regresses -label on the CHOSEN candidate's
             features: it outputs -P(death soon | this step);
  evaluate - the greedy bot scores each candidate as hand score + LEARN_SCALE * net(f) = hand - SCALE * P(death),
             for several SCALEs, on the same fixed held-out games as the hand bot (net = 0).
Each round collects with the best net so far (a new policy shows new situations) and refits on all data.

  python learn_fit.py RUN [ROUNDS]        -> learn_runs/RUN/{fit.jsonl, w_fit_R.txt, data_R.npz}
"""
import json
import multiprocessing as mp
import os
import random
import sys

import numpy as np
import torch
import torch.nn as nn

import learn_train as LT

K_DEATH = int(os.environ.get("FIT_K", 2))
CAUSES = tuple(os.environ.get("FIT_CAUSES", "H").split(","))
MINL = int(os.environ.get("FIT_MINL", 10))
COLLECT = int(os.environ.get("FIT_COLLECT", 150))
SCALES = [float(x) for x in os.environ.get("FIT_SCALES", "3000,10000,30000").split(",")]
EVAL_SEEDS = (71000, 71001)


def writer(d, cfg, mode, scale, wfile, temp=60.0, logp=0.3, seed=0):
    os.makedirs(d, exist_ok=True)
    from tune import FIXED
    p = {**FIXED, **cfg, "LEARN_MODE": mode, "LEARN_TEMP": temp, "LEARN_SCALE": scale, "LEARN_LOGP": logp,
         "LEARN_SEED": seed, "LEARN_MINL": MINL, "LEARN_LOGP_LONG": 1.0}
    with open(os.path.join(d, "params.txt"), "w") as f:
        for k, v in p.items():
            f.write(f"{k} {v}\n")
    dst = os.path.join(d, "learn_w.txt")
    if wfile:
        with open(wfile) as a, open(dst, "w") as b:
            b.write(a.read())
    elif os.path.exists(dst):
        os.remove(dst)
    return "proc:" + LT.EXE + "|" + os.path.abspath(d)


def samples(game):
    X, Y = [], []
    for line in game["logs"]:
        x = line.split()
        rnd, did, n, k = int(x[0]), int(x[1]), int(x[2]), int(x[3])
        pos = 5 + k * (2 + LT.LK)
        f = np.array(x[pos + 2:pos + 2 + LT.LK], np.float32)
        dd = game["deaths"].get(did)
        y = 1.0 if dd is not None and dd[1] in CAUSES and 0 <= dd[0] - rnd <= K_DEATH else 0.0
        X.append(f)
        Y.append(y)
    return X, Y


def fit(X, Y, gid, epochs=30):
    actor = LT.Actor()
    nn.init.normal_(actor.l2.weight, std=0.1)
    games = sorted(set(gid.tolist()))
    random.Random(0).shuffle(games)
    hold = set(games[:max(1, len(games) // 5)])
    te = np.array([g in hold for g in gid])
    Xt, Yt = torch.tensor(X[~te]), torch.tensor(Y[~te])
    Xv, Yv = torch.tensor(X[te]), torch.tensor(Y[te])
    opt = torch.optim.Adam(actor.parameters(), lr=3e-3)
    for _ in range(epochs):
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), 4096):
            idx = perm[i:i + 4096]
            loss = ((actor(Xt[idx]) + Yt[idx]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        pv = -actor(Xv)
        mse = ((pv - Yv) ** 2).mean().item()
        base = ((Yv.mean() - Yv) ** 2).mean().item()
        order = torch.argsort(pv, descending=True)
        top = Yv[order[:max(1, len(order) // 10)]].mean().item()    # death rate in the riskiest tenth
    return actor, {"n_train": int(len(Xt)), "n_hold": int(len(Xv)), "death_rate": float(Y.mean()),
                   "mse": round(mse, 5), "mse_const": round(base, 5), "top10_rate": round(top, 4)}


def long_headon(g):
    """our long dragons (any logged decision) that died head-on, in one game"""
    ids = {int(line.split()[1]) for line in g.get("logs", [])}
    return sum(1 for did in ids if g["deaths"].get(did, (0, ""))[1] == "H")


def evaluate(pool, run_dir, cfg, wfile, scales):
    out = {}
    for name, mode, sc, w in [("hand", 1, 1000.0, None)] + [(f"s{int(s)}", 1, s, wfile) for s in scales]:
        spec = writer(os.path.join(run_dir, f"eval_{name}"), cfg, mode, sc, w)
        tasks = [{"me": spec, "opp": o, "map": m, "seed": s, "side": side}
                 for o in LT.OPPS for m in LT.MAPS for s in EVAL_SEEDS for side in "AB"]
        res = [g for g in pool.map(LT.play, tasks, chunksize=1) if "error" not in g]
        out[name] = round(sum(1 for g in res if g.get("res") == 1) / max(1, len(res)), 4)
        out[name + "_longH"] = round(sum(long_headon(g) for g in res) / max(1, len(res)), 3)
    return out


def main():
    run = sys.argv[1]
    rounds = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    run_dir = os.path.join("learn_runs", run)
    os.makedirs(run_dir, exist_ok=True)
    cfg = json.load(open(LT.BASE_CFG))
    logf = open(os.path.join(run_dir, "fit.jsonl"), "a")
    Xall, Yall, Gall = [], [], []
    best_w, best_scale = None, None
    with mp.Pool(LT.WORKERS) as pool:
        for r in range(rounds):
            spec = writer(os.path.join(run_dir, "collect"), cfg, 2, best_scale or 1000.0, best_w,
                          seed=r + 1)
            tasks = [{"me": spec, "opp": random.choice(LT.OPPS), "map": random.choice(LT.MAPS),
                      "seed": random.randrange(10 ** 6), "side": random.choice("AB")} for _ in range(COLLECT)]
            games = [g for g in pool.map(LT.play, tasks, chunksize=1) if "error" not in g]
            base = len(set(Gall)) if Gall else 0
            for gi, g in enumerate(games):
                X, Y = samples(g)
                Xall += X
                Yall += Y
                Gall += [base + gi] * len(X)
            X, Y, G = np.array(Xall, np.float32), np.array(Yall, np.float32), np.array(Gall)
            np.savez_compressed(os.path.join(run_dir, f"data_{r}.npz"), X=X, Y=Y, G=G)
            actor, st = fit(X, Y, G)
            wfile = os.path.join(run_dir, f"w_fit_{r}.txt")
            LT.save_weights(actor, wfile)
            ev = evaluate(pool, run_dir, cfg, wfile, SCALES)
            best = max((k for k in ev if k != "hand" and not k.endswith("_longH")), key=lambda k: ev[k])
            if ev[best] > ev["hand"]:
                best_w, best_scale = wfile, float(best[1:])
            rec = {"round": r, "games": len(games), "collect_win": sum(g["res"] == 1 for g in games) / len(games),
                   **st, "eval": ev, "best": best, "use": best_scale}
            print(json.dumps(rec), flush=True)
            logf.write(json.dumps(rec) + "\n")
            logf.flush()


if __name__ == "__main__":
    main()
