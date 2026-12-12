"""Learn what kills our queen, from our own games in the official engine, instead of hand weights.

The queen is (most of the game) a small dragon, so every small dragon's fate teaches it: our bot plays the current
ladder pool (LEARN_MAPS) against the opponent pool with moves sampled at LEARN_TEMP around its own choice; the queen's
decisions are all logged, the others' with probability QLOGP. Each logged decision (the chosen step's 32 features) is
labelled 1 if that dragon died within QK rounds by any cause it did not choose: head-on, wall, another body, itself,
no valid action - minus the dragons that chose to die (RLF: feeding) and the steps that were a deliberate trade (an
attack). The bot's own 32 -> 24 -> 1 net regresses -label (queen samples weigh QW times more): it outputs
-P(death soon | this step). Deployed with LEARN_MODE 1 + LEARN_QUEEN 1, the queen scores each step as
hand score + LEARN_SCALE * net = hand - SCALE * P(death soon).

  python learn_queen.py collect RUN BASE.json [GAMES_SEED0]   -> learn_runs/RUN/data_<seed0>.npz
  python learn_queen.py fit RUN                                -> learn_runs/RUN/w_queen.txt (+ fit report)
"""
import json
import multiprocessing as mp
import os
import random
import sys

import numpy as np
import torch

import learn_train as LT

K = int(os.environ.get("QK", 4))
CAUSES = ("H", "W", "O", "S", "A")
LOGP_OTHERS = float(os.environ.get("QLOGP", 0.04))
QW = float(os.environ.get("QW", 5.0))
SEEDS = int(os.environ.get("QSEEDS", 3))


def collector(d, cfg, seed, wfile=None, scale=0.0):
    os.makedirs(d, exist_ok=True)
    from tune import FIXED
    p = {**FIXED, **cfg, "LEARN_MODE": 2, "LEARN_TEMP": 60, "LEARN_SCALE": scale, "LEARN_LOGP": 0,
         "LEARN_SEED": seed, "LEARN_MINL": 2, "LEARN_LOGP_LONG": LOGP_OTHERS, "LEARN_LOGP_QUEEN": 1.0,
         "LEARN_QUEEN": 0}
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
    feeds = set(game.get("feeds", []))
    X, Y, Q = [], [], []
    for line in game["logs"]:
        x = line.split()
        rnd, did, n, k = int(x[0]), int(x[1]), int(x[2]), int(x[3])
        pos = 5 + k * (2 + LT.LK)
        f = np.array(x[pos + 2:pos + 2 + LT.LK], np.float32)
        if f[1] > 0.5:                              # the chosen step was a trade into an enemy head: chosen death
            continue
        dd = game["deaths"].get(did)
        y = 1.0 if (dd is not None and did not in feeds and dd[1] in CAUSES and 0 <= dd[0] - rnd <= K) else 0.0
        X.append(f)
        Y.append(y)
        Q.append(1.0 if f[3] > 0.5 else 0.0)
    return X, Y, Q


def collect(run, base, seed0):
    cfg = json.load(open(base))
    d = os.path.join("learn_runs", run)
    spec = collector(os.path.join(d, f"col_{seed0}"), cfg, seed0)
    tasks = [{"me": spec, "opp": o, "map": m, "seed": seed0 + s, "side": side}
             for o in LT.OPPS for m in LT.MAPS for s in range(SEEDS) for side in "AB"]
    X, Y, Q, G = [], [], [], []
    with mp.Pool(LT.WORKERS) as pool:
        for gi, g in enumerate(pool.imap_unordered(LT.play, tasks, chunksize=1)):
            if "error" in g:
                continue
            x, y, q = samples(g)
            X += x
            Y += y
            Q += q
            G += [seed0 * 1000 + gi] * len(x)
    X, Y, Q, G = (np.array(X, np.float32), np.array(Y, np.float32), np.array(Q, np.float32),
                  np.array(G, np.int64))
    np.savez_compressed(os.path.join(d, f"data_{seed0}.npz"), X=X, Y=Y, Q=Q, G=G)
    print(json.dumps({"games": len(tasks), "samples": int(len(Y)), "queen": int(Q.sum()),
                      "death_rate": round(float(Y.mean()), 4),
                      "queen_death_rate": round(float(Y[Q > 0].mean()) if Q.sum() else 0.0, 4)}), flush=True)


def fit(run, epochs=40):
    d = os.path.join("learn_runs", run)
    parts = [np.load(os.path.join(d, f)) for f in sorted(os.listdir(d)) if f.startswith("data_")]
    X = np.concatenate([p["X"] for p in parts])
    Y = np.concatenate([p["Y"] for p in parts])
    Q = np.concatenate([p["Q"] for p in parts])
    G = np.concatenate([p["G"] for p in parts])
    games = sorted(set(G.tolist()))
    random.Random(0).shuffle(games)
    hold = set(games[:max(1, len(games) // 5)])
    te = np.array([g in hold for g in G])
    Wt = np.where(Q > 0, QW, 1.0).astype(np.float32)
    torch.manual_seed(0)
    actor = LT.Actor()
    torch.nn.init.normal_(actor.l2.weight, std=0.1)
    Xt, Yt, Wtt = torch.tensor(X[~te]), torch.tensor(Y[~te]), torch.tensor(Wt[~te])
    opt = torch.optim.Adam(actor.parameters(), lr=3e-3)
    for _ in range(epochs):
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), 4096):
            idx = perm[i:i + 4096]
            loss = (Wtt[idx] * (actor(Xt[idx]) + Yt[idx]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    rep = {"n": int(len(Y)), "n_queen": int(Q.sum()), "death_rate": round(float(Y.mean()), 4),
           "queen_death_rate": round(float(Y[Q > 0].mean()), 4) if Q.sum() else 0}
    with torch.no_grad():
        for lab, sel in (("all", te), ("queen", te & (Q > 0))):
            if sel.sum() == 0:
                continue
            pv = -actor(torch.tensor(X[sel])).numpy()
            yv = Y[sel]
            order = np.argsort(-pv)
            top = yv[order[:max(1, len(order) // 10)]].mean()
            # ranking quality: the share of (death, no death) pairs ordered right
            pos, neg = pv[yv > 0], pv[yv == 0]
            if len(pos) and len(neg):
                sub = np.random.default_rng(0).choice(neg, size=min(len(neg), 20000), replace=False)
                auc = float((pos[:, None] > sub[None, :]).mean() + 0.5 * (pos[:, None] == sub[None, :]).mean())
            else:
                auc = float("nan")
            rep[lab] = {"n_hold": int(sel.sum()), "rate": round(float(yv.mean()), 4),
                        "top10_rate": round(float(top), 4), "auc": round(auc, 3),
                        "mean_pred": round(float(pv.mean()), 4)}
    LT.save_weights(actor, os.path.join(d, "w_queen.txt"))
    with open(os.path.join(d, "fit.jsonl"), "a") as f:
        f.write(json.dumps(rep) + "\n")
    print(json.dumps(rep), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "collect":
        collect(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 81000)
    else:
        fit(sys.argv[2])
