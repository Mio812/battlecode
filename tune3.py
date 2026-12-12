"""Economy search (user, 2026-09-28): tune how our dragons move, forage and split - the parameters that decide the
opening economy - for the OPENING ECONOMY, not for wins.

Why: against strong teams the whole gap is in collecting pearls (+18-33% for them per 25 rounds; equal losses).
Mechanism (docs + ladder replays): a tile spawns only when empty, so pearls nobody passes block production (2/3 of
all spawn attempts); strong teams' dragons together see 17-30% more of the map's production (+15% dragons, +10% new
tiles per dragon). Hand-made rules for it (spawn blocking, local spreading, zones) did not hold up on fresh seeds.

Fitness of a game (stopped at round 150, ~3x faster): our share of the material at round 150 + 0.5 * our coverage
(share of the map's pearl production inside our dragons' 7x7 views, averaged over the rounds). Mostly our own doing,
so less opponent-specific than wins.

Against overfitting (user's rules): mirrored pairs on identical games; training seeds random each generation;
validation on FIXED seeds against HELD-OUT opponents, as a gain over candidate A on the very same games; wins checked
every WIN_EVERY generations with full games; gate + patience stop rule.
Base = candidate A (v6.2 + imitation on devil / trophy); devil and trophy are not trained on (imitation there).

  python tune3.py RUN [GENERATIONS]
"""
import json
import math
import multiprocessing as mp
import os
import random
import sys
import time

import numpy as np

from rl_worker import worker_econ, worker_game

EXE = "rl_opp/v62.exe"
FIXED = {"BC_W": 0, "BC_ONLY": 0, "BC_SPLIT": 0, "SEARCH_W": 0, "DIAG": 0, "BC_MAPS_MASK": 4112}
PARAMS = [  # name, default, lo, hi, kind      (movement, foraging, splitting)
    ("W_VISIT", 4, 0.5, 40, "log"), ("VISIT_DECAY", 0.97, 0.85, 0.995, "lin"), ("W_ALLY", 15, 1, 200, "log"),
    ("W_ALLYHEAD", 300, 30, 1500, "log"), ("W_SPREAD", 0, 0, 800, "lin"), ("W_ZONE", 0, 0, 400, "lin"),
    ("ZONE_R", 4, 2, 10, "int"), ("W_FOOD", 80, 10, 600, "log"), ("W_PEARL", 250, 60, 1000, "log"),
    ("W_FUTURE", 120, 20, 600, "log"), ("FUTURE_MAX", 4, 1, 10, "int"), ("W_MEMORY", 30, 3, 300, "log"),
    ("MEMORY_TTL", 60, 10, 150, "int"), ("W_EAT", 400, 100, 1600, "log"), ("W_BLOCK", 0, 0, 1500, "lin"),
    ("W_TURN", 0, 0, 600, "lin"), ("SPLIT_MIN_LEN", 4, 4, 8, "int"), ("SPLIT_SAFE_DIST", 2, 0, 4, "int"),
    ("RESERVE", 6, 0, 12, "int"), ("TEAM_CAP", 58, 30, 62, "int"),
]
MAPS = ["autarky", "default", "dilemma", "portals", "queen_of_spades", "schooltime", "slithery_fight", "trauma"]
TRAIN_OPPS = [("proc:rl_opp/v62.exe", 0.25), ("proc:rl_opp/v8e2.exe", 0.15), ("rl_runs/r2/bc.npz", 0.15),
              ("bc2_c.npz", 0.15), ("bc2_team470.npz", 0.1), ("bc2_team213.npz", 0.1), ("bc2_team801.npz", 0.1)]
HOLDOUT = ["proc:rl_opp/v8bc.exe", "bc2_team306.npz", "bc3_a.npz"]
N_PAIRS = int(os.environ.get("TUNE_PAIRS", 8))
SIGMA, LR = 0.08, 0.03
VAL_EVERY, VAL_SEEDS = 10, 4
WIN_EVERY = 20
GATE_GEN, GATE_GAIN = 40, 0.02     # validation economy gain over candidate A (share + 0.5 coverage units)
PATIENCE, MIN_GAIN = 20, 0.01
WORKERS = 15


def encode(p):
    out = []
    for name, d, lo, hi, kind in PARAMS:
        v = p.get(name, d)
        out.append((math.log(v) - math.log(lo)) / (math.log(hi) - math.log(lo)) if kind == "log"
                   else (v - lo) / (hi - lo))
    return np.array(out)


def decode(th):
    out = {}
    for (name, d, lo, hi, kind), t in zip(PARAMS, np.clip(th, 0, 1)):
        if kind == "log":
            out[name] = round(math.exp(math.log(lo) + t * (math.log(hi) - math.log(lo))), 4)
        elif kind == "int":
            out[name] = int(round(lo + t * (hi - lo)))
        else:
            out[name] = round(lo + t * (hi - lo), 4)
    return out


def write_params(d, p):
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "params.txt"), "w") as f:
        for k, v in {**FIXED, **p}.items():
            f.write(f"{k} {v}\n")
    return "proc:" + os.path.abspath(EXE) + "|" + os.path.abspath(d)


def econ(r):
    return r["share"] + 0.5 * r["cov"]


def validate(pool, learner, tag):
    ev = [{"learner": learner, "opp": o, "map": m, "seed": 9000 + s, "side": side, "tag": tag, "cand": 0}
          for o in HOLDOUT for m in MAPS for s in range(VAL_SEEDS) for side in "AB"]
    res = pool.map(worker_econ, ev, chunksize=1)
    return {(r["tag"], r["map"], r["seed"], r["side"], o): r for r, o in zip(res, [t["opp"] for t in ev])}


def main():
    run = sys.argv[1]
    gens = int(sys.argv[2]) if len(sys.argv) > 2 else 150
    out = os.path.join("tune_runs", run)
    os.makedirs(out, exist_ok=True)
    tp = os.path.join(out, "theta.json")
    if os.path.exists(tp):
        st = json.load(open(tp))
        theta, m, v, g0 = np.array(st["theta"]), np.array(st["m"]), np.array(st["v"]), st["gen"]
        best, best_gen = st.get("best", 0.0), st.get("best_gen")
    else:
        theta, g0 = encode({}), 0
        m, v = np.zeros_like(theta), np.zeros_like(theta)
        best, best_gen = 0.0, None
    log = open(os.path.join(out, "log.jsonl"), "a", encoding="utf-8")
    rng = np.random.default_rng(777 + g0)
    base = write_params(os.path.join(out, "baseA"), {})
    with mp.Pool(WORKERS) as pool:
        rp = os.path.join(out, "ref.json")
        if not os.path.exists(rp):                   # candidate A on the validation games, once
            ref = validate(pool, base, "A")
            json.dump({"|".join(map(str, k[1:])): econ(r) for k, r in ref.items()}, open(rp, "w"))
        ref = json.load(open(rp))
        ref_mean = float(np.mean(list(ref.values())))
        for gen in range(g0, gens):
            t0 = time.time()
            eps = rng.standard_normal((N_PAIRS, len(theta)))
            cands = [write_params(os.path.join(out, f"c{k}{'pm'[i]}"), decode(theta + (1 - 2 * i) * SIGMA * eps[k]))
                     for k in range(N_PAIRS) for i in (0, 1)]
            rg = random.Random(gen)
            games = [(mp_, side, int(rng.integers(1, 2 ** 62)),
                      rg.choices([o for o, _ in TRAIN_OPPS], weights=[w for _, w in TRAIN_OPPS])[0])
                     for mp_ in MAPS for side in "AB"]
            tasks = [{"learner": c, "opp": o, "map": mp_, "seed": s, "side": side, "cand": ci}
                     for ci, c in enumerate(cands) for (mp_, side, s, o) in games]
            res = pool.map(worker_econ, tasks, chunksize=1)
            fit = np.zeros(len(cands))
            cov = np.zeros(len(cands))
            for r in res:
                fit[r["cand"]] += econ(r) / len(games)
                cov[r["cand"]] += r["cov"] / len(games)
            ranks = np.empty(len(fit))
            ranks[np.argsort(fit)] = np.arange(len(fit))
            util = ranks / (len(fit) - 1) - 0.5
            grad = sum((util[2 * k] - util[2 * k + 1]) * eps[k] for k in range(N_PAIRS)) / (N_PAIRS * SIGMA)
            m = 0.9 * m + 0.1 * grad
            v = 0.999 * v + 0.001 * grad * grad
            theta = np.clip(theta + LR * (m / (1 - 0.9 ** (gen + 1))) / (np.sqrt(v / (1 - 0.999 ** (gen + 1))) + 1e-8),
                            -0.05, 1.05)
            rec = {"gen": gen + 1, "fit_mean": round(float(fit.mean()), 4), "fit_best": round(float(fit.max()), 4),
                   "cov_mean": round(float(cov.mean()), 4), "secs": round(time.time() - t0, 1)}
            stop = None
            if (gen + 1) % VAL_EVERY == 0:
                c = write_params(os.path.join(out, "center"), decode(theta))
                val = validate(pool, c, "C")
                gains = [econ(r) - ref["|".join(map(str, k[1:]))] for k, r in val.items()]
                gain = float(np.mean(gains))
                rec["val_gain"] = round(gain, 4)
                rec["val_cov"] = round(float(np.mean([r["cov"] for r in val.values()])), 4)
                rec["val_share"] = round(float(np.mean([r["share"] for r in val.values()])), 4)
                json.dump(decode(theta), open(os.path.join(out, f"center_{gen + 1:04d}.json"), "w"), indent=1)
                if best_gen is None or gain >= best + MIN_GAIN:
                    best, best_gen = max(best, gain), gen + 1
                    json.dump(decode(theta), open(os.path.join(out, "best.json"), "w"), indent=1)
                rec["best"] = f"{best:+.4f} @ gen {best_gen}"
                if (gen + 1) % WIN_EVERY == 0:          # full games: the economy must not cost wins
                    wt = [{"learner": lr, "opp": "proc:rl_opp/v8bc.exe", "opp_greedy": True, "selfplay": False,
                           "map": mp_, "seed": 9500 + s, "side": side, "record": False, "tag": tg, "cand": 0}
                          for tg, lr in (("C", c), ("A", base)) for mp_ in MAPS for s in range(2) for side in "AB"]
                    wr = pool.map(worker_game, wt, chunksize=1)
                    for tg in ("C", "A"):
                        rs = [g for g in wr if g["tag"] == tg]
                        rec["wins_" + tg] = f"{sum(1 for g in rs if g['winner'] == g['side'])}/{len(rs)}"
                if gen + 1 >= GATE_GEN and best < GATE_GAIN:
                    stop = f"gate: best validation gain {best:+.4f} < {GATE_GAIN} by generation {gen + 1}"
                elif gen + 1 - best_gen >= PATIENCE:
                    stop = f"patience: no validation gain of {MIN_GAIN} in {PATIENCE} generations"
            json.dump({"theta": theta.tolist(), "m": m.tolist(), "v": v.tolist(), "gen": gen + 1, "best": best,
                       "best_gen": best_gen}, open(tp, "w"))
            if stop:
                rec["stop"] = stop
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(json.dumps(rec), flush=True)
            if stop:
                break


if __name__ == "__main__":
    main()
