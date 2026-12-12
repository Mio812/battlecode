"""Parameter search v2 - designed against overfitting (user, 2026-09-28: "consider overfitting").
t1 (tune.py) gained +12.5 points against v6.2 and the imitation models it trained against, but LOST against v8
(the active ladder bot, not in its pool): it fitted its opponents. Here:
  - opponents are split: TRAIN_OPPS score candidates; HOLDOUT_OPPS (v8 itself, other imitation models) never do -
    they alone decide the gate, patience and the best centre
  - seeds are split: training games random; validation fixed (1000+); the final test (5000+) is run by hand once,
    with tune_eval.py, before anything goes to the ladder
  - devil and trophy play the imitation with v8's own settings (per-map overrides), kept out of the search: the
    imitation wins there against every v6.2 version (ladder and local), and tuned v6.2 settings hurt it (4/20)
Base: candidate A = default v6.2 + imitation on devil / trophy.

Parameter search for our strongest bot (v6.2 logic, C++: rl_opp/v62.exe) in the official engine.

Evolution strategy with mirrored sampling and common random numbers: each generation draws N_PAIRS directions eps in
the normalised parameter space and plays theta + sigma*eps and theta - sigma*eps on EXACTLY the same games (maps,
sides, seeds, opponents); ranks -> utilities -> a step for theta (Adam). The opponents mix styles: v6.2 as it is, the
BC + endgame bot, the current centre (so it keeps beating itself), and the imitation policies of the top teams.

Fitness of a game (ours):  result (1 / 0.5 / 0)
                         + 0.3 * final material share
                         + 0.3 * min(1.5, our material at round 100 / the top-5 teams' median on that map)
                           (top_m100.json: the opening economy, where the top teams beat us 2:1)

  python tune.py RUN [GENERATIONS]      -> tune_runs/RUN/{log.jsonl, theta.json, best params}
Every CENTER_EVERY generations the centre plays v6.2 (default) and the new BC on fixed seeds, both sides.
Cost: a game of our C++ bot is ~0.5-0.7 ms per dragon-turn natively; 15 games at once ~6 min a generation.
"""
import json
import math
import multiprocessing as mp
import os
import random
import sys
import time

import numpy as np

from rl_worker import worker_game

EXE = "rl_opp/v62.exe"
FIXED = {"BC_W": 0, "BC_ONLY": 0, "BC_SPLIT": 0, "SEARCH_W": 0, "DIAG": 0}
BC_MAPS = ["devil", "trophy"]                        # imitation there, v8's settings, not searched
PARAMS = [  # name, default, lo, hi, kind
    ("SPLIT_MIN_LEN", 4, 4, 8, "int"), ("SPLIT_UNTIL", 440, 300, 490, "int"),
    ("G_SPLIT_UNTIL", 350, 250, 460, "int"), ("TEAM_CAP", 58, 30, 62, "int"),
    ("SPLIT_SAFE_DIST", 2, 0, 4, "int"), ("RESERVE", 6, 0, 12, "int"), ("ATTACK_MAX_L", 3, 2, 6, "int"),
    ("ATTACK_MIN_UNITS", 4, 1, 12, "int"), ("ATTACK_MIN_UNITS_BIG", 2, 1, 8, "int"),
    ("HUNT_BIG_LEN", 6, 4, 12, "int"), ("HEAD2_LONG_FROM", 5, 3, 10, "int"),
    ("FEED_STOP_SPLIT", 400, 300, 470, "int"), ("FEED_FROM", 420, 350, 485, "int"), ("FEED_DIST", 2, 1, 4, "int"),
    ("FEED_GATHER", 360, 280, 450, "int"), ("FEED_RADIUS", 4, 2, 8, "int"), ("FEED_RING", 3, 1, 6, "int"),
    ("FEED_KEEP", 10, 2, 30, "int"), ("BEACON_MIN_L", 8, 4, 16, "int"), ("CHAMP_LATE_MIN", 8, 3, 8, "int"),
    ("WAR_FEED", 0, 0, 1, "bool"), ("WAR_FEED_FROM", 450, 400, 490, "int"), ("MEMORY_TTL", 60, 20, 150, "int"),
    ("SPRINT_ATTACK", 1, 0, 1, "bool"), ("VISIT_DECAY", 0.97, 0.9, 0.995, "lin"), ("FUTURE_MAX", 4, 1, 8, "int"),
    ("AREA_CAP", 60, 24, 80, "int"), ("W_EAT", 400, 100, 1600, "log"), ("W_PEARL", 250, 60, 1000, "log"),
    ("W_FUTURE", 120, 30, 480, "log"), ("W_MEMORY", 30, 5, 200, "log"), ("W_HEADON", 3000, 500, 10000, "log"),
    ("W_HEADON_SMALL", 0, 0, 1000, "lin"), ("W_HEAD2", 150, 20, 1000, "log"), ("W_HEAD2_LONG", 800, 100, 3000, "log"),
    ("W_TRAP", 1500, 300, 6000, "log"), ("W_VISIT", 4, 0.5, 30, "log"), ("W_ALLY", 15, 1, 120, "log"),
    ("W_ALLYHEAD", 300, 40, 1500, "log"), ("W_ATTACK", 1000, 200, 5000, "log"), ("W_ATTACK_LEN", 150, 20, 800, "log"),
    ("W_HUNT", 30, 3, 300, "log"), ("W_HUNT_BIG", 120, 10, 800, "log"), ("W_SPRINT_COST", 100, 10, 800, "log"),
    ("W_PORTAL_BLIND", 40, 5, 400, "log"), ("W_FOOD", 80, 10, 600, "log"), ("W_DEADEND_SMALL", 1500, 200, 6000, "log"),
    ("W_DEADEND", 150, 20, 1000, "log"), ("W_RDV", 300, 50, 1500, "log"),
]
ALL_MAPS = ["autarky", "default", "devil", "dilemma", "portals", "queen_of_spades", "schooltime", "slithery_fight",
            "trauma", "trophy"]
MAPS = [m for m in ALL_MAPS if m not in BC_MAPS]
N_PAIRS = int(os.environ.get("TUNE_PAIRS", 7))
GAMES = int(os.environ.get("TUNE_GAMES", 10))          # per candidate: every map, sides alternate by generation
SIGMA = 0.08
LR = 0.03
CENTER_EVERY = 10
EVAL_SEEDS = 4                      # 8 maps x 4 seeds x 2 sides x 4 held-out opponents = 256 validation games
GATE_GEN, GATE_GAIN = 40, 0.05      # by generation 40 the best must beat candidate A on the HELD-OUT games by 5 pts
PATIENCE, MIN_GAIN = 20, 0.02       # then: 2 more points within 20 generations, or stop and analyse
WORKERS = int(os.environ.get("TUNE_WORKERS", 15))
OPPS = [("proc:rl_opp/v62.exe", 0.25), ("proc:rl_opp/v8e2.exe", 0.15), ("center", 0.2),
        ("rl_runs/r2/bc.npz", 0.1), ("bc2_c.npz", 0.1), ("bc2_team470.npz", 0.1), ("bc2_team213.npz", 0.05),
        ("bc2_team801.npz", 0.05)]                   # TRAIN opponents
HOLDOUT = ["proc:rl_opp/v8bc.exe", "bc2_team306.npz", "bc3_a.npz", "bc2_team280.npz"]   # never in the fitness


def encode(p):
    th = []
    for name, d, lo, hi, kind in PARAMS:
        v = p.get(name, d)
        th.append((math.log(v) - math.log(lo)) / (math.log(hi) - math.log(lo)) if kind == "log"
                  else (v - lo) / (hi - lo))
    return np.array(th, np.float64)


def decode(th):
    out = {}
    for (name, d, lo, hi, kind), t in zip(PARAMS, np.clip(th, 0.0, 1.0)):
        if kind == "log":
            out[name] = round(math.exp(math.log(lo) + t * (math.log(hi) - math.log(lo))), 4)
        elif kind in ("int", "bool"):
            out[name] = int(round(lo + t * (hi - lo)))
        else:
            out[name] = round(lo + t * (hi - lo), 4)
    return out


def write_params(d, p):
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "params.txt"), "w") as f:
        for k, v in {**FIXED, **p}.items():
            f.write(f"{k} {v}\n")
        for m in BC_MAPS:                             # the imitation with v8's settings, whatever the search does
            f.write(f"@{m}:BC_ONLY 1\n@{m}:BC_SPLIT 1\n")
            for name, d0, *_ in PARAMS:
                f.write(f"@{m}:{name} {d0}\n")
    return "proc:" + os.path.abspath(EXE) + "|" + os.path.abspath(d)


def fitness(g, bench):
    if g["winner"] is None:
        res = 0.5
    else:
        res = 1.0 if g["winner"] == g["side"] else 0.0
    k = 0 if g["side"] == "A" else 1
    fa, fb = g["final"][2], g["final"][3]
    us, them = (fa, fb) if k == 0 else (fb, fa)
    share = us / (us + them) if us + them else 0.5
    m100 = (g["g100"] or [0, 0])[k]
    return res + 0.3 * share + 0.3 * min(1.5, m100 / max(1.0, bench.get(g["map"], 50.0))), res, m100


def holdout_score(pool, learner):
    """Win rate against the held-out opponents on the fixed validation games (the non-imitation maps)."""
    ev = [{"learner": learner, "opp": o, "opp_greedy": True, "selfplay": False, "map": mp_, "seed": 1000 + s,
           "side": side, "record": False, "tag": o, "cand": 0}
          for o in HOLDOUT for mp_ in MAPS for s in range(EVAL_SEEDS) for side in "AB"]
    er = pool.map(worker_game, ev, chunksize=1)
    by = {o.split("/")[-1]: round(sum(1 for g in er if g["tag"] == o and g["winner"] == g["side"]) /
                                  max(1, sum(1 for g in er if g["tag"] == o)), 3) for o in HOLDOUT}
    return sum(1 for g in er if g["winner"] == g["side"]) / len(er), by


def main():
    run = sys.argv[1]
    gens = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    out = os.path.join("tune_runs", run)
    os.makedirs(out, exist_ok=True)
    bench = json.load(open("top_m100.json"))
    tp = os.path.join(out, "theta.json")
    if os.path.exists(tp):
        st = json.load(open(tp))
        theta, m, v, g0 = np.array(st["theta"]), np.array(st["m"]), np.array(st["v"]), st["gen"]
        best_score, best_gen = st.get("best_score", 0.0), st.get("best_gen")
    else:
        theta = encode({})
        m, v, g0 = np.zeros_like(theta), np.zeros_like(theta), 0
        best_score, best_gen = 0.0, None             # best held-out GAIN over candidate A
    log = open(os.path.join(out, "log.jsonl"), "a", encoding="utf-8")
    rng = np.random.default_rng(12345 + g0)
    with mp.Pool(WORKERS) as pool:
        rp = os.path.join(out, "ref.json")            # candidate A on the same held-out games: the reference
        if not os.path.exists(rp):
            s0, by0 = holdout_score(pool, write_params(os.path.join(out, "ref"), {}))
            json.dump({"score": s0, "by_opp": by0}, open(rp, "w"))
            print(json.dumps({"reference_A": s0, "by_opp": by0}), flush=True)
        ref_score = json.load(open(rp))["score"]
        for gen in range(g0, gens):
            t0 = time.time()
            center = write_params(os.path.join(out, "center"), decode(theta))
            eps = rng.standard_normal((N_PAIRS, len(theta)))
            cands = []
            for k in range(N_PAIRS):
                for sgn in (1, -1):
                    cands.append(write_params(os.path.join(out, f"c{k}{'p' if sgn > 0 else 'm'}"),
                                              decode(theta + sgn * SIGMA * eps[k])))
            games = []
            for i in range(GAMES):
                o = random.Random(gen * 1000 + i).choices([x for x, _ in OPPS], weights=[w for _, w in OPPS])[0]
                games.append((MAPS[i % len(MAPS)], "AB"[(i + gen) % 2], int(rng.integers(1, 2 ** 62)),
                              center if o == "center" else o))
            tasks = [{"learner": c, "opp": o, "opp_greedy": True, "selfplay": False, "map": mp_, "seed": s,
                      "side": side, "record": False, "tag": o, "cand": ci}
                     for ci, c in enumerate(cands) for (mp_, side, s, o) in games]
            res = pool.map(worker_game, tasks, chunksize=1)
            fit = np.zeros(len(cands))
            wins = np.zeros(len(cands))
            m100s = np.zeros(len(cands))
            for g in res:
                f, r, m100 = fitness(g, bench)
                fit[g["cand"]] += f / GAMES
                wins[g["cand"]] += r / GAMES
                m100s[g["cand"]] += m100 / GAMES
            ranks = np.empty(len(fit))
            ranks[np.argsort(fit)] = np.arange(len(fit))
            util = ranks / (len(fit) - 1) - 0.5
            grad = sum((util[2 * k] - util[2 * k + 1]) * eps[k] for k in range(N_PAIRS)) / (N_PAIRS * SIGMA)
            m = 0.9 * m + 0.1 * grad
            v = 0.999 * v + 0.001 * grad * grad
            step = LR * (m / (1 - 0.9 ** (gen + 1))) / (np.sqrt(v / (1 - 0.999 ** (gen + 1))) + 1e-8)
            theta = np.clip(theta + step, -0.05, 1.05)
            rec = {"gen": gen + 1, "fit_mean": round(float(fit.mean()), 4), "fit_best": round(float(fit.max()), 4),
                   "win_mean": round(float(wins.mean()), 4), "m100_mean": round(float(m100s.mean()), 1),
                   "games": len(res), "secs": round(time.time() - t0, 1)}
            with open(os.path.join(out, "grads.jsonl"), "a") as gf:   # to check afterwards: signal or noise?
                gf.write(json.dumps({"gen": gen + 1, "grad": [round(float(x), 4) for x in grad]}) + "\n")
            stop = None
            if (gen + 1) % CENTER_EVERY == 0:
                # the stop rule (user, 2026-09-27/28): the centre against the HELD-OUT opponents on fixed validation
                # seeds, minus what candidate A (default settings) scores on the very same games. By GATE_GEN the
                # best gain must reach GATE_GAIN; then it must grow by MIN_GAIN within PATIENCE generations.
                c = write_params(os.path.join(out, "center"), decode(theta))
                score, by_opp = holdout_score(pool, c)
                gain = score - ref_score
                rec["holdout"] = f"{score:.3f} (A {ref_score:.3f}, gain {gain:+.3f})"
                rec["holdout_by_opp"] = by_opp
                json.dump(decode(theta), open(os.path.join(out, f"center_{gen + 1:04d}.json"), "w"), indent=1)
                if gain >= best_score + MIN_GAIN or best_gen is None:
                    best_score, best_gen = max(gain, best_score), gen + 1
                    json.dump(decode(theta), open(os.path.join(out, "best.json"), "w"), indent=1)
                rec["best_gain"] = f"{best_score:+.3f} @ gen {best_gen}"
                if gen + 1 >= GATE_GEN and best_score < GATE_GAIN:
                    stop = f"gate: best held-out gain {best_score:+.3f} < {GATE_GAIN} by generation {gen + 1}"
                elif gen + 1 - best_gen >= PATIENCE:
                    stop = f"patience: no held-out gain of {MIN_GAIN} for {PATIENCE} generations (best {best_score:+.3f})"
            json.dump({"theta": theta.tolist(), "m": m.tolist(), "v": v.tolist(), "gen": gen + 1,
                       "best_score": best_score, "best_gen": best_gen}, open(tp, "w"))
            if stop:
                rec["stop"] = stop
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(json.dumps(rec), flush=True)
            if stop:
                break


if __name__ == "__main__":
    main()
