"""PPO training of the learned move score (LEARN_MODE 2 in v8/main.cpp) in the official engine, new (queen) rules.

The bot keeps its hand score v for each candidate move and adds LEARN_SCALE * mlp(f), f = what the dragon perceives
about that step (28 features: room, pearls, enemy / ally heads near, dead ends, the queen, round, length...). The
net starts at zero output = exactly the hand bot; the games decide how it should differ.

Each iteration: WORKERS processes play GAMES games of the learner (sampling, logging a share of its decisions) against
an opponent from the pool, random map / side / seed. Return of a decision at round t:
    G = result * GAMMA^(T - t) + KAPPA * (material share at the end - material share at t)
(result +1 / -1 / 0 by the engine's winner = the queen rule). Advantage = G - critic(c). PPO clip + entropy.
Every EVAL_EVERY iterations: the greedy learner (LEARN_MODE 1) and the hand bot (zero net) play the same fixed
held-out games; both scores go to the log.

  python learn_train.py RUN [ITERS]        -> learn_runs/RUN/{log.jsonl, w_XXXX.txt, cur/}
"""
import json
import math
import multiprocessing as mp
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn

LK, LH, LC = 32, 24, 10
EXE = os.path.abspath(os.environ.get("LEARN_EXE", "rl_opp/v62learn.exe"))
BASE_CFG = os.environ.get("LEARN_BASE", "candV25Q2.json")
MAPS = ["autarky", "default", "devil", "dilemma", "portals", "queen_of_spades", "schooltime", "slithery_fight",
        "trauma", "trophy", "stronghold", "big_empty", "default_small", "Colosseum", "arena"]
SRV_MAPS = ["srv_autarky", "srv_default", "srv_devil", "srv_dilemma", "srv_portals", "srv_queen_of_spades",
            "srv_schooltime", "srv_slithery", "srv_trauma", "srv_trophy", "stronghold", "big_empty", "default_small",
            "Colosseum", "arena"]                   # the server's map versions since 10-02 03:58 UTC (queens movable)
SRV2_MAPS = ["srv_autarky", "srv_default2", "srv_devil", "srv_dilemma", "srv_portals", "srv_queen_of_spades",
             "srv_schooltime2", "srv_slithery", "srv_trauma", "srv_trophy2", "srv_around_unsw", "srv_australia",
             "srv_islands", "srv_maze", "srv_stripes", "srv_tower_defense", "srv_weakhold"]   # the ladder pool, 10-02 07:15 UTC
O17_MAPS = ["o_autarky", "o_default", "o_devil", "o_dilemma", "o_portals", "o_queen_of_spades", "o_schooltime",
            "o_slithery_fight", "o_trauma", "o_trophy", "o_unsw", "o_australia", "o_islands", "o_maze", "o_stripes",
            "o_tower_defense", "o_weakhold"]           # the official 1.2.7 map files = the ladder pool (10-02)
if os.environ.get("LEARN_MAPS") == "o17":
    MAPS = O17_MAPS
elif os.environ.get("LEARN_MAPS") == "srv":
    MAPS = SRV_MAPS
elif os.environ.get("LEARN_MAPS") == "srv2":
    MAPS = SRV2_MAPS
elif os.environ.get("LEARN_MAPS"):
    MAPS = os.environ["LEARN_MAPS"].split(",")
OPPS = [o for o in os.environ.get("LEARN_OPPS", "proc:rl_opp/v24.exe|rl_opp/clean,"
                                                 "proc:rl_opp/v23.exe|rl_opp/clean").split(",") if o]
WORKERS = int(os.environ.get("LEARN_WORKERS", 15))
GAMES = int(os.environ.get("LEARN_GAMES", 90))
GAMMA = 0.995
KAPPA = 1.0
K_DEATH = 15          # a dragon that dies (head-on / kelp / a body / itself) within this many rounds
W_DEATH = 1.0         # of a decision: -W_DEATH on that decision (an engine event, not a rule of ours)
TEMP = 60.0
SCALE = 1000.0
LOGP = 0.15
EPOCHS = 4
MB = 4096
LR = 1e-3
CLIP = 0.2
ENT = 0.003
EVAL_EVERY = 10
EVAL_SEEDS = (71000, 71001)
EVAL_MAPS = MAPS


class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = nn.Linear(LK, LH)
        self.l2 = nn.Linear(LH, 1)
        nn.init.normal_(self.l1.weight, std=0.3)
        nn.init.zeros_(self.l1.bias)
        nn.init.zeros_(self.l2.weight)
        nn.init.zeros_(self.l2.bias)

    def forward(self, f):                       # f: (..., LK) -> (...)
        return self.l2(torch.tanh(self.l1(f))).squeeze(-1)


class Critic(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(LC, 32), nn.Tanh(), nn.Linear(32, 1))

    def forward(self, c):
        return self.net(c).squeeze(-1)


def save_weights(actor, path):
    W1 = actor.l1.weight.detach().numpy().reshape(-1)
    b1 = actor.l1.bias.detach().numpy()
    w2 = actor.l2.weight.detach().numpy().reshape(-1)
    b2 = actor.l2.bias.detach().numpy()
    v = np.concatenate([W1, b1, w2, b2])
    with open(path, "w") as f:
        f.write(" ".join(f"{x:.6g}" for x in v) + "\n")


def write_learner(d, cfg, mode, seed, weights_src=None):
    """params dir for our bot: the base config + the LEARN switches (+ a weights file)."""
    os.makedirs(d, exist_ok=True)
    from tune import FIXED
    p = {**FIXED, **cfg, "LEARN_MODE": mode, "LEARN_TEMP": TEMP, "LEARN_SCALE": SCALE, "LEARN_LOGP": LOGP,
         "LEARN_SEED": seed}
    with open(os.path.join(d, "params.txt"), "w") as f:
        for k, v in p.items():
            f.write(f"{k} {v}\n")
    if weights_src is not None:
        with open(weights_src) as src, open(os.path.join(d, "learn_w.txt"), "w") as dst:
            dst.write(src.read())
    elif os.path.exists(os.path.join(d, "learn_w.txt")):
        os.remove(os.path.join(d, "learn_w.txt"))
    return "proc:" + EXE + "|" + os.path.abspath(d)


def play(task):
    """one game; returns our decisions (parsed RLD lines), the result and the material share by round."""
    import rl_env

    logs = []
    evs = []                                        # RLE lines: evasion events (evaluation runs)
    feeds = []                                      # RLF lines: dragons that chose to die (feeding)

    class LogTeam(rl_env.ProcTeam):
        def ask(self, did, block):
            r = super().ask(did, block)
            if b"RLD " not in r and b"RLE " not in r and b"RLF " not in r:
                return r
            keep = []
            for line in r.split(b"\n"):
                if line.startswith(b"RLD "):
                    logs.append(line[4:].decode())
                elif line.startswith(b"RLE "):
                    evs.append(line[4:].decode())
                elif line.startswith(b"RLF "):
                    feeds.append(int(line.split()[2]))
                else:
                    keep.append(line)
            return b"\n".join(keep)

    def proc(spec, cls=rl_env.ProcTeam):
        exe, _, cwd = spec[5:].partition("|")
        return cls(os.path.abspath(exe), os.path.abspath(cwd) if cwd else None)

    me = proc(task["me"], LogTeam)
    opp = proc(task["opp"])
    a, b = (me, opp) if task["side"] == "A" else (opp, me)
    t0 = time.time()
    try:
        r = rl_env.play(task["map"], a, b, task["seed"])
    except Exception as exc:                    # a broken game must not stop the run
        return {"error": repr(exc)[:200], **{k: task[k] for k in ("map", "side", "opp")}}
    us = 0 if task["side"] == "A" else 1
    share = {}
    for rnd, g in r["glob"].items():
        m_us, m_them = g[us], g[1 - us]
        share[rnd] = m_us / max(1, m_us + m_them)
    res = 0 if r["winner"] is None else (1 if r["winner"] == task["side"] else -1)
    side = task["side"]
    deaths = {did: (rnd, why) for did, (rnd, why) in r["deaths"].items() if r["teams"].get(did) == side}
    out = {"logs": logs, "res": res, "share": share, "T": r["rounds"], "map": task["map"], "side": side,
           "opp": task["opp"], "secs": time.time() - t0, "deaths": deaths, "evs": evs, "feeds": feeds}
    if task.get("full"):                            # per-game detail for paired comparisons
        out["glob"] = r["glob"]
        out["all_deaths"] = {did: (rnd, why, r["teams"].get(did)) for did, (rnd, why) in r["deaths"].items()}
        out["seed"] = task["seed"]
    return out


def parse(game):
    """decisions -> (feats (n,4,LK), vhand (n,4), mask (n,4), act (n), logp_old (n), crit (n,LC), ret (n))"""
    T = game["T"]
    share = game["share"]
    fin = share.get(T, share[max(share)] if share else 0.5)
    F, V, M, A, P, C, R = [], [], [], [], [], [], []
    for line in game["logs"]:
        x = line.split()
        rnd, did, n, k, pp = int(x[0]), int(x[1]), int(x[2]), int(x[3]), float(x[4])
        pos = 5
        f = np.zeros((4, LK), np.float32)
        v = np.full(4, -1e9, np.float32)
        m = np.zeros(4, np.float32)
        for i in range(n):
            v[i] = float(x[pos + 1])
            f[i] = np.array(x[pos + 2:pos + 2 + LK], np.float32)
            m[i] = 1
            pos += 2 + LK
        c = np.array(x[pos:pos + LC], np.float32)
        s_t = share.get(rnd, fin)
        g = game["res"] * GAMMA ** max(0, T - rnd) + KAPPA * (fin - s_t)
        dd = game["deaths"].get(did)
        if dd is not None and dd[1] in ("H", "W", "O", "S") and 0 <= dd[0] - rnd <= K_DEATH:
            g -= W_DEATH
        F.append(f), V.append(v), M.append(m), A.append(k), P.append(math.log(max(pp, 1e-8))), C.append(c), R.append(g)
    return F, V, M, A, P, C, R


def logp_all(actor, f, v, m):
    s = (v + SCALE * actor(f)) / TEMP
    s = s.masked_fill(m == 0, -1e9)
    return torch.log_softmax(s, dim=-1)


def evaluate(pool, run_dir, it, cfg, wfile):
    """greedy learner vs the hand bot on the same fixed held-out games."""
    res = {}
    for name, mode, w in (("learner", 1, wfile), ("hand", 0, None)):
        spec = write_learner(os.path.join(run_dir, f"eval_{name}"), cfg, mode, 0, w)
        tasks = [{"me": spec, "opp": o, "map": mp_, "seed": s, "side": side}
                 for o in OPPS for mp_ in EVAL_MAPS for s in EVAL_SEEDS for side in "AB"]
        out = pool.map(play, tasks, chunksize=1)
        res[name] = sum(1 for g in out if g.get("res") == 1) / max(1, len(out))
        res[name + "_n"] = len(out)
    return res


def main():
    run = sys.argv[1]
    iters = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
    run_dir = os.path.join("learn_runs", run)
    os.makedirs(run_dir, exist_ok=True)
    cfg = json.load(open(BASE_CFG))
    actor, critic = Actor(), Critic()
    start = 0
    ck = os.path.join(run_dir, "ckpt.pt")
    if os.path.exists(ck):
        st = torch.load(ck)
        actor.load_state_dict(st["actor"])
        critic.load_state_dict(st["critic"])
        start = st["it"] + 1
    opt = torch.optim.Adam(list(actor.parameters()) + list(critic.parameters()), lr=LR)
    logf = open(os.path.join(run_dir, "log.jsonl"), "a")
    with mp.Pool(WORKERS) as pool:
        for it in range(start, iters):
            t0 = time.time()
            wfile = os.path.join(run_dir, f"w_{it:04d}.txt")
            save_weights(actor, wfile)
            spec = write_learner(os.path.join(run_dir, "cur"), cfg, 2, it, wfile)
            tasks = [{"me": spec, "opp": random.choice(OPPS), "map": random.choice(MAPS),
                      "seed": random.randrange(10 ** 6), "side": random.choice("AB")} for _ in range(GAMES)]
            games = [g for g in pool.map(play, tasks, chunksize=1) if "error" not in g]
            data = [parse(g) for g in games]
            F = torch.tensor(np.array([x for d in data for x in d[0]]))
            if len(F) == 0:
                print("no decisions", flush=True)
                continue
            V = torch.tensor(np.array([x for d in data for x in d[1]]))
            M = torch.tensor(np.array([x for d in data for x in d[2]]))
            A = torch.tensor([x for d in data for x in d[3]])
            P = torch.tensor([x for d in data for x in d[4]], dtype=torch.float32)
            C = torch.tensor(np.array([x for d in data for x in d[5]]))
            R = torch.tensor([x for d in data for x in d[6]], dtype=torch.float32)
            n = len(A)
            stats = {"pl": 0.0, "vl": 0.0, "ent": 0.0, "kl": 0.0, "clipfrac": 0.0}
            steps = 0
            for _ in range(EPOCHS):
                perm = torch.randperm(n)
                for i in range(0, n, MB):
                    idx = perm[i:i + MB]
                    lp = logp_all(actor, F[idx], V[idx], M[idx])
                    lpa = lp.gather(1, A[idx].unsqueeze(1)).squeeze(1)
                    with torch.no_grad():
                        adv = R[idx] - critic(C[idx])
                        adv = (adv - adv.mean()) / (adv.std() + 1e-6)
                    ratio = torch.exp(lpa - P[idx])
                    pl = -torch.min(ratio * adv, ratio.clamp(1 - CLIP, 1 + CLIP) * adv).mean()
                    probs = lp.exp() * M[idx]
                    ent = -(probs * lp.masked_fill(M[idx] == 0, 0)).sum(-1).mean()
                    vl = ((critic(C[idx]) - R[idx]) ** 2).mean()
                    loss = pl + 0.5 * vl - ENT * ent
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(list(actor.parameters()) + list(critic.parameters()), 1.0)
                    opt.step()
                    with torch.no_grad():
                        stats["pl"] += pl.item()
                        stats["vl"] += vl.item()
                        stats["ent"] += ent.item()
                        stats["kl"] += (P[idx] - lpa).mean().item()
                        stats["clipfrac"] += ((ratio - 1).abs() > CLIP).float().mean().item()
                    steps += 1
            for k in stats:
                stats[k] /= max(1, steps)
            byopp = {}
            for g in games:
                o = os.path.basename(g["opp"].split("|")[0])
                w, t = byopp.get(o, (0, 0))
                byopp[o] = (w + (g["res"] == 1), t + 1)
            rec = {"it": it, "games": len(games), "decisions": n, "win": sum(g["res"] == 1 for g in games) / len(games),
                   "byopp": {k: f"{w}/{t}" for k, (w, t) in byopp.items()}, "secs": round(time.time() - t0, 1),
                   "w2norm": float(actor.l2.weight.norm()), **{k: round(v, 4) for k, v in stats.items()}}
            if (it + 1) % EVAL_EVERY == 0:
                save_weights(actor, os.path.join(run_dir, "w_eval.txt"))
                rec["eval"] = evaluate(pool, run_dir, it, cfg, os.path.join(run_dir, "w_eval.txt"))
            print(json.dumps(rec), flush=True)
            logf.write(json.dumps(rec) + "\n")
            logf.flush()
            torch.save({"actor": actor.state_dict(), "critic": critic.state_dict(), "it": it}, ck)


if __name__ == "__main__":
    main()
