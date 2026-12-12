"""PPO self-play fine-tuning of the behaviour-cloning policy, in the official engine (rl_env / rl_worker).

Actor = the BC net (bc_train.Policy), starting exactly as BC (scalars 28-31 = position, their weights zeroed).
Critic = a small separate net that also sees the team state (training only, never deployed).
Each iteration: WORKERS processes play GAMES games - the learner (sampling) against an opponent from the pool
(BC greedy, a past checkpoint greedy, or itself = self-play, both sides recorded), random ladder map, side and seed.
Loss: PPO clip + entropy + KL(policy || BC) (stay near the top teams' sense unless play says otherwise) and the
critic's squared error. Every EVAL_EVERY iterations: greedy learner vs greedy BC, 10 maps x 2 seeds x 2 sides.

  python rl_train.py RUN_NAME [ITERS]      -> rl_runs/RUN_NAME/{log.jsonl, actor_XXXX.pt/.npz, critic.pt}
"""
import json
import multiprocessing as mp
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from bc_train import C_GRID, N_SCAL, SCALE, Policy
from rl_worker import GAMMA, N_GLOB, worker_game

LAM = 0.95
WORKERS = int(os.environ.get("RL_WORKERS", 15))
GAMES = int(os.environ.get("RL_GAMES", 30))
EPOCHS = 2
MB = 8192
LR_ACTOR = float(os.environ.get("RL_LR", 1.5e-4))   # 5e-5 barely moved it: KL to BC 0.0007 after 10 iterations
LR_CRITIC = 3e-4
CLIP = 0.1
C_ENT = 0.002
BETA_KL = float(os.environ.get("RL_BETA", 0.05))
CRITIC_WARMUP = int(os.environ.get("RL_WARMUP", 3))
P_OPP_GREEDY = 0.5                 # sampled play is far weaker than greedy (it-1: 0 of 12 vs greedy BC)
# opponents: itself (both sides recorded), BC, our hand-written bots (one process per dragon, as the judge runs
# them; pure BC lost 0-4 to v6.2 in this env), past checkpoints
OPPONENTS = [("self", 0.3), ("bc", 0.2), ("proc:rl_opp/v62c.exe", 0.2), ("proc:rl_opp/v8e2.exe", 0.1), ("past", 0.2)]
EVAL_OPPS = ["bc", "proc:rl_opp/v62c.exe"]
CKPT_EVERY = int(os.environ.get("RL_CKPT", 10))
EVAL_EVERY = int(os.environ.get("RL_EVAL", 10))
MAPS = ["autarky", "default", "devil", "dilemma", "portals", "queen_of_spades", "schooltime", "slithery_fight",
        "trauma", "trophy"]


class Critic(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(C_GRID, 16, 3, padding=1)
        self.c2 = nn.Conv2d(16, 16, 3, padding=1)
        self.fc = nn.Linear(16 * 49 + N_SCAL + N_GLOB, 128)
        self.v = nn.Linear(128, 1)

    def forward(self, g, s, gl):
        h = F.relu(self.c2(F.relu(self.c1(g))))
        return self.v(F.relu(self.fc(torch.cat([h.flatten(1), s, gl], 1)))).squeeze(1)


def save_npz(model, path):
    np.savez(path, **{k: v.detach().cpu().numpy() for k, v in model.state_dict().items()})


def masked_logp(logits, mask):
    return F.log_softmax(logits.masked_fill(~mask, -1e9), dim=1)


def gae(rew, val, done):
    adv = np.zeros_like(rew)
    last = 0.0
    for i in range(len(rew) - 1, -1, -1):
        nv = 0.0 if done[i] else val[i + 1]
        delta = rew[i] + GAMMA * nv - val[i]
        last = delta + GAMMA * LAM * (0.0 if done[i] else last)
        adv[i] = last
    return adv


def main():
    run = sys.argv[1] if len(sys.argv) > 1 else time.strftime("run_%m%d_%H%M")
    iters = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    out = os.path.join("rl_runs", run)
    os.makedirs(out, exist_ok=True)
    torch.set_num_threads(2)
    dev = "cuda"
    scale = torch.tensor(SCALE, device=dev).view(1, C_GRID, 1, 1)

    bc = Policy()
    sd = torch.load("bc_model.pt", map_location="cpu")
    sd["fc.weight"][:, -4:] = 0                    # position scalars: never seen in BC training
    bc.load_state_dict(sd)
    bc.to(dev).eval()
    actor = Policy()
    actor.load_state_dict(sd)
    actor.to(dev)
    critic = Critic().to(dev)
    start = 0
    ck = sorted(f for f in os.listdir(out) if f.startswith("actor_") and f.endswith(".pt"))
    if ck:                                         # resume
        actor.load_state_dict(torch.load(os.path.join(out, ck[-1]), map_location=dev))
        if os.path.exists(os.path.join(out, "critic.pt")):
            critic.load_state_dict(torch.load(os.path.join(out, "critic.pt"), map_location=dev))
        start = int(ck[-1][6:10])
    opt_a = torch.optim.Adam(actor.parameters(), lr=LR_ACTOR)
    opt_c = torch.optim.Adam(critic.parameters(), lr=LR_CRITIC)
    bc_path = os.path.join(out, "bc.npz")
    save_npz(bc.cpu(), bc_path)
    bc.to(dev)
    pool_paths = [os.path.join(out, f[:-3] + ".npz") for f in ck]
    log = open(os.path.join(out, "log.jsonl"), "a", encoding="utf-8")
    rng = random.Random(start * 7919 + 1)

    with mp.Pool(WORKERS) as pool:
        for it in range(start, iters):
            t0 = time.time()
            cur = os.path.join(out, "current.npz")
            save_npz(actor, cur)
            tasks = []
            for g in range(GAMES):
                kind = rng.choices([o for o, _ in OPPONENTS], weights=[w for _, w in OPPONENTS])[0]
                if kind == "past" and not pool_paths:
                    kind = "bc"
                opp = {"self": cur, "bc": bc_path}.get(kind) or (rng.choice(pool_paths) if kind == "past" else kind)
                tasks.append({"learner": cur, "opp": opp, "opp_greedy": rng.random() < P_OPP_GREEDY,
                              "selfplay": kind == "self", "map": rng.choice(MAPS), "seed": rng.getrandbits(62),
                              "side": rng.choice("AB"), "tag": kind})
            games = pool.map(worker_game, tasks, chunksize=1)
            t_play = time.time() - t0
            parts = [p for g in games for p in g["parts"]]
            cat = {k: np.concatenate([p[k] for p in parts]) for k in ("grid", "scal", "mask", "act", "logp", "rew",
                                                                    "done", "glob")}
            n = len(cat["act"])
            G = torch.from_numpy(cat["grid"]).to(dev)
            S = torch.from_numpy(cat["scal"]).to(dev)
            M = torch.from_numpy(cat["mask"]).to(dev)
            A = torch.from_numpy(cat["act"].astype(np.int64)).to(dev)
            LP = torch.from_numpy(cat["logp"]).to(dev)
            GL = torch.from_numpy(cat["glob"]).to(dev)
            with torch.no_grad():
                vals, bclp = [], []
                for i in range(0, n, 32768):
                    g = G[i:i + 32768].float() / scale
                    vals.append(critic(g, S[i:i + 32768], GL[i:i + 32768]))
                    bclp.append(masked_logp(bc(g, S[i:i + 32768])[0], M[i:i + 32768]))
                V = torch.cat(vals)
                BCLP = torch.cat(bclp)
            adv = gae(cat["rew"], V.cpu().numpy(), cat["done"])
            ret = torch.from_numpy(adv).to(dev) + V
            ADV = torch.from_numpy((adv - adv.mean()) / (adv.std() + 1e-8)).to(dev)
            stats = {"pg": 0.0, "v": 0.0, "ent": 0.0, "kl_bc": 0.0, "clip": 0.0, "k": 0}
            train_actor = it >= CRITIC_WARMUP
            for ep in range(EPOCHS):
                perm = torch.randperm(n, device=dev)
                for i in range(0, n, MB):
                    b = perm[i:i + MB]
                    g = G[b].float() / scale
                    v = critic(g, S[b], GL[b])
                    lv = F.mse_loss(v, ret[b])
                    opt_c.zero_grad()
                    lv.backward()
                    nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                    opt_c.step()
                    logits, _ = actor(g, S[b])
                    lpa = masked_logp(logits, M[b])
                    lp = lpa.gather(1, A[b][:, None]).squeeze(1)
                    ratio = torch.exp(lp - LP[b])
                    pg = -torch.min(ratio * ADV[b], torch.clamp(ratio, 1 - CLIP, 1 + CLIP) * ADV[b]).mean()
                    p = lpa.exp()
                    ent = -(p * lpa).sum(1).mean()
                    kl = (p * (lpa - BCLP[b])).sum(1).mean()
                    if train_actor:
                        la = pg - C_ENT * ent + BETA_KL * kl
                        opt_a.zero_grad()
                        la.backward()
                        nn.utils.clip_grad_norm_(actor.parameters(), 0.5)
                        opt_a.step()
                    stats["pg"] += pg.item()
                    stats["v"] += lv.item()
                    stats["ent"] += ent.item()
                    stats["kl_bc"] += kl.item()
                    stats["clip"] += ((ratio - 1).abs() > CLIP).float().mean().item()
                    stats["k"] += 1
            k = max(1, stats.pop("k"))
            stats = {key: round(v / k, 5) for key, v in stats.items()}
            vs = [g for g in games if not g["selfplay"]]
            won = sum(1 for g in vs if g["winner"] == g["side"])
            lost = sum(1 for g in vs if g["winner"] not in (None, g["side"]))
            by_kind = {}
            for g in vs:
                w = by_kind.setdefault(g["tag"], [0, 0])
                w[0] += g["winner"] == g["side"]
                w[1] += 1
            rec = {"it": it + 1, "samples": n, "games": len(games), "won": won, "lost": lost,
                   "train_by_opp": {k.split("/")[-1]: f"{a}/{b}" for k, (a, b) in by_kind.items()},
                   "ate": float(np.mean([p["stats"]["ate"] for p in parts])),
                   "suicides": float(np.mean([p["stats"]["suicides"] for p in parts])),
                   "splits": float(np.mean([p["stats"]["splits"] for p in parts])),
                   "t_play": round(t_play, 1), "t_total": round(time.time() - t0, 1), **stats}
            if (it + 1) % CKPT_EVERY == 0:
                p = os.path.join(out, f"actor_{it + 1:04d}")
                torch.save(actor.state_dict(), p + ".pt")
                save_npz(actor, p + ".npz")
                torch.save(critic.state_dict(), os.path.join(out, "critic.pt"))
                pool_paths.append(p + ".npz")
            if (it + 1) % EVAL_EVERY == 0:                # greedy, fixed seeds, both sides: comparable over time
                save_npz(actor, cur)
                ev = [{"learner": cur, "learner_greedy": True, "opp": bc_path if o == "bc" else o, "opp_greedy": True,
                       "selfplay": False, "map": m, "seed": s, "side": side, "record": False, "tag": o}
                      for o in EVAL_OPPS for m in MAPS for s in (11, 12) for side in "AB"]
                res = pool.map(worker_game, ev, chunksize=1)
                for o in EVAL_OPPS:
                    rs = [g for g in res if g["tag"] == o]
                    key = "eval_" + o.split("/")[-1].replace(".exe", "")
                    rec[key] = f"{sum(1 for g in rs if g['winner'] == g['side'])}/{len(rs)}"
                    rec[key + "_by_map"] = {m: sum(1 for g in rs if g["map"] == m and g["winner"] == g["side"])
                                            for m in MAPS}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
