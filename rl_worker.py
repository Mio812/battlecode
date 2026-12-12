"""Worker side of rl_train.py (numpy only, no torch): play one game in the official engine and turn the learner's
decisions into training samples with rewards. Samples come grouped by dragon, each dragon's turns in order, with
done=True on its last turn - so GAE can run backwards over the concatenated arrays.

Reward per decision (dragon i, round t), all from the recording side's point of view:
  team (shared):  Phi(t+1) - Phi(t),  Phi = (our total length - theirs) / (ours + theirs + 10), handing over
                  between rounds 300 and 450 to (our longest - their longest) / (sum + 4) - round 500's decider
                  + the result (+1 win, -1 loss, 0 draw) in the last round
                  a dragon's last turn before it dies also carries the team's discounted return after that
  own:            +C_EAT per pearl it eats;  -C_DEATH per segment if it dies by accident (not its suicide action)
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import time  # noqa: E402

import numpy as np  # noqa: E402

GAMMA = 0.995
C_EAT = 0.01
C_DEATH = 0.01
N_GLOB = 8
_CACHE = {}


def _policy(path):
    import rl_env
    if path not in _CACHE:
        if len(_CACHE) > 12:
            _CACHE.clear()
        d = np.load(path)
        _CACHE[path] = rl_env.NumpyPolicy({k: d[k] for k in d.files})
    return _CACHE[path]


def build(r, side):
    rec = r["rec"][side]                          # (did, round, L, grid, scal, mask, action, logp)
    if not rec:
        return None
    k, kt = (0, 1) if side == "A" else (1, 0)
    T = r["rounds"]
    glob = r["glob"]

    def share(us, them, pad):
        return (us - them) / (us + them + pad)

    def phi_of(t, g):
        # material share early; from round 300 to 450 it hands over to the longest dragon's share, which is what
        # decides a game that reaches round 500 (scrims: 11 of 89 such games lost with more material)
        w = min(1.0, max(0.0, (t - 300) / 150.0))
        return (1 - w) * share(g[k], g[kt], 10.0) + w * share(g[4 + k], g[4 + kt], 4.0)

    phi = np.zeros(T + 2)
    gl_rows = np.zeros((T + 1, N_GLOB), np.float32)
    last = [0, 0, 0, 0, 0, 0]
    for t in range(T + 1):
        g = glob.get(t) or last
        last = g
        phi[t] = phi_of(t, g)
        gl_rows[t] = (g[k] / 200.0, g[kt] / 200.0, g[2 + k] / 64.0, g[2 + kt] / 64.0, g[4 + k] / 50.0,
                      g[4 + kt] / 50.0, t / 500.0, phi[t])
    fa, fb = r["final"][2], r["final"][3]
    fin = list(last)                              # after the last round: final totals, the last seen longest
    fin[0], fin[1] = fa, fb
    if fa == 0:
        fin[4] = 0
    if fb == 0:
        fin[5] = 0
    phi[T + 1] = phi_of(T + 1, fin)
    result = 0.0 if r["winner"] is None else (1.0 if r["winner"] == side else -1.0)
    r_team = phi[1:] - phi[:-1]
    r_team[T] += result
    G = np.zeros(T + 2)
    for t in range(T, -1, -1):
        G[t] = r_team[t] + GAMMA * G[t + 1]
    by = {}
    for i, x in enumerate(rec):
        by.setdefault(x[0], []).append(i)
    n = len(rec)
    rew = np.zeros(n, np.float32)
    done = np.zeros(n, bool)
    order = []
    ate = 0
    for did, idx in by.items():
        idx.sort(key=lambda i: rec[i][1])
        for j, i in enumerate(idx):
            _, t, L, _, _, _, a, _ = rec[i]
            rr = r_team[t]
            if j < len(idx) - 1:
                eat = rec[idx[j + 1]][2] - L + (2 if a == 4 else 0)
                if eat > 0:
                    rr += C_EAT * eat
                    ate += eat
            else:
                done[i] = True
                if did in r["deaths"]:
                    if a != 5:
                        rr -= C_DEATH * L
                    if t < T:
                        rr += GAMMA * G[t + 1]
            rew[i] = rr
        order.extend(idx)
    o = np.array(order)
    return {"grid": np.stack([rec[i][3] for i in o]).astype(np.uint8),
            "scal": np.stack([rec[i][4] for i in o]).astype(np.float32),
            "mask": np.stack([rec[i][5] for i in o]),
            "act": np.array([rec[i][6] for i in o], np.int8),
            "logp": np.array([rec[i][7] for i in o], np.float32),
            "rew": rew[o], "done": done[o],
            "glob": gl_rows[[rec[i][1] for i in o]],
            "stats": {"result": result, "ate": ate, "suicides": sum(1 for x in rec if x[6] == 5),
                      "splits": sum(1 for x in rec if x[6] == 4), "turns": n}}


def _proc(spec):
    """proc:EXE or proc:EXE|CWD (the bot reads params.txt from CWD) -> a ProcTeam."""
    import rl_env
    exe, _, cwd = spec[5:].partition("|")
    return rl_env.ProcTeam(exe, cwd or None)


def worker_game(task):
    """task: dict(learner=path or proc:..., opp=path or proc:..., opp_greedy, selfplay, map, seed, side, record)."""
    import rl_env
    t0 = time.perf_counter()
    rec = task.get("record", True)
    if task["learner"].startswith("proc:"):
        me, rec = _proc(task["learner"]), False
    else:
        lp = _policy(task["learner"])
        me = rl_env.Team(lp, greedy=task.get("learner_greedy", False), record=rec)
    if task.get("selfplay"):
        other = rl_env.Team(lp, greedy=False, record=rec)
    elif task["opp"].startswith("proc:"):          # one of our hand-written bots, one process per dragon
        other = _proc(task["opp"])
    else:
        other = rl_env.Team(_policy(task["opp"]), greedy=task.get("opp_greedy", True), record=False)
    a, b = (me, other) if task["side"] == "A" else (other, me)
    r = rl_env.play(task["map"], a, b, task["seed"])
    out = {k: task.get(k) for k in ("map", "seed", "side", "selfplay", "opp", "tag", "cand")}
    out.update({"winner": r["winner"], "rounds": r["rounds"], "final": r["final"], "turns": r["turns"],
                "secs": time.perf_counter() - t0, "g100": r["glob"].get(100)})
    if rec:
        out["parts"] = [p for p in (build(r, s) for s in "AB") if p is not None]
    return out


def worker_econ(task):
    """The opening economy of one game, stopped at END_ROUND: our share of the material then and our coverage
    (share of the map's pearl production inside our dragons' views, averaged over the rounds)."""
    import rl_env
    end = task.get("end", 150)
    me = _proc(task["learner"])
    other = _proc(task["opp"]) if task["opp"].startswith("proc:") else         rl_env.Team(_policy(task["opp"]), greedy=True)
    a, b = (me, other) if task["side"] == "A" else (other, me)
    r = rl_env.play(task["map"], a, b, task["seed"], max_round=end)
    k = 0 if task["side"] == "A" else 1
    g = r["glob"].get(end) or r["glob"].get(max(r["glob"]) if r["glob"] else 0) or [0, 0, 0, 0, 0, 0]
    us, them = g[k], g[1 - k]
    cov = (r.get("coverage") or {}).get(task["side"], 0.0)
    return {"cand": task.get("cand"), "tag": task.get("tag"), "map": task["map"], "side": task["side"],
            "seed": task["seed"], "share": us / (us + them) if us + them else 0.5, "cov": cov, "m_us": us,
            "m_them": them, "n_us": g[2 + k]}
