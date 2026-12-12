"""Which of our dragons block spawns, and doing what? Local games of a config vs opponents; for every spawn attempt
our body blocked in the first 150 rounds: the blocking segment's index (0 = head), the dragon's length, and whether
the dragon was circling (its last 10 heads all within 3 steps of the current one)."""
import collections
import json
import multiprocessing as mp
import os
import sys
import tempfile

import rl_env
from replay_state import events, turns
from rl_worker import _policy, _proc
from tune import write_params

END = 150


def tdist(a, b, W, H):
    ax, ay, bx, by = a % W, a // W, b % W, b // W
    dx, dy = abs(ax - bx), abs(ay - by)
    return min(dx, W - dx) + min(dy, H - dy)


def analyse(path, us):
    map_text, _, _, evs = events(path)
    W, H = int(map_text.split()[1]), int(map_text.split()[2])
    snaps = {}
    heads = collections.defaultdict(dict)

    def hook(rnd, bodies, team, pearls):
        if rnd >= END:
            return
        occ = {}
        for did, cells in bodies.items():
            for i, c in enumerate(cells):
                occ[c] = (team[did], did, i, len(cells))
        snaps[rnd] = (occ, set(pearls))

    for t in turns(path, render_text=False, round_hook=hook):
        if t.round < END:
            heads[t.did][t.round] = t.head
    rnd, spawned, out = -1, set(), collections.Counter()
    for ev in evs:
        if ev[0] == "round":
            rnd = ev[1] if ev[1] is not None else rnd + 1
            spawned = set()
            if rnd >= END:
                break
        elif ev[0] == "tile" and ev[2] and rnd >= 0:
            spawned.add(tuple(ev[1]))
        elif ev[0] == "countdown" and rnd >= 0 and tuple(ev[1]) not in spawned:
            cell = ev[1][1] * W + ev[1][0]
            occ, pearls = snaps.get(rnd, ({}, set()))
            o = occ.get(cell)
            if cell in pearls or o is None or o[0] != us:
                continue
            _, did, idx, L = o
            h = heads[did]
            cur = h.get(rnd - 1)
            past = [h.get(r) for r in range(rnd - 11, rnd - 1) if h.get(r) is not None]
            circling = cur is not None and len(past) >= 8 and all(tdist(p, cur, W, H) <= 3 for p in past)
            seg = "head" if idx == 0 else ("tail" if idx == L - 1 else ("neck" if idx <= 2 else "mid"))
            lb = "L2-3" if L <= 3 else ("L4-7" if L <= 7 else "L8+")
            out[(seg, lb, "circling" if circling else "moving")] += 1
    return out


def game(task):
    me = _proc(task["me"])
    opp = _proc(task["opp"]) if task["opp"].startswith("proc:") else rl_env.Team(_policy(task["opp"]), greedy=True)
    a, b = (me, opp) if task["side"] == "A" else (opp, me)
    r = rl_env.play(task["map"], a, b, task["seed"], keep_replay=True)
    tmp = os.path.join(tempfile.mkdtemp(), "g.replay")
    open(tmp, "wb").write(r["replay"])
    out = analyse(tmp, task["side"])
    os.remove(tmp)
    return out


def main():
    cfg = write_params(os.path.join("tune_runs", "_mech", "who"), json.load(open(sys.argv[1])))
    maps = ["autarky", "default", "portals", "schooltime", "slithery_fight", "trauma"]
    tasks = [{"me": cfg, "opp": o, "map": m, "seed": 6000 + s, "side": side}
             for o in ("proc:rl_opp/v8bc.exe", "bc2_c.npz") for m in maps for s in range(2) for side in "AB"]
    with mp.Pool(15) as pool:
        res = pool.map(game, tasks, chunksize=1)
    tot = collections.Counter()
    for r in res:
        tot.update(r)
    n = sum(tot.values())
    print(f"{len(res)} games, {n} spawn attempts blocked by our bodies (first {END} rounds)")
    for dim, idx in (("segment", 0), ("length", 1), ("state", 2)):
        c = collections.Counter()
        for k, v in tot.items():
            c[k[idx]] += v
        print(f"  by {dim}: " + ", ".join(f"{k} {v / n:.0%}" for k, v in c.most_common()))
    print("  top combinations: " + ", ".join(f"{'/'.join(k)} {v / n:.0%}" for k, v in tot.most_common(6)))


if __name__ == "__main__":
    main()
