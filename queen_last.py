"""The queen's own view of its fatal decisions: play the pool with a config (zero net, every queen decision logged with
all candidates' hand scores and features), then for each queen death print what the queen chose at its last 1-3
decisions vs the alternatives: hand score, area (f6*60), trapped (f7), enemy heads adjacent (f8) / at 2 (f9),
threat count (f10), ally heads adjacent (f11), dead end (f13), nearest enemy head (f28*6).

  python queen_last.py NAME BASE.json [KEY=V ...]     (env LEARN_MAPS, LEARN_OPPS, QL_SEEDS)
"""
import collections
import json
import multiprocessing as mp
import os
import sys

import learn_train as LT

SEEDS = int(os.environ.get("QL_SEEDS", 2))


def spec(name, base, extra):
    cfg = json.load(open(base))
    cfg.update(extra)
    d = os.path.join("learn_runs", "ql_" + name)
    os.makedirs(d, exist_ok=True)
    from tune import FIXED
    p = {**FIXED, **cfg, "LEARN_MODE": 1, "LEARN_SCALE": 0, "LEARN_LOGP": 0, "LEARN_MINL": 999, "LEARN_QUEEN": 1,
         "LEARN_LOGP_QUEEN": 1.0, "LEARN_LOGP_LONG": 0}
    with open(os.path.join(d, "params.txt"), "w") as f:
        for k, v in p.items():
            f.write(f"{k} {v}\n")
    w = os.path.join(d, "learn_w.txt")
    if os.path.exists(w):
        os.remove(w)
    return "proc:" + LT.EXE + "|" + os.path.abspath(d)


def cands(line):
    x = line.split()
    rnd, did, n, k = int(x[0]), int(x[1]), int(x[2]), int(x[3])
    out = []
    pos = 5
    for i in range(n):
        d, v = int(x[pos]), float(x[pos + 1])
        f = [float(t) for t in x[pos + 2:pos + 2 + LT.LK]]
        out.append({"d": d, "v": v, "f": f, "chosen": i == k})
        pos += 2 + LT.LK
    return rnd, did, out


def fmt(c):
    f = c["f"]
    kind = "ATT" if f[1] > 0.5 else ("POR" if f[2] > 0.5 else "   ")
    return (f"{'*' if c['chosen'] else ' '}{'NESW'[c['d']]} v{c['v']:9.0f} {kind} area{f[6] * 60:3.0f}{' TRAP' if f[7] > .5 else '     '}"
            f" e1 {f[8] * 2:.0f} e2 {f[9] * 2:.0f} thr {f[10] * 2:.0f} a1 {f[11] * 2:.0f}{' DEAD' if f[13] > .5 else '     '}"
            f" near {f[28] * 6:.0f}")


def main():
    name, base = sys.argv[1], sys.argv[2]
    extra = {}
    for kv in sys.argv[3:]:
        k, v = kv.split("=")
        extra[k] = float(v) if "." in v else int(v)
    sp = spec(name, base, extra)
    tasks = [{"me": sp, "opp": o, "map": m, "seed": 71000 + s, "side": side}
             for o in LT.OPPS for m in LT.MAPS for s in range(SEEDS) for side in "AB"]
    with mp.Pool(LT.WORKERS) as pool:
        res = [g for g in pool.map(LT.play, tasks, chunksize=1) if "error" not in g]
    stats = collections.Counter()
    print(f"{len(res)} games")
    for g in res:
        q = 0 if g["side"] == "A" else 1
        dd = g["deaths"].get(q)
        if dd is None:
            stats["alive"] += 1
            continue
        lines = [cands(l) for l in g["logs"] if int(l.split()[1]) == q]
        if not lines:
            continue
        last = lines[-1]
        ch = next(c for c in last[2] if c["chosen"])
        alts = [c for c in last[2] if not c["chosen"]]
        better = [c for c in alts if c["f"][7] < 0.5 and c["f"][1] < 0.5 and c["f"][6] * 60 >= 4 and c["f"][10] == 0]
        key = (dd[1], "chosen trapped" if ch["f"][7] > 0.5 else "chosen open",
               "had a safe-looking alternative" if better else "no safe-looking alternative")
        stats[key] += 1
        if stats[("shown", dd[1])] < 4 and dd[0] >= 10:
            stats[("shown", dd[1])] += 1
            print(f"\n{g['map']} {g['side']} {g['opp'][-22:]} queen died r{dd[0]} {dd[1]}; last decisions:")
            for rnd, did, cs in lines[-3:]:
                print(f"   r{rnd}: " + "\n          ".join(fmt(c) for c in cs))
    print()
    for k, v in sorted(stats.items(), key=lambda kv: -kv[1]):
        if k[0] != "shown":
            print(f"  {v:4d}  {k}")


if __name__ == "__main__":
    main()
