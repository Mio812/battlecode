"""Compare whole configurations on the same fixed held-out games (opponents v24 / v23, 15 maps, seeds, both sides):
win rate, our long dragons killed head-on per game, our CHAMPION killed head-on per game, and how often the queen rule
decided (our queen alive at the end). Each config = a base json + KEY=VALUE overrides; every config also runs with
LEARN_MODE 1, a zero net and full logging of long dragons (behaviour unchanged) so the metrics can be read.

  python eval_cfg.py name=base.json[,KEY=V,...] [name=...]
"""
import json
import multiprocessing as mp
import os
import sys

import learn_train as LT
import learn_fit as LF
import learn_eval as LE

SEEDS = tuple(int(x) for x in os.environ.get("EVAL_SEEDS", "71000,71001,71002").split(","))


def spec_for(name, base, extra):
    cfg = json.load(open(base))
    extra = dict(extra)
    wfile = extra.pop("WFILE", None)                # a learned net: copied in, and LEARN_* keys may then be set
    d = os.path.join("learn_runs", "cfg_" + name)
    os.makedirs(d, exist_ok=True)
    from tune import FIXED
    p = {**FIXED, **cfg, "LEARN_MODE": 1, "LEARN_TEMP": 60, "LEARN_SCALE": 0, "LEARN_LOGP": 0, "LEARN_MINL": 10,
         "LEARN_LOGP_LONG": 1.0}
    p.update(extra)
    with open(os.path.join(d, "params.txt"), "w") as f:
        for k, v in p.items():
            f.write(f"{k} {v}\n")
    w = os.path.join(d, "learn_w.txt")
    if wfile:
        with open(wfile) as a, open(w, "w") as b:
            b.write(a.read())
    elif os.path.exists(w):
        os.remove(w)
    return "proc:" + LT.EXE + "|" + os.path.abspath(d)


def value(v):
    for t in (int, float):
        try:
            return t(v)
        except ValueError:
            pass
    return v


def summary(g):
    """one game, compact: lengths by round, queens, deaths of our long dragons / champion by cause, evasions"""
    us = 0 if g["side"] == "A" else 1
    T = g["T"]
    snap = {}
    for rnd in (100, 200, 300, 350, 400, 450, 475, T):
        x = g["glob"].get(rnd) or g["glob"].get(max(r for r in g["glob"] if r <= rnd))
        snap[rnd] = [x[us], x[1 - us], x[2 + us], x[3 - us], x[4 + us], x[5 - us]]   # M, N, Lmax: us, them
    longs, champs = set(), set()
    for line in g["logs"]:
        x = line.split()
        n, k = int(x[2]), int(x[3])
        longs.add(int(x[1]))
        if float(x[5 + k * (2 + LT.LK) + 2 + 25]) > 0.5:
            champs.add(int(x[1]))
    ad = g["all_deaths"]
    return {"map": g["map"], "seed": g["seed"], "side": g["side"], "opp": g["opp"], "res": g["res"], "T": T,
            "snap": snap, "our_q": us not in ad, "their_q": (1 - us) not in ad,
            "long_deaths": {d: ad[d][:2] for d in longs if d in ad}, "champs": sorted(champs),
            "evs": g["evs"],
            "early_deaths": dict(__import__("collections").Counter(
                why for did, (rnd, why, tm) in ad.items() if tm == g["side"] and rnd < 150 and did not in (0, 1)))}


def main():
    confs = []
    for a in sys.argv[1:]:
        name, _, rest = a.partition("=")
        parts = rest.split(",")
        extra = {}
        for kv in parts[1:]:
            k, v = kv.split("=")
            extra[k] = value(v)
        confs.append((name, parts[0], extra))
    out = {}
    with mp.Pool(LT.WORKERS) as pool:
        for name, base, extra in confs:
            spec = spec_for(name, base, extra)
            tasks = [{"me": spec, "opp": o, "map": m, "seed": s, "side": side, "full": True}
                     for o in LT.OPPS for m in LT.MAPS for s in SEEDS for side in "AB"]
            res = [g for g in pool.map(LT.play, tasks, chunksize=1) if "error" not in g]
            with open(os.path.join("learn_runs", "cfg_" + name, "games.json"), "w") as f:
                json.dump([summary(g) for g in res], f)
            n = max(1, len(res))
            out[name] = {"win": round(sum(g["res"] == 1 for g in res) / n, 4), "games": len(res),
                         "longH": round(sum(LF.long_headon(g) for g in res) / n, 3),
                         "champH": round(sum(LE.champ_headon(g) for g in res) / n, 3)}
            print(name, json.dumps(out[name]), flush=True)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
