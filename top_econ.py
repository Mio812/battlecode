"""How do the current top teams play their first 150 rounds, measured from public replays, per team (both sides of
every game): pearls eaten per dragon-round, a dragon within 2 steps when a pearl spawns (near2), deaths per game by
cause and by length, dragons alive at round 150, material share at 150, result.

  python top_econ.py DIR [DIR ...]            (DIR/index.json from top_collect.py, or our_replays/<battle> dirs)
"""
import collections
import json
import multiprocessing as mp
import os
import sys

from deadends import dead_ends
from mapdata_build import decode
from mech_positions import spawn_events, tdist

_DEAD = {}


def dead_cells(display_name):
    f = os.path.join("maps_ladder", str(display_name).lower().replace(" ", "_") + ".map")
    if f not in _DEAD:
        _DEAD[f] = dead_ends(decode(f)) if os.path.exists(f) else set()
    return _DEAD[f]
from replay_state import turns

END = 150


def one(job):
    path, meta = job
    deaths = []
    heads = {"A": collections.defaultdict(list), "B": collections.defaultdict(list)}
    ate = collections.Counter()
    dr = collections.Counter()
    m150 = collections.Counter()
    n150 = collections.Counter()
    splits = {"A": [], "B": []}                    # (parent length, split argument) of every split
    suicides = collections.Counter()
    try:
        for t in turns(path, render_text=False, deaths=deaths):
            if t.round > END:
                break
            if t.round < END:
                if t.action == "split":
                    splits[t.team].append((t.length, t.arg))
                elif t.action == "suicide":
                    suicides[t.team] += 1
                ate[t.team] += t.ate or 0
                dr[t.team] += 1
                heads[t.team][t.round].append(t.head)
            else:
                m150[t.team] += t.length
                n150[t.team] += 1
        _, W, H, sp = spawn_events(path)
    except Exception as exc:                      # a replay we cannot read
        return None
    out = {}
    for side in "AB":
        near = sum(1 for r, c in sp if any(tdist(h, c, W, H) <= 2 for h in heads[side].get(r, [])))
        died = collections.Counter()
        dead = dead_cells(meta["map"])
        lost = 0
        for rnd, did, team, L, cause, head, cur in deaths:
            if team == side and rnd < END:
                lost += L
                died[cause] += 1
                if head in dead:
                    died["deadend"] += 1
                    died["deadend_lost"] += L
                if L >= 3 and head is not None:       # where do the costly (length 3+) dragons die?
                    other = "B" if side == "A" else "A"
                    en = any(tdist(h, head, W, H) <= 2 for h in heads[other].get(rnd - 1, []))
                    al = any(h != head and tdist(h, head, W, H) <= 2 for h in heads[side].get(rnd - 1, []))
                    died["mid:" + ("enemy" if en else ("ally" if al else "alone")) + ":" + cause] += 1
                died["L<=2" if L <= 2 else ("L3-5" if L <= 5 else "L6+")] += 1
        tot = m150["A"] + m150["B"]
        out[side] = {"team": meta["team" + side + "Id"], "name": meta["team" + side], "map": meta["map"],
                     "won": meta["winner"] == side.lower(), "ate": ate[side], "dr": dr[side], "near": near,
                     "n_spawn": len(sp), "died": dict(died), "n150": n150[side],
                     "share150": m150[side] / tot if tot else 0.5, "splits": splits[side], "lost": lost, "m150": m150[side],
                     "suicides": suicides[side]}
    return out


def jobs_for(d):
    ip = os.path.join(d, "index.json")
    idx = json.load(open(ip, encoding="utf-8"))
    if "games" in idx:                            # one of our battles: our_replays/<battle>/index.json
        us = idx["us"]
        them = "B" if us == "A" else "A"
        for gid, g in idx["games"].items():
            p = os.path.join(d, gid + ".replay")
            if os.path.exists(p):
                meta = {"map": g["map"], "winner": ("a" if (g.get("we_won") == (us == "A")) else "b"),
                        "team" + us + "Id": 939, "team" + us: "Z-A",
                        "team" + them + "Id": idx.get("opponentId", -1), "team" + them: idx["opponent"]}
                yield p, meta
        return
    for gid, g in idx.items():
        p = os.path.join(d, gid + ".replay")
        if os.path.exists(p):
            yield p, g


def main():
    args = sys.argv[1:]
    only = None
    if args and args[0].startswith("--map="):
        only = args[0][6:].lower()
        args = args[1:]
    jobs = [j for d in args for j in jobs_for(d)]
    if only:
        jobs = [(p, m) for p, m in jobs if str(m.get("map", "")).lower() == only]
    with mp.Pool(14) as pool:
        res = [r for r in pool.map(one, jobs, chunksize=4) if r]
    per = collections.defaultdict(list)
    for r in res:
        for side in "AB":
            per[(r[side]["team"], r[side]["name"])].append(r[side])
    rows = []
    for (tid, name), rs in per.items():
        n = len(rs)
        if n < (2 if only else 8):
            continue
        died = collections.Counter()
        for r in rs:
            died.update(r["died"])
        rows.append((sum(r["won"] for r in rs) / n, tid, name, n, rs, died))
    rows.sort(key=lambda x: -x[0])
    print(f"{len(res)} games; teams with >= 8 games (first {END} rounds; deaths per game)")
    print(f"{'team':24s} {'games':>5s} {'win':>5s} {'ate/dr':>7s} {'near2':>6s} {'dr@150':>6s} {'share':>6s} "
          f"{'deaths':>6s} {'L<=2':>5s} {'L3-5':>5s} {'L6+':>5s} {'head':>5s} {'wall':>5s} {'body':>5s} {'self':>5s} "
          f"{'split':>5s} {'@len':>5s} {'arg':>5s} {'suic':>5s}")
    for w, tid, name, n, rs, died in rows:
        dr = sum(r["dr"] for r in rs)
        tot_d = sum(died[k] for k in ("head-on", "wall", "other body", "self", "no valid action"))
        print(f"{str(name)[:18]:18s}{tid:>6} {n:5d} {w:5.2f} {sum(r['ate'] for r in rs) / max(1, dr):7.4f} "
              f"{sum(r['near'] for r in rs) / max(1, sum(r['n_spawn'] for r in rs)):6.1%} "
              f"{sum(r['n150'] for r in rs) / n:6.1f} {sum(r['share150'] for r in rs) / n:6.3f} {tot_d / n:6.1f} "
              f"{died['L<=2'] / n:5.1f} {died['L3-5'] / n:5.1f} {died['L6+'] / n:5.1f} {died['head-on'] / n:5.1f} "
              f"{died['wall'] / n:5.1f} {died['other body'] / n:5.1f} {died['self'] / n:5.1f} "
              f"{sum(len(r['splits']) for r in rs) / n:5.1f} "
              f"{sum(a for r in rs for a, _ in r['splits']) / max(1, sum(len(r['splits']) for r in rs)):5.2f} "
              f"{sum((b or 0) for r in rs for _, b in r['splits']) / max(1, sum(len(r['splits']) for r in rs)):5.2f} "
              f"{sum(r['suicides'] for r in rs) / n:5.1f}")
    print("length-3+ deaths per game by surroundings (a head within 2 the round before) and cause:")
    for w, tid, name, n, rs, died in rows:
        parts = collections.Counter()
        for k, v in died.items():
            if k.startswith("mid:"):
                _, ctx, cause = k.split(":")
                parts[ctx] += v
                parts[ctx + ":" + cause[:5]] += v
        print(f"   {str(name)[:18]:18s} " + "  ".join(
            f"{ctx} {parts[ctx] / n:4.1f} (" + ",".join(f"{c} {parts[ctx + ':' + c] / n:.1f}" for c in ("head-", "wall", "other", "self")) + ")"
            for ctx in ("enemy", "ally", "alone")))
    print("deaths inside dead-end branches per game (and length lost there):")
    for w, tid, name, n, rs, died in rows:
        print(f"   {str(name)[:18]:18s} {died['deadend'] / n:5.1f}  lost {died['deadend_lost'] / n:5.1f}")
    print("material per game (first 150 rounds): eaten - lost in deaths = change;  material at 150")
    for w, tid, name, n, rs, died in rows:
        e = sum(r["ate"] for r in rs) / n
        l_ = sum(r["lost"] for r in rs) / n
        print(f"   {str(name)[:18]:18s} eaten {e:6.1f}  lost {l_:6.1f}  change {e - l_:+6.1f}  "
              f"material@150 {sum(r['m150'] for r in rs) / n:6.1f}  dragon-rounds {sum(r['dr'] for r in rs) / n:6.0f}")
    lens = collections.defaultdict(collections.Counter)
    for w, tid, name, n, rs, died in rows:
        for r in rs:
            for a, b in r["splits"]:
                lens[name][(a, b)] += 1
    for w, tid, name, n, rs, died in rows:
        tot = sum(lens[name].values()) or 1
        print(f"   {str(name)[:18]:18s} split (length, arg): " +
              "  ".join(f"{k[0]},{k[1]}:{v / tot:.0%}" for k, v in lens[name].most_common(6)))


if __name__ == "__main__":
    main()
