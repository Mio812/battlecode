"""Opening economy of our ladder games, from their replays (first 150 rounds): pearls eaten per dragon-round, coverage
(share of the map's pearl production - published spawn gaps - inside our dragons' 7x7 views), our share of the
material at round 150, our dragons then, and the result. Plus each opponent's median CPU points per turn - the API
no longer shows opponents' submissions, so a changed CPU profile is the hint that they changed bots.

  python ladder_econ.py LABEL=BATTLE,BATTLE,... [LABEL=...]      (battles under our_replays/, we are side A/B there)
"""
import collections
import json
import multiprocessing as mp
import os
import statistics as st
import sys

from mech_positions import spawn_events, tdist
from replay_state import events, turns

END = 150


def rates_of(map_name):
    p = os.path.join("maps_ladder", map_name.lower().replace(" ", "_") + ".map")
    rates, W = {}, None
    for line in open(p, encoding="utf-8"):
        q = line.split()
        if q and q[0] == "MAP":
            W = int(q[1])
        elif q and q[0] == "TILE" and len(q) >= 5 and int(q[3]) + int(q[4]) > 0:
            rates[int(q[2]) * W + int(q[1])] = 2.0 / (int(q[3]) + int(q[4]))
    return rates


def one(job):
    path, us, won, map_name, opp = job
    map_text, _, _, _ = events(path)
    W, H = int(map_text.split()[1]), int(map_text.split()[2])
    rates = rates_of(map_name)
    total = sum(rates.values()) or 1.0
    heads = collections.defaultdict(list)
    heads_them = collections.defaultdict(list)
    ate = dr = m150_us = m150_them = n150 = 0
    cpu_them = []
    for t in turns(path, render_text=False):
        if t.team != us and t.instr:
            cpu_them.append(t.instr)
        if t.round > END:
            continue
        if t.team == us:
            if t.round < END:
                ate += t.ate or 0
                dr += 1
                heads[t.round].append(t.head)
            else:
                m150_us += t.length
                n150 += 1
        else:
            if t.round < END:
                heads_them[t.round].append(t.head)
            else:
                m150_them += t.length
    cov = 0.0
    for rnd, hs in heads.items():
        cells = set()
        for h in hs:
            hx, hy = h % W, h // W
            for dy in range(-3, 4):
                for dx in range(-3, 4):
                    cells.add(((hy + dy) % H) * W + (hx + dx) % W)
        cov += sum(rates.get(c, 0.0) for c in cells) / total
    _, _, _, sp = spawn_events(path)                # pearls spawning (not death drops), first 150 rounds
    near_us = sum(1 for r, c in sp if any(tdist(h, c, W, H) <= 2 for h in heads.get(r, [])))
    near_them = sum(1 for r, c in sp if any(tdist(h, c, W, H) <= 2 for h in heads_them.get(r, [])))
    return {"near_us": near_us, "near_them": near_them, "n_spawn": len(sp), "map": map_name, "opp": opp, "won": won, "ate_rate": ate / max(1, dr), "cov": cov / max(1, len(heads)),
            "share150": m150_us / (m150_us + m150_them) if m150_us + m150_them else 0.5, "n150": n150,
            "cpu_them": st.median(cpu_them) if cpu_them else 0}


def jobs_for(battles):
    out = []
    for b in battles:
        idx = json.load(open(os.path.join("our_replays", b, "index.json"), encoding="utf-8"))
        for gid, g in idx["games"].items():
            p = os.path.join("our_replays", b, gid + ".replay")
            if os.path.exists(p):
                out.append((p, idx["us"], bool(g.get("we_won")), g["map"], idx["opponent"]))
    return out


def main():
    rounds = [a.split("=", 1) for a in sys.argv[1:]]
    res = {}
    with mp.Pool(14) as pool:
        for label, ids in rounds:
            res[label] = pool.map(one, jobs_for(ids.split(",")))
    for label, rs in res.items():
        n = len(rs)
        print(f"{label}: {n} games  won {sum(r['won'] for r in rs)}  ate/dragon-round {st.mean(r['ate_rate'] for r in rs):.4f}  "
              f"coverage {st.mean(r['cov'] for r in rs):.1%}  share@150 {st.mean(r['share150'] for r in rs):.3f}  "
              f"dragons@150 {st.mean(r['n150'] for r in rs):.1f}  near2 us {sum(r['near_us'] for r in rs) / max(1, sum(r['n_spawn'] for r in rs)):.1%} "
              f"them {sum(r['near_them'] for r in rs) / max(1, sum(r['n_spawn'] for r in rs)):.1%}")
        cpu = collections.defaultdict(list)
        for r in rs:
            cpu[r["opp"]].append(r["cpu_them"])
        print("   opponent CPU/turn (median of games): " +
              ", ".join(f"{o[:12]} {st.median(v) / 1e6:.1f}M" for o, v in sorted(cpu.items())))
    if len(res) == 2:
        (la, ra), (lb, rb) = res.items()
        key = lambda r: (r["opp"], r["map"])
        A = {key(r): r for r in ra}
        pairs = [(A[key(r)], r) for r in rb if key(r) in A]
        if pairs:
            print(f"paired {la} -> {lb} ({len(pairs)} games): wins {sum(a['won'] for a, _ in pairs)} -> "
                  f"{sum(b['won'] for _, b in pairs)}; ate/dragon-round {st.mean(b['ate_rate'] - a['ate_rate'] for a, b in pairs):+.4f}; "
                  f"coverage {st.mean(b['cov'] - a['cov'] for a, b in pairs):+.1%}; "
                  f"share@150 {st.mean(b['share150'] - a['share150'] for a, b in pairs):+.3f}")
            per = collections.defaultdict(list)
            for a, b in pairs:
                per[a["map"]].append((a, b))
            for m, ps in sorted(per.items()):
                print(f"   {m:18s} wins {sum(a['won'] for a, _ in ps)}->{sum(b['won'] for _, b in ps)}  "
                      f"share@150 {st.mean(a['share150'] for a, _ in ps):.2f}->{st.mean(b['share150'] for _, b in ps):.2f}")


if __name__ == "__main__":
    main()
