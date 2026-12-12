"""Paired local test of a foraging change: BASE and CAND parameter sets of our C++ bot play the very same games (map,
seed, side, opponent). Measured from each game's own replay (the local engine records every pearl countdown):
  - spawn attempts our bodies blocked (per 1000 of our segment-rounds), first 150 rounds
  - pearls we ate per dragon-round, first 150 rounds;  our material at round 150
  - result
The change is about our own economy, so these hardly depend on who the opponent is.

  python mech_eval.py BASE.json CAND.json [CAND2.json ...] [--seeds 4] [--maps m1,m2] [--opps o1 o2]
"""
import argparse
import collections
import json
import multiprocessing as mp
import os
import tempfile

import rl_env
from replay_state import events, turns
from rl_worker import _policy, _proc
from tune import write_params
from deadends import dead_ends
from mapdata_build import decode

_DEAD = {}


def dead_cells(map_name):
    if map_name not in _DEAD:
        _DEAD[map_name] = dead_ends(decode(os.path.join("maps", map_name + ".map")))
    return _DEAD[map_name]

MAPS = ["autarky", "default", "dilemma", "portals", "queen_of_spades", "schooltime", "slithery_fight", "trauma"]
END = 150


def spawn_rates(map_text):
    """TILE x y min_gap max_gap: a countdown is drawn from [min_gap, max_gap] -> about 2 / (min + max) per round."""
    W = int(map_text.split()[1])
    rates = {}
    for l in map_text.splitlines():
        p = l.split()
        if p and p[0] == "TILE" and len(p) >= 5 and int(p[3]) + int(p[4]) > 0:
            rates[int(p[2]) * W + int(p[1])] = 2.0 / (int(p[3]) + int(p[4]))
    return rates


def coverage(heads_by_round, us, rates, W, H):
    total = sum(rates.values()) or 1.0
    acc, n = 0.0, 0
    for rnd, lst in heads_by_round.items():
        cells = set()
        for team, h in lst:
            if team != us:
                continue
            hx, hy = h % W, h // W
            for dy in range(-3, 4):
                for dx in range(-3, 4):
                    cells.add(((hy + dy) % H) * W + (hx + dx) % W)
        acc += sum(rates.get(c, 0.0) for c in cells) / total
        n += 1
    return acc / max(1, n)


def analyse(path, us, local_map_text=None, map_name=None):
    snaps, seg = {}, [0]

    def hook(rnd, bodies, team, pearls):
        if rnd >= END:
            return
        occ = {}
        for did, cells in bodies.items():
            for c in cells:
                occ[c] = team[did]
            if team[did] == us:
                seg[0] += len(cells)
        snaps[rnd] = (occ, set(pearls))

    ate = dragon_rounds = m150 = 0
    fin = collections.defaultdict(list)             # the last round: (team) -> lengths
    last_round = -1
    late = collections.defaultdict(list)             # round >= 330: [(length, ate)] of our dragons
    longest = {}                                      # round >= 200: (length, did) of our longest dragon
    acts200 = {}
    heads_by_round = collections.defaultdict(list)
    deaths = []
    for t in turns(path, render_text=False, round_hook=hook, deaths=deaths):
        if t.round > last_round:
            last_round = t.round
            fin = collections.defaultdict(list)
        fin[t.team].append(t.length)
        if t.round >= 330 and t.team == us:
            late[t.round].append((t.length, t.ate or 0))
        if t.round >= 200 and t.team == us:
            if t.round not in longest or t.length > longest[t.round][0]:
                longest[t.round] = (t.length, t.did)
            if t.action == "split":
                acts200[(t.did, t.round)] = t.arg
        if t.round < END:
            heads_by_round[t.round].append((t.team, t.head))
        if t.team != us:
            continue
        if t.round < END:
            ate += t.ate or 0
            dragon_rounds += 1
        if t.round == END:
            m150 += t.length
    map_text, _, _, evs = events(path)
    W, Hm = int(map_text.split()[1]), int(map_text.split()[2])
    rnd, spawned, c = -1, set(), collections.Counter()
    spawn_list = []
    for ev in evs:
        if ev[0] == "round":
            rnd = ev[1] if ev[1] is not None else rnd + 1
            spawned = set()
            if rnd >= END:
                break
        elif ev[0] == "tile" and ev[2] and rnd >= 0:
            spawned.add(tuple(ev[1]))
        elif ev[0] == "countdown" and rnd >= 0:
            cell = ev[1][1] * W + ev[1][0]
            if tuple(ev[1]) in spawned:
                c["spawned"] += 1
                spawn_list.append((rnd, cell))
                continue
            occ, pearls = snaps.get(rnd, ({}, set()))
            c["old pearl" if cell in pearls else ("ours" if occ.get(cell) == us else
                                                   ("theirs" if cell in occ else "other"))] += 1
    cov = None
    if local_map_text:
        H = int(local_map_text.split()[2])
        cov = coverage(heads_by_round, us, spawn_rates(local_map_text), W, H)
    near2 = 0                                       # ladder: top teams 29.5%, us 22.5% (a dragon within 2 steps)
    for r, cell in spawn_list:
        cx, cy = cell % W, cell // W
        for tm, h in heads_by_round.get(r, []):
            if tm != us:
                continue
            dx, dy = abs(h % W - cx), abs(h // W - cy)
            if min(dx, W - dx) + min(dy, Hm - dy) <= 2:
                near2 += 1
                break
    died = collections.Counter(cause for rnd_, did, team, L, cause, head, cur in deaths if team == us and rnd_ < END)
    dead = dead_cells(map_name) if map_name else set()
    # champion resets: our longest dragon changes id and the new longest is 3+ shorter - how did the old one go?
    fate = {did: (rnd_, cause) for rnd_, did, team, L, cause, head, cur in deaths if team == us}
    resets = collections.Counter()
    reset_lost = 0
    dance = 0                                         # longest hands over after dying by 'wall' (split-reversal left 2)
    feedwin = collections.Counter()                   # our deliberate deaths ('no valid action'): length per 25 rounds
    for rnd_, did, team, L, cause, head, cur in deaths:
        if team == us and cause == "no valid action" and rnd_ >= 250:
            feedwin[(rnd_ - 250) // 50] += L
    champ_at = {r: (longest[r][0] if r in longest else 0) for r in (300, 350, 400, 450)}
    rs_ = sorted(longest)
    for a, b in zip(rs_, rs_[1:]):
        (la, da), (lb, db) = longest[a], longest[b]
        if da != db and lb < la:
            f0 = fate.get(da)
            if f0 and a <= f0[0] <= b and f0[1] == "wall":
                dance += 1
        if da != db and lb <= la - 3:
            reset_lost += la - lb
            f = fate.get(da)
            if f and a <= f[0] <= b:
                resets["died: " + f[1]] += 1
            elif any((da, r) in acts200 for r in range(a, b + 1)):
                resets["split"] += 1
            else:
                resets["other"] += 1
    lost = sum(L for rnd_, did, team, L, cause, head, cur in deaths if team == us and rnd_ < END)
    in_dead = sum(1 for rnd_, did, team, L, cause, head, cur in deaths if team == us and rnd_ < END and head in dead)
    long_deaths = collections.Counter(cause for rnd_, did, team, L, cause, head, cur in deaths
                                      if team == us and rnd_ >= 300 and L >= 10)
    their_long_headon = sum(1 for rnd_, did, team, L, cause, head, cur in deaths
                            if team != us and rnd_ >= 300 and L >= 10 and cause == "head-on")
    trade_them = sum(L for rnd_, did, team, L, cause, head, cur in deaths if team != us and cause == "head-on" and L >= 6)
    trade_us = sum(L for rnd_, did, team, L, cause, head, cur in deaths if team == us and cause == "head-on" and L >= 6)
    ctx = collections.Counter()                     # where our dragons die: length x surroundings (round before)
    for rnd_, did, team, L, cause, head, cur in deaths:
        if team != us or rnd_ >= END or head is None:
            continue
        hx, hy = head % W, head // W

        def near(c, k=2):
            dx, dy = abs(c % W - hx), abs(c // W - hy)
            return min(dx, W - dx) + min(dy, Hm - dy) <= k
        prev = heads_by_round.get(rnd_ - 1, [])
        en = any(near(h) for tm, h in prev if tm != us)
        al = sum(1 for tm, h in prev if tm == us and h != head and near(h))
        pe = any(near(c) for c in snaps.get(rnd_ - 1, ({}, set()))[1])
        lb = "L<=2" if L <= 2 else ("L3-5" if L <= 5 else "L6+")
        ctx[(lb, cause[:5], "enemy" if en else "-", "ally2+" if al >= 2 else ("ally1" if al else "-"),
             "pearl" if pe else "-")] += 1
    n150 = sum(1 for tm, h in heads_by_round.get(END - 1, []) if tm == us)
    return {"blocked_ours": c["ours"], "seg": seg[0], "spawned": c["spawned"], "ate": ate,
            "dragon_rounds": dragon_rounds, "m150": m150, "cov": cov, "near2": near2, "n_spawn": len(spawn_list),
            "n150": n150, "died": dict(died), "ctx": ctx, "lost": lost, "in_dead": in_dead,
            "end_round": last_round, "champ_ate": sum(max(v)[1] for v in late.values()),
            "others_ate": sum(sum(a for _, a in v) - max(v)[1] for v in late.values()), "long_deaths": long_deaths, "their_long_headon": their_long_headon, "trade_them": trade_them, "trade_us": trade_us, "resets": resets, "reset_lost": reset_lost, "dance": dance, "feedwin": feedwin, "champ_at": champ_at, "fin_long": max(fin.get(us, [0])), "fin_long_them": max(fin.get("B" if us == "A" else "A", [0])),
            "fin_total": sum(fin.get(us, [])), "fin_total_them": sum(fin.get("B" if us == "A" else "A", []))}


def game(task):
    me = _proc(task["me"])
    opp = _proc(task["opp"]) if task["opp"].startswith("proc:") else rl_env.Team(_policy(task["opp"]), greedy=True)
    a, b = (me, opp) if task["side"] == "A" else (opp, me)
    r = rl_env.play(task["map"], a, b, task["seed"], keep_replay=True)
    tmp = os.path.join(tempfile.mkdtemp(), "g.replay")
    open(tmp, "wb").write(r["replay"])
    m = analyse(tmp, task["side"], rl_env.load_map(task["map"])[0].decode(), task["map"])
    if task.get("keep"):                            # keep the replay for the ladder-analysis scripts (top_* format)
        d = os.path.join(task["keep"], task["cfg"])
        os.makedirs(d, exist_ok=True)
        gid = f"{task['map']}_{task['seed']}_{task['side']}_{os.path.basename(task['opp'].split('|')[0])}"
        open(os.path.join(d, gid + ".replay"), "wb").write(r["replay"])
        m["keep_gid"] = gid
    os.remove(tmp)
    m.update({k: task[k] for k in ("cfg", "map", "seed", "side", "opp")})
    m["won"] = r["winner"] == task["side"]
    m["draw"] = r["winner"] is None
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("cands", nargs="+")
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--seed0", type=int, default=6000)
    ap.add_argument("--maps", default=",".join(MAPS))
    ap.add_argument("--opps", nargs="*", default=["proc:rl_opp/v8bc.exe", "bc2_c.npz"])
    ap.add_argument("--workers", type=int, default=15)
    ap.add_argument("--deaths", action="store_true", help="where our dragons die (context breakdown vs base)")
    ap.add_argument("--keep", default=None, help="save every replay under KEEP/<cfg>/ with an index.json (top_* format)")
    a = ap.parse_args()
    cfgs = {}
    for name, path in [("base", a.base)] + [(os.path.splitext(os.path.basename(c))[0], c) for c in a.cands]:
        cfgs[name] = write_params(os.path.join("tune_runs", "_mech", name), json.load(open(path)))
    tasks = [{"cfg": name, "me": me, "opp": o, "map": m, "seed": a.seed0 + s, "side": side, "keep": a.keep}
             for name, me in cfgs.items() for o in a.opps for m in a.maps.split(",") for s in range(a.seeds)
             for side in "AB"]
    with mp.Pool(a.workers) as pool:
        res = pool.map(game, tasks, chunksize=1)
    if a.keep:
        names = {"autarky": "Autarky", "default": "Default", "devil": "Devil", "dilemma": "Prisoners Dilemma",
                 "portals": "Portals", "queen_of_spades": "Queen Of Spades", "schooltime": "Schooltime",
                 "slithery_fight": "Slithery Fight", "trauma": "Trauma", "trophy": "Trophy"}
        for name in cfgs:
            idx = {}
            for r in res:
                if r["cfg"] != name or "keep_gid" not in r:
                    continue
                me, opp = name, os.path.basename(r["opp"].split("|")[0]).replace("proc:", "")
                win = r["side"] if r["won"] else ("B" if r["side"] == "A" else "A")
                idx[r["keep_gid"]] = {"map": names.get(r["map"], r["map"]), "winner": None if r["draw"] else win.lower(),
                                      "teamA": me if r["side"] == "A" else opp, "teamB": opp if r["side"] == "A" else me,
                                      "teamAId": -1, "teamBId": -2}
            json.dump(idx, open(os.path.join(a.keep, name, "index.json"), "w", encoding="utf-8"), indent=0)
    by = {name: [r for r in res if r["cfg"] == name] for name in cfgs}
    for name, rs in by.items():
        seg = sum(r["seg"] for r in rs)
        dr = sum(r["dragon_rounds"] for r in rs)
        print(f"{name}: {len(rs)} games  won {sum(r['won'] for r in rs)}  "
              f"blocked by our bodies {1000 * sum(r['blocked_ours'] for r in rs) / max(1, seg):.1f} per 1000 seg-rounds  "
              f"ate per dragon-round {sum(r['ate'] for r in rs) / max(1, dr):.4f}  "
              f"material at 150 {sum(r['m150'] for r in rs) / len(rs):.1f}  "
              f"coverage {sum(r['cov'] for r in rs) / len(rs):.1%}  "
              f"near2 {sum(r['near2'] for r in rs) / max(1, sum(r['n_spawn'] for r in rs)):.1%}  "
              f"dragons@149 {sum(r['n150'] for r in rs) / len(rs):.1f}  lost/game {sum(r['lost'] for r in rs) / len(rs):.1f}  "
              f"dead-end deaths/game {sum(r['in_dead'] for r in rs) / len(rs):.1f}  deaths/game " +
              ",".join(f"{k[:5]}:{sum(r['died'].get(k, 0) for r in rs) / len(rs):.1f}"
                       for k in ("head-on", "wall", "other body", "self", "no valid action")) + "  "
              f"spawned in view of all {sum(r['spawned'] for r in rs) / len(rs):.0f}/game", flush=True)
        print(f"   head-on trade (length of 6+ dragons lost, per game): theirs {sum(r['trade_them'] for r in rs) / len(rs):.1f}  "
              f"ours {sum(r['trade_us'] for r in rs) / len(rs):.1f}", flush=True)
        full = [r for r in rs if r["end_round"] >= 499]
        if full:
            print(f"   round-500 games {len(full)}: won {sum(r['won'] for r in full)}  longest us {sum(r['fin_long'] for r in full) / len(full):.1f} "
                  f"them {sum(r['fin_long_them'] for r in full) / len(full):.1f}  total us {sum(r['fin_total'] for r in full) / len(full):.0f} "
                  f"them {sum(r['fin_total_them'] for r in full) / len(full):.0f}  lost with more total: "
                  f"{sum(1 for r in full if not r['won'] and r['fin_total'] > r['fin_total_them'])}  "
                  f"our longest ate in rounds 330-499 {sum(r['champ_ate'] for r in full) / len(full):.1f} "
                  f"(the others {sum(r['others_ate'] for r in full) / len(full):.1f})", flush=True)
            rz = sum((r["resets"] for r in full), collections.Counter())
            fw = sum((r["feedwin"] for r in full), collections.Counter())
            print("   our deliberate feeding (length) per 50 rounds from 250: " +
                  " ".join(f"r{250 + 50 * b}:{fw[b] / len(full):.0f}" for b in range(5)) +
                  "   champion at " + " ".join(f"r{c}:{sum(r['champ_at'][c] for r in full) / len(full):.1f}"
                                               for c in (300, 350, 400, 450)), flush=True)
            print(f"   longest dragon handed over after dying by 'wall' (rounds 200+) per round-500 game: "
                  f"{sum(r['dance'] for r in full) / len(full):.1f}", flush=True)
            print(f"   champion resets (longest drops 3+ with a new id, rounds 200+) per round-500 game: "
                  f"{sum(rz.values()) / len(full):.2f}, length lost {sum(r['reset_lost'] for r in full) / len(full):.1f}: " +
                  ", ".join(f"{k} {v / len(full):.2f}" for k, v in rz.most_common()), flush=True)
            ld = sum((r["long_deaths"] for r in full), collections.Counter())
            print("   our deaths of length >= 10 after round 300, per round-500 game: " +
                  ", ".join(f"{k} {v / len(full):.2f}" for k, v in ld.most_common()) +
                  f";  THEIR 10+ dragons killed by head-on after 300: {sum(r['their_long_headon'] for r in full) / len(full):.2f}", flush=True)
    if a.deaths:
        tot = {name: sum((r["ctx"] for r in rs), collections.Counter()) for name, rs in by.items()}
        for name in cfgs:
            if name == "base":
                continue
            diff = sorted(set(tot["base"]) | set(tot[name]), key=lambda k: -abs(tot[name][k] - tot["base"][k]))
            print(f"deaths {name} vs base (per game; length, cause, enemy head / ally heads / pearl within 2):")
            for k in diff[:12]:
                print(f"   {' '.join(k):40s} {tot['base'][k] / len(by['base']):5.2f} -> {tot[name][k] / len(by[name]):5.2f}")
            for part, idx in (("length", 0), ("enemy", 2), ("ally", 3), ("pearl", 4)):
                agg = lambda t: collections.Counter({v: sum(n for k, n in t.items() if k[idx] == v) for v in {k[idx] for k in t}})
                ab, an = agg(tot["base"]), agg(tot[name])
                print(f"   by {part}: " + "  ".join(f"{v} {ab[v] / len(by['base']):.1f}->{an[v] / len(by[name]):.1f}"
                                                 for v in sorted(set(ab) | set(an))))
    key = lambda r: (r["opp"], r["map"], r["seed"], r["side"])
    B = {key(r): r for r in by["base"]}
    for name in cfgs:
        if name == "base":
            continue
        up = sum(1 for r in by[name] if r["won"] and not B[key(r)]["won"])
        dn = sum(1 for r in by[name] if not r["won"] and B[key(r)]["won"])
        print(f"paired {name}: won {up} games base lost, lost {dn} games base won")
        per_map = collections.defaultdict(lambda: [0, 0, 0.0, 0])
        for r in by[name]:
            b = B[key(r)]
            pm = per_map[r["map"]]
            pm[0] += r["won"]
            pm[1] += b["won"]
            pm[2] += r["m150"] - b["m150"]
            pm[3] += 1
        print("   " + "  ".join(f"{m[:8]} {wb}->{wc} ({dm / n:+.0f})" for m, (wc, wb, dm, n) in sorted(per_map.items())))


if __name__ == "__main__":
    main()
