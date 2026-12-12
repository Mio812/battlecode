"""The endgame machine of each team on one map, from real ladder games: per 25-round window from FROM, per side
(means over the team's games): dragons alive and total length at the window start, the champion (longest dragon)
length, deaths of the other dragons (count / length), pearls the champion ate by origin (spawn / own drop / enemy
drop), pearls the other dragons ate (spawn / own drop / enemy drop), and the pearls of OUR drops that the enemy ate.

  python endgame_schedule.py MAP_NAME [--teams=A,B] [--min=10] [--from=250] DIR [DIR ...]
"""
import collections
import multiprocessing as mp
import statistics as st
import sys

from replay_state import events, turns
from top_econ import jobs_for

STEP = 25


def one(job):
    path, meta, start = job
    try:
        mt, _, _, evs = events(path)
        W = int(mt.split()[1])
        deaths = []
        team, length = {}, {}
        snap = {}                                   # window start -> side -> (dragons, total, champion)
        champ = {}                                  # (side, round) -> champion id
        rows = collections.defaultdict(dict)
        for t in turns(path, render_text=False, deaths=deaths):
            team[t.did] = t.team
            if t.round >= start:
                rows[t.round][t.did] = (t.team, t.length)
        for r, ds in rows.items():
            for side in "AB":
                mine = [(L, d) for d, (tm, L) in ds.items() if tm == side]
                if mine:
                    champ[(side, r)] = max(mine)[1]
                if (r - start) % STEP == 0:
                    snap.setdefault(r, {})[side] = (len(mine), sum(L for L, _ in mine), max(mine)[0] if mine else 0)
        win = lambda r: start + (r - start) // STEP * STEP
        acc = {s: collections.defaultdict(collections.Counter) for s in "AB"}
        for rnd, did, tm, L, cause, head, cur in deaths:
            if rnd < start or champ.get((tm, rnd)) == did:
                continue
            acc[tm][win(rnd)]["deaths"] += 1
            acc[tm][win(rnd)]["lost"] += L
        rnd, origin, dying, pending = -1, {}, None, []
        for ev in evs:
            k = ev[0]
            if k == "round":
                rnd = ev[1] if ev[1] is not None else rnd + 1
                dying, pending = None, []
            elif k == "death":
                dying = team.get(ev[1])
            elif k == "action":
                pending, dying = [], None
            elif k == "update":
                did, hd = ev[1], ev[3]
                hc = hd[1] * W + hd[0]
                for c, o in pending:
                    if c == hc and rnd >= start:
                        side = team.get(did)
                        role = "ch" if champ.get((side, rnd)) == did else "oth"
                        kind = "spawn" if o == "spawn" else ("own" if o == "drop:" + side else "enemy")
                        acc[side][win(rnd)][f"{role} {kind}"] += 1
                pending, dying = [], None
            elif k == "tile":
                c = ev[1][1] * W + ev[1][0]
                if ev[2]:
                    origin[c] = ("drop:" + dying) if dying else "spawn"
                else:
                    pending.append((c, origin.pop(c, "spawn")))
    except Exception:
        return None
    out = []
    for side in "AB":
        other = "B" if side == "A" else "A"
        out.append({"team": meta.get("team" + side), "won": (meta.get("winner") or "").upper() == side,
                    "snap": {r: s.get(side) for r, s in snap.items()},
                    "acc": {w: dict(c) for w, c in acc[side].items()},
                    "given": {w: acc[other][w].get("ch enemy", 0) + acc[other][w].get("oth enemy", 0)
                              for w in acc[other]}})
    return out


def main():
    args = sys.argv[1:]
    name = args[0]
    teams = next((a[8:].split(",") for a in args if a.startswith("--teams=")), None)
    mn = int(next((a[6:] for a in args if a.startswith("--min=")), 10))
    start = int(next((a[7:] for a in args if a.startswith("--from=")), 250))
    dirs = [a for a in args[1:] if not a.startswith("--")]
    jobs = [(p, m, start) for d in dirs for p, m in jobs_for(d) if m.get("map") == name]
    with mp.Pool(14) as pool:
        res = [x for r in pool.map(one, jobs, chunksize=4) if r for x in r]
    by = collections.defaultdict(list)
    for r in res:
        by[r["team"]].append(r)
    order = sorted(by, key=lambda t: -sum(r["won"] for r in by[t]) / len(by[t]))
    for tm in order:
        rs = by[tm]
        if (teams and tm not in teams) or len(rs) < mn:
            continue
        w = sum(r["won"] for r in rs) / len(rs)
        print(f"{tm} ({len(rs)} games, won {w:.0%}), means per game in each 25-round window:")
        print(f"   {'window':9s} {'drag':>4s} {'total':>5s} {'champ':>5s} | {'others died':>11s} | "
              f"{'champ ate spawn/own/enemy':>25s} | {'others ate spawn/own/enemy':>26s} | {'enemy ate our drops':>19s}")
        for w0 in range(start, 500, STEP):
            sn = [r["snap"].get(w0) for r in rs if r["snap"].get(w0)]
            if len(sn) < max(3, len(rs) // 3):
                continue
            a = [r["acc"].get(w0, {}) for r in rs]
            f = lambda k: sum(x.get(k, 0) for x in a) / len(rs)
            g = sum(r["given"].get(w0, 0) for r in rs) / len(rs)
            print(f"   r{w0}-{w0 + STEP - 1:<4d} {st.mean(s[0] for s in sn):4.0f} {st.mean(s[1] for s in sn):5.0f} "
                  f"{st.mean(s[2] for s in sn):5.1f} | {f('deaths'):4.1f}x {f('lost'):5.1f} | "
                  f"{f('ch spawn'):7.1f} {f('ch own'):7.1f} {f('ch enemy'):7.1f}  | "
                  f"{f('oth spawn'):7.1f} {f('oth own'):7.1f} {f('oth enemy'):7.1f}  | {g:10.1f}")


if __name__ == "__main__":
    main()
