"""Test endgame principles across ALL teams (not hand-picked winners), from real ladder games. Per side of every game
that reached round 499 on the growth maps: dragons alive at 400, champion (longest) at 300/400/499, champion growth
in 400-499, pearls from own drops the champion ate in 300-499, and total length at 300 and 499. Then:
  (1) sides grouped by dragons alive at 400 and by champion growth 400-499 -> win rate (the round-500 winner is the
      longer longest dragon), per map;
  (2) per team (>= MIN games on the map): these numbers and the win rate, sorted by win rate.

  python endgame_principles.py [--maps=Schooltime,Slithery Fight,...] [--min=15] DIR [DIR ...]
"""
import collections
import multiprocessing as mp
import statistics as st
import sys

from replay_state import events, turns
from top_econ import jobs_for

GROWTH = ("Schooltime", "Slithery Fight", "Trauma", "Portals", "Autarky")


def one(job):
    path, meta = job
    try:
        mt, _, _, evs = events(path)
        W = int(mt.split()[1])
        team = {}
        rows = collections.defaultdict(dict)
        last = 0
        for t in turns(path, render_text=False):
            team[t.did] = t.team
            last = max(last, t.round)
            if t.round >= 300:
                rows[t.round][t.did] = (t.team, t.length)
        if last < 499:
            return None
        champ = {}
        for r, ds in rows.items():
            for side in "AB":
                mine = [(L, d) for d, (tm, L) in ds.items() if tm == side]
                if mine:
                    champ[(side, r)] = max(mine)
        own = collections.Counter()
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
                    if c == hc and rnd >= 300:
                        side = team.get(did)
                        ch = champ.get((side, rnd))
                        if ch and ch[1] == did and o == "drop:" + side:
                            own[side] += 1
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
    c400 = {}
    for side in "AB":
        mine = [L for d, (tm, L) in rows.get(400, {}).items() if tm == side]
        c400[side] = max(mine) if mine else 0
    for side in "AB":
        def at(r, f):
            ds = rows.get(r, {})
            mine = [L for d, (tm, L) in ds.items() if tm == side]
            return f(mine) if mine else 0
        out.append({"team": meta.get("team" + side), "map": meta.get("map"),
                    "won": (meta.get("winner") or "").upper() == side,
                    "d400": at(400, len), "c300": at(300, max), "c400": at(400, max), "c499": at(499, max),
                    "t300": at(300, sum), "t499": at(499, sum), "own": own[side],
                    "opp400": c400["B" if side == "A" else "A"]})
    return out


def main():
    args = sys.argv[1:]
    maps = next((a[7:].split(",") for a in args if a.startswith("--maps=")), list(GROWTH))
    mn = int(next((a[6:] for a in args if a.startswith("--min=")), 15))
    dirs = [a for a in args if not a.startswith("--")]
    jobs = [(p, m) for d in dirs for p, m in jobs_for(d) if m.get("map") in maps]
    with mp.Pool(14) as pool:
        res = [x for r in pool.map(one, jobs, chunksize=4) if r for x in r]
    for mp_name in maps:
        rs = [r for r in res if r["map"] == mp_name]
        if not rs:
            continue
        print(f"\n{mp_name}: {len(rs)} sides of round-500 games")
        for key, edges, label in (("d400", (0, 10, 20, 30, 45, 99), "dragons alive at 400"),
                                  ("g", (-99, 5, 10, 15, 20, 99), "champion growth 400-499")):
            cells = []
            for lo, hi in zip(edges, edges[1:]):
                sel = [r for r in rs if lo <= (r["c499"] - r["c400"] if key == "g" else r[key]) < hi]
                if sel:
                    cells.append(f"[{lo},{hi}): {len(sel)} sides win {sum(r['won'] for r in sel) / len(sel):.0%}")
            print(f"  by {label}: " + " | ".join(cells))
        ahead = [r for r in rs if r["c400"] > r["opp400"]]
        cells = []
        for lo, hi in ((-99, 10), (10, 20), (20, 99)):
            sel = [r for r in ahead if lo <= r["c499"] - r["c400"] < hi]
            if sel:
                cells.append(f"grew [{lo},{hi}): {len(sel)} win {sum(r['won'] for r in sel) / len(sel):.0%}")
        if ahead:
            print(f"  champion AHEAD at 400: {len(ahead)} sides win {sum(r['won'] for r in ahead) / len(ahead):.0%};  "
                  + " | ".join(cells))
        by = collections.defaultdict(list)
        for r in rs:
            by[r["team"]].append(r)
        rows = []
        for tm, xs in by.items():
            if len(xs) < mn:
                continue
            m = lambda k: st.median(x[k] for x in xs)
            rows.append((sum(x["won"] for x in xs) / len(xs), tm, len(xs), m("d400"), m("c300"), m("c400"), m("c499"),
                         st.median(x["c499"] - x["c400"] for x in xs), st.mean(x["own"] for x in xs), m("t300"),
                         m("t499")))
        print(f"  {'team':22s} {'n':>3s} {'win':>4s} | {'drag@400':>8s} | champ 300/400/499 | {'grow 400-499':>12s} | "
              f"{'own drops eaten 300-499':>23s} | total 300/499")
        for w, tm, n, d4, c3, c4, c9, g, own, t3, t9 in sorted(rows, key=lambda x: -x[0]):
            print(f"  {str(tm)[:22]:22s} {n:3d} {w:4.0%} | {d4:8.0f} | {c3:5.0f} {c4:5.0f} {c9:5.0f} | {g:12.0f} | "
                  f"{own:23.1f} | {t3:5.0f} {t9:5.0f}")


if __name__ == "__main__":
    main()
