"""How do teams get their dead dragons' pearls into their champion? From real ladder games, every death of a side's
NON-champion dragon in rounds FROM-499, bucketed by the distance from the dying dragon's head to the side's champion
head at that moment (and whether the drop lies ahead of the champion - within 45 degrees of its heading): how many
pearls it dropped, and who ate them in the end - the champion, another dragon of the side, the enemy, nobody - and
how many rounds the champion took. Per team; our games too.

  python delivery_study.py MAP_NAME [--teams=A,B] [--min=10] [--from=300] DIR [DIR ...]
"""
import collections
import multiprocessing as mp
import statistics as st
import sys

from replay_state import events, turns
from top_econ import jobs_for

BUCKETS = ((0, 1, "<=1"), (2, 2, "2"), (3, 4, "3-4"), (5, 8, "5-8"), (9, 999, "9+"))


def tor(a, b, W, H):
    ax, ay, bx, by = a % W, a // W, b % W, b // W
    dx, dy = abs(ax - bx), abs(ay - by)
    return min(dx, W - dx) + min(dy, H - dy)


def one(job):
    path, meta, start = job
    try:
        mt, _, _, evs = events(path)
        W, H = int(mt.split()[1]), int(mt.split()[2])
        team, heads, length = {}, {}, {}
        champ = {}                                  # (side, round) -> (id, head, facing move vector)
        prevhead = {}
        rows = collections.defaultdict(dict)
        for t in turns(path, render_text=False):
            team[t.did] = t.team
            if t.round >= start - 1:
                rows[t.round][t.did] = (t.team, t.length, t.head, prevhead.get(t.did))
            prevhead[t.did] = t.head
        for r, ds in rows.items():
            for side in "AB":
                mine = [(L, d, h, ph) for d, (tm, L, h, ph) in ds.items() if tm == side]
                if mine:
                    L, d, h, ph = max(mine)
                    champ[(side, r)] = (d, h, ph)
        # pearls: created by a death (tile appears while `dying` is set) -> who eats them
        rnd, dying_side, dying_info, pending = -1, None, None, []
        origin = {}                                 # cell -> (side, bucket, ahead, round)
        stats = {s: collections.defaultdict(collections.Counter) for s in "AB"}
        delays = {s: collections.defaultdict(list) for s in "AB"}
        for ev in evs:
            k = ev[0]
            if k == "round":
                rnd = ev[1] if ev[1] is not None else rnd + 1
                dying_side, dying_info, pending = None, None, []
            elif k == "death":
                did = ev[1]
                dying_side, dying_info = team.get(did), None
                if dying_side and rnd >= start:
                    ch = champ.get((dying_side, rnd))
                    if ch and ch[0] != did:
                        # the dying dragon's head: its last seen head this round or last round
                        hd = rows.get(rnd, {}).get(did, rows.get(rnd - 1, {}).get(did, (None, None, None)))[2]
                        if hd is not None:
                            dd = tor(hd, ch[1], W, H)
                            b = next(lbl for lo, hi, lbl in BUCKETS if lo <= dd <= hi)
                            ahead = False
                            if ch[2] is not None and ch[2] != ch[1]:
                                hx, hy = ch[1] % W, ch[1] // W
                                px, py = ch[2] % W, ch[2] // W
                                vx, vy = (hx - px), (hy - py)
                                if abs(vx) > 1: vx = -1 if vx > 0 else 1
                                if abs(vy) > 1: vy = -1 if vy > 0 else 1
                                ox, oy = hd % W - hx, hd // W - hy
                                if abs(ox) > W // 2: ox -= W if ox > 0 else -W
                                if abs(oy) > H // 2: oy -= H if oy > 0 else -H
                                ahead = (ox * vx + oy * vy) > 0 and (ox * vx + oy * vy) >= max(abs(ox * vy - oy * vx), 0)
                            dying_info = (b, ahead)
                            stats[dying_side][b]["deaths"] += 1
                            if ahead:
                                stats[dying_side][b]["ahead"] += 1
            elif k == "action":
                pending, dying_side, dying_info = [], None, None
            elif k == "update":
                did, hd = ev[1], ev[3]
                hc = hd[1] * W + hd[0]
                for c, o in pending:
                    if c == hc and o is not None:
                        side, b, ahead, r0 = o
                        eater = team.get(did)
                        ch = champ.get((eater, rnd))
                        if eater == side:
                            who = "champ" if ch and ch[0] == did else "own"
                        else:
                            who = "enemy"
                        stats[side][b][who] += 1
                        if who == "champ":
                            delays[side][b].append(rnd - r0)
                pending, dying_side, dying_info = [], None, None
            elif k == "tile":
                c = ev[1][1] * W + ev[1][0]
                if ev[2]:
                    if dying_side and dying_info is not None and rnd >= start:
                        origin[c] = (dying_side, dying_info[0], dying_info[1], rnd)
                        stats[dying_side][dying_info[0]]["pearls"] += 1
                    else:
                        origin.pop(c, None)
                else:
                    pending.append((c, origin.pop(c, None)))
    except Exception as exc:
        return None
    out = []
    for side in "AB":
        out.append({"team": meta.get("team" + side), "won": (meta.get("winner") or "").upper() == side,
                    "stats": {b: dict(c) for b, c in stats[side].items()},
                    "delays": {b: v for b, v in delays[side].items()}})
    return out


def main():
    args = sys.argv[1:]
    name = args[0]
    teams = next((a[8:].split(",") for a in args if a.startswith("--teams=")), None)
    mn = int(next((a[6:] for a in args if a.startswith("--min=")), 10))
    start = int(next((a[7:] for a in args if a.startswith("--from=")), 300))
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
        n = len(rs)
        print(f"{tm} ({n} games, won {sum(r['won'] for r in rs) / n:.0%}), rounds {start}+, per game; deaths of "
              f"non-champion dragons by distance to the champion's head")
        print(f"   {'dist':5s} {'deaths':>6s} {'ahead':>6s} {'pearls':>6s} | eaten by: {'champion':>8s} {'own':>6s} "
              f"{'enemy':>6s} {'left':>6s} | champion delay (median rounds)")
        tot = collections.Counter()
        for lo, hi, b in BUCKETS:
            c = collections.Counter()
            ds = []
            for r in rs:
                c.update(r["stats"].get(b, {}))
                ds += r["delays"].get(b, [])
            tot.update(c)
            p = max(1, c["pearls"])
            left = c["pearls"] - c["champ"] - c["own"] - c["enemy"]
            print(f"   {b:5s} {c['deaths'] / n:6.1f} {c['ahead'] / n:6.1f} {c['pearls'] / n:6.1f} |           "
                  f"{c['champ'] / p:8.0%} {c['own'] / p:6.0%} {c['enemy'] / p:6.0%} {left / p:6.0%} | "
                  f"{st.median(ds) if ds else float('nan'):.0f}")
        p = max(1, tot["pearls"])
        print(f"   {'all':5s} {tot['deaths'] / n:6.1f} {tot['ahead'] / n:6.1f} {tot['pearls'] / n:6.1f} |           "
              f"{tot['champ'] / p:8.0%} {tot['own'] / p:6.0%} {tot['enemy'] / p:6.0%}   -> champion ate "
              f"{tot['champ'] / n:.1f} of them per game")


if __name__ == "__main__":
    main()
