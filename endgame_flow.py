"""Where does our material go in the last rounds of the games we lost on the champion? For a class of lost games
(from loss_analysis.json), rounds FROM..499, per side: pearls eaten by the champion (the longest dragon each round)
by origin (spawn / own drop / enemy drop), eaten by the others, length lost in deaths (feeders: 'no valid action'),
how far our dying dragons were from our champion's head, champion length at FROM and at the end.

  python endgame_flow.py CLASS [FROM]      (CLASS "all500" = every game that reached round 499, "all" = every game
                                           that reached FROM)
"""
import collections
import os
import json
import statistics as st
import sys

from mech_positions import tdist
from replay_state import events, turns


def one(r, start):
    path = r["path"]
    idx_us = None
    mt, _, _, evs = events(path)
    W, H = int(mt.split()[1]), int(mt.split()[2])
    deaths = []
    team = {}
    rows = collections.defaultdict(list)
    for t in turns(path, render_text=False, deaths=deaths):
        team[t.did] = t.team
        if t.round >= start:
            rows[t.round].append((t.team, t.did, t.head, t.length))
    return W, H, evs, deaths, team, rows


def main():
    cls, start = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 350
    games = [g for g in json.load(open(os.environ.get("LEDGER_FILE", "loss_analysis.json"), encoding="utf-8"))
             if (cls == "all500" and g.get("last", 0) >= 499) or (cls == "all" and g.get("last", 0) >= start)
             or g["cls"] == cls]
    agg = {"us": collections.Counter(), "them": collections.Counter()}
    dist = {"us": collections.Counter(), "them": collections.Counter()}
    chs = {"us": [], "them": []}
    for g in games:
        us = json.load(open(os.path.join(os.path.dirname(g["path"]), "index.json"), encoding="utf-8"))["us"]
        W, H, evs, deaths, team, rows = one(g, start)
        side_of = {"us": us, "them": "B" if us == "A" else "A"}
        champ = {}
        for rr, lst in rows.items():
            for who, side in side_of.items():
                mine = [x for x in lst if x[0] == side]
                if mine:
                    champ[(who, rr)] = max(mine, key=lambda x: x[3])
        for who in ("us", "them"):
            a = champ.get((who, start))
            b = champ.get((who, 499)) or champ.get((who, max([k[1] for k in champ if k[0] == who], default=start)))
            if a and b:
                chs[who].append((a[3], b[3]))
        # eating by origin, from the event stream (pearl removed then the eater's head update)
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
                        who = "us" if side == us else "them"
                        ch = champ.get((who, rnd))
                        role = "champion" if ch and ch[1] == did else "others"
                        kind = "spawn" if o == "spawn" else ("own drop" if o == "drop:" + side else "enemy drop")
                        agg[who][(role, kind)] += 1
                pending, dying = [], None
            elif k == "tile":
                c = ev[1][1] * W + ev[1][0]
                if ev[2]:
                    origin[c] = ("drop:" + dying) if dying else "spawn"
                else:
                    pending.append((c, origin.pop(c, "spawn")))
        for rnd_, did, tm, L, cause, head, cur in deaths:
            if rnd_ < start:
                continue
            who = "us" if tm == us else "them"
            agg[who][("lost", cause)] += L
            ch = champ.get((who, rnd_))
            if ch and ch[1] != did and head is not None:
                d = tdist(head, ch[2], W, H)
                dist[who]["<=2" if d <= 2 else ("3-6" if d <= 6 else "7+")] += 1
    n = len(games)
    print(f"{n} games of class '{cls}', rounds {start}-499, per game:")
    for who in ("us", "them"):
        a = agg[who]
        ch = chs[who]
        print(f"  {who}: champion {st.median(x[0] for x in ch):.0f} -> {st.median(x[1] for x in ch):.0f} (medians)")
        print(f"      champion ate: " + ", ".join(f"{k} {a[('champion', k)] / n:.1f}" for k in ("spawn", "own drop", "enemy drop")) +
              f";  others ate: " + ", ".join(f"{k} {a[('others', k)] / n:.1f}" for k in ("spawn", "own drop", "enemy drop")))
        lost = {k[1]: v for k, v in a.items() if k[0] == "lost"}
        print(f"      length lost in deaths: " + ", ".join(f"{k} {v / n:.1f}" for k, v in sorted(lost.items(), key=lambda kv: -kv[1])))
        dd = dist[who]
        tot = sum(dd.values()) or 1
        print(f"      where the others died, distance to the champion's head: " +
              ", ".join(f"{k} {dd[k] / tot:.0%}" for k in ("<=2", "3-6", "7+")))


if __name__ == "__main__":
    main()
