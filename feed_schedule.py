"""Feeding schedule on the games of a list (LEDGER_FILE json): per 25-round window from 250, per side: length given
up in deliberate deaths ('no valid action'), pearls from own drops eaten by the champion (longest that round),
champion length at the window start (medians over games).

  LEDGER_FILE=loss_growth.json python feed_schedule.py
"""
import collections
import json
import os
import statistics as st

from replay_state import events, turns


def main():
    games = json.load(open(os.environ.get("LEDGER_FILE", "loss_growth.json"), encoding="utf-8"))
    sui = collections.defaultdict(list)
    fed = collections.defaultdict(list)
    ch = collections.defaultdict(list)
    for g in games:
        us = json.load(open(os.path.join(os.path.dirname(g["path"]), "index.json"), encoding="utf-8"))["us"]
        deaths = []
        team, longest = {}, collections.defaultdict(dict)
        for t in turns(g["path"], render_text=False, deaths=deaths):
            team[t.did] = t.team
            if t.round >= 250:
                cur = longest[t.round].get(t.team)
                if cur is None or t.length > cur[0]:
                    longest[t.round][t.team] = (t.length, t.did)
        mt, _, _, evs = events(g["path"])
        W = int(mt.split()[1])
        s_c = collections.Counter()
        f_c = collections.Counter()
        for rnd, did, tm, L, cause, head, cur in deaths:
            if rnd >= 250 and cause == "no valid action":
                s_c[("us" if tm == us else "them", (rnd - 250) // 25)] += L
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
                    side = team.get(did)
                    if c == hc and rnd >= 250 and o == "drop:" + str(side):
                        lg = longest[rnd].get(side)
                        if lg and lg[1] == did:
                            f_c[("us" if side == us else "them", (rnd - 250) // 25)] += 1
                pending, dying = [], None
            elif k == "tile":
                c = ev[1][1] * W + ev[1][0]
                if ev[2]:
                    origin[c] = ("drop:" + dying) if dying else "spawn"
                else:
                    pending.append((c, origin.pop(c, "spawn")))
        for who, side in (("us", us), ("them", "B" if us == "A" else "A")):
            for b in range(10):
                sui[(who, b)].append(s_c[(who, b)])
                fed[(who, b)].append(f_c[(who, b)])
                r0 = 250 + b * 25
                if longest.get(r0, {}).get(side):
                    ch[(who, b)].append(longest[r0][side][0])
    print(f"{len(games)} games; per 25-round window (means): suicided length / own drops eaten by the champion / champion length at start")
    for b in range(10):
        r0 = 250 + b * 25
        line = f"  r{r0}-{r0 + 24}: "
        for who in ("us", "them"):
            line += (f"{who}: {st.mean(sui[(who, b)]):5.1f} / {st.mean(fed[(who, b)]):4.1f} / "
                     f"{st.median(ch[(who, b)]) if ch[(who, b)] else 0:4.0f}    ")
        print(line)


if __name__ == "__main__":
    main()
