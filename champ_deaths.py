"""When our longest dragon dies late in a game, what was going on? For the games of a class in LEDGER_FILE (as in
champ_ledger.py), rounds FROM+: every death of the side's longest dragon, with its cause, its length, the margin to
the side's second-longest dragon, how many dragons the side had, and the side's total length. Summary per side by
cause x margin (0-1 = a near-tie, the next one takes over at once; 2-4; 5+ = a real champion lost), then the
real-champion losses of US listed game by game.

  LEDGER_FILE=loss_v21.json python champ_deaths.py CLASS [FROM] [--list]
"""
import collections
import json
import os
import sys

from replay_state import turns


def main():
    cls = sys.argv[1]
    start = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].isdigit() else 300
    show = "--list" in sys.argv
    games = [g for g in json.load(open(os.environ.get("LEDGER_FILE", "loss_analysis.json"), encoding="utf-8"))
             if (cls == "all500" and g.get("last", 0) >= 499) or (cls == "all" and g.get("last", 0) >= start)
             or g["cls"] == cls]
    summ = {"us": collections.Counter(), "them": collections.Counter()}
    lost = {"us": collections.Counter(), "them": collections.Counter()}
    rows_out = []
    for g in games:
        us = json.load(open(os.path.join(os.path.dirname(g["path"]), "index.json"), encoding="utf-8"))["us"]
        deaths = []
        snap = collections.defaultdict(dict)          # round -> did -> (team, length)
        for t in turns(g["path"], render_text=False, deaths=deaths):
            if t.round >= start - 1:
                snap[t.round][t.did] = (t.team, t.length)
        for rnd, did, tm, L, cause, head, cur in deaths:
            if rnd < start:
                continue
            prev = snap.get(rnd, {})
            side = [(v[1], d) for d, v in prev.items() if v[0] == tm]
            if not side:
                continue
            side.sort(reverse=True)
            if side[0][1] != did:
                continue                              # not the longest dragon of its side this round
            second = side[1][0] if len(side) > 1 else 0
            m = L - second
            mb = "0-1" if m <= 1 else ("2-4" if m <= 4 else "5+")
            who = "us" if tm == us else "them"
            summ[who][(cause, mb)] += 1
            lost[who][(cause, mb)] += m
            if who == "us" and m >= 5:
                rows_out.append((os.path.basename(g["path"]), g["map"], g["opp"], rnd, cause, L, second, len(side),
                                 sum(v for v, _ in side)))
    n = len(games)
    print(f"{n} games of class '{cls}', rounds {start}+: deaths of the side's LONGEST dragon, per game")
    for who in ("us", "them"):
        print(f"  {who}:")
        causes = sorted({c for c, _ in summ[who]}, key=lambda c: -sum(v for (cc, _), v in summ[who].items() if cc == c))
        for c in causes:
            cells = []
            for mb in ("0-1", "2-4", "5+"):
                k = (c, mb)
                cells.append(f"margin {mb}: {summ[who][k] / n:4.2f}x (-{lost[who][k] / n:4.1f})")
            print(f"    {c:16s} " + "   ".join(cells))
    if show:
        print("\nour real-champion losses (margin 5+): game, map, opponent, round, cause, length, next, dragons, total")
        for r in rows_out:
            print("  ", *r)


if __name__ == "__main__":
    main()
