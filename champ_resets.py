"""Champion resets in our ladder games: from round 200, our longest dragon changes id and the new longest is 3+
shorter. How did the old champion go (died: cause and whose move, split, other)? Also the same for the opponent.

  python champ_resets.py DIR [DIR ...]      (our_replays/<battle> dirs)
"""
import collections
import json
import os
import sys

from replay_state import turns


def main():
    tot = {"us": collections.Counter(), "them": collections.Counter()}
    lost = collections.Counter()
    n = 0
    for d in sys.argv[1:]:
        idx = json.load(open(os.path.join(d, "index.json"), encoding="utf-8"))
        us = idx["us"]
        for gid in idx["games"]:
            p = os.path.join(d, gid + ".replay")
            if not os.path.exists(p):
                continue
            deaths = []
            longest = {"A": {}, "B": {}}
            splits = set()
            team = {}
            last = 0
            for t in turns(p, render_text=False, deaths=deaths):
                team[t.did] = t.team
                last = max(last, t.round)
                if t.round >= 200:
                    cur = longest[t.team].get(t.round)
                    if cur is None or t.length > cur[0]:
                        longest[t.team][t.round] = (t.length, t.did)
                    if t.action == "split":
                        splits.add((t.did, t.round))
            if last < 499:
                continue
            n += 1
            fate = {did: (rnd, cause, cur) for rnd, did, tm, L, cause, head, cur in deaths}
            for side in "AB":
                who = "us" if side == us else "them"
                rs = sorted(longest[side])
                for a, b in zip(rs, rs[1:]):
                    (la, da), (lb, db) = longest[side][a], longest[side][b]
                    if da != db and lb <= la - 3:
                        lost[who] += la - lb
                        f = fate.get(da)
                        if f and a <= f[0] <= b:
                            mover = "own" if f[2] == da else ("mate" if team.get(f[2]) == side else "enemy")
                            key = f"died {f[1]} ({mover} move)"
                        elif any((da, r) in splits for r in range(a, b + 1)):
                            key = "split"
                        else:
                            key = "other"
                        tot[who][key] += 1
    print(f"{n} round-500 games; champion resets per game (rounds 200+) and length lost in them")
    for who in ("us", "them"):
        s = sum(tot[who].values())
        print(f"  {who}: {s / max(1, n):.2f} resets, {lost[who] / max(1, n):.1f} length lost: " +
              ", ".join(f"{k} {v / max(1, n):.2f}" for k, v in tot[who].most_common()))


if __name__ == "__main__":
    main()
