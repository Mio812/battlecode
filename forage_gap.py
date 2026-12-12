"""Foraging gap: in the opponent's own situations, how often do they step toward a pearl within reach, and how
often would our bot? Disagreements are grouped by what else was around (enemy heads, allies, our length).

  python forage_gap.py BOT REPLAY [REPLAY ...]      (the side analysed is the opponent's: index.json 'us' is ours)
"""
import collections
import json
import os
import sys

from obsfeat import features, parse_block
from shadow import Shadow, action_of
from replay_state import game_info, turns


def main():
    bot = sys.argv[1]
    sh = Shadow(bot)
    tot = collections.Counter()
    why = collections.Counter()
    for path in sys.argv[2:]:
        idx = json.load(open(os.path.join(os.path.dirname(path), "index.json"), encoding="utf-8"))
        them = "B" if idx["us"].upper() == "A" else "A"
        info = game_info(path)
        W, H = info["W"], info["H"]
        by = {}
        for t in turns(path):
            if t.team == them:
                by.setdefault(t.did, []).append(t)
        for did, ts in by.items():
            ours = sh.run(did, them, W, H, [t.text for t in ts])
            for t, o in zip(ts, ours):
                if t.round > 150 or t.action != "move" or not t.arg or t.arg[0] not in "NESW":
                    continue
                f = features(parse_block(t.text, W, H), did, them)
                if f["pearl_d"] is None or f["pearl_d"] > 3:
                    continue
                d_them = "NESW".index(t.arg[0])
                a = action_of(o)
                d_ours = "NESW".index(a[1][0]) if a and a[0] == "move" else None
                tp = [x["to_pearl"] for x in f["dirs"]]
                tot["cases"] += 1
                tot["them_to_pearl"] += tp[d_them]
                if d_ours is not None:
                    tot["ours_to_pearl"] += tp[d_ours]
                else:
                    tot["ours_split"] += 1
                if tp[d_them] and (d_ours is None or not tp[d_ours]):
                    dd = f["dirs"][d_them]
                    tags = []
                    if f["d_eh"] is not None and f["d_eh"] <= 2:
                        tags.append("enemy head <=2")
                    if dd["eh_adj"]:
                        tags.append("pearl step next to enemy head")
                    if dd["ah_adj"] or f["n_ah"]:
                        tags.append("ally head near")
                    if dd["area"] < f["L"] + 1:
                        tags.append("pearl step looks cramped")
                    if f["units"] < 4:
                        tags.append("units<4")
                    if d_ours is None:
                        tags.append("we split instead")
                    why[" & ".join(tags) or "no obvious reason"] += 1
    n = max(1, tot["cases"])
    print(f"pearl within 3 steps, rounds 0-150: {tot['cases']} situations")
    print(f"  they step toward it {tot['them_to_pearl'] / n:.0%}, we would {tot['ours_to_pearl'] / n:.0%} "
          f"(we would split {tot['ours_split'] / n:.0%})")
    print("  when they go for it and we would not:")
    for k, v in why.most_common(12):
        print(f"    {v:5d}  {k}")


if __name__ == "__main__":
    main()
