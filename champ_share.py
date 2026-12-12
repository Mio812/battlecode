"""Round-500 games of our ladder battles: per map, champion length / team total / champion share at checkpoints,
medians, for us and them.

  python champ_share.py DIR [DIR ...]
"""
import collections
import json
import os
import statistics as st
import sys

from replay_state import turns

CK = (250, 300, 350, 400, 450, 499)


def main():
    per_map = collections.defaultdict(lambda: collections.defaultdict(list))
    for b in sys.argv[1:]:
        idx = json.load(open(os.path.join(b, "index.json"), encoding="utf-8"))
        us = idx["us"]
        for gid, g in idx["games"].items():
            p = os.path.join(b, gid + ".replay")
            if not os.path.exists(p):
                continue
            by = collections.defaultdict(lambda: collections.defaultdict(list))
            last = 0
            for t in turns(p, render_text=False):
                last = max(last, t.round)
                if t.round in CK:
                    by[t.round][t.team].append(t.length)
            if last < 499:
                continue
            for c in CK:
                for side, who in ((us, "us"), ("B" if us == "A" else "A", "them")):
                    ls = by[c][side]
                    if ls:
                        per_map[g["map"]][(who, c)].append((max(ls), sum(ls), len(ls)))
    for m, d in sorted(per_map.items()):
        n = len(d.get(("us", 499), []))
        print(f"== {m} ({n} round-500 games)")
        for who in ("us", "them"):
            cells = []
            for c in CK:
                xs = d.get((who, c), [])
                if xs:
                    cells.append(f"r{c}: {st.median(x[0] for x in xs):4.0f}/{st.median(x[1] for x in xs):4.0f} "
                                 f"({st.median(x[0] / max(1, x[1]) for x in xs):4.0%})")
            print(f"   {who:4s} " + "  ".join(cells))


if __name__ == "__main__":
    main()
