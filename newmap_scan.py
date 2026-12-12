"""How do the top teams play given maps (e.g. newly added ones)? endgame_scan + combat_scan over top_replays games
on those maps; prints how games end, winners' longest dragon, numbers, splits, champion birth.

  python newmap_scan.py "Portals" "Slithery Fight"
"""
import collections
import json
import multiprocessing as mp
import os
import statistics as st
import sys

import combat_scan
import endgame_scan


def one(g):
    p = os.path.join("top_replays", g + ".replay")
    return g, endgame_scan.scan(p), combat_scan.scan(p)


def med(x):
    return st.median(x) if x else None


def main():
    wanted = sys.argv[1:]
    idx = json.load(open("top_replays/index.json", encoding="utf-8"))
    games = [g for g, r in idx.items() if r["map"] in wanted]
    with mp.Pool(12) as pool:
        res = pool.map(one, games)
    json.dump([[g, e, c] for g, e, c in res], open("newmap_scan.json", "w", encoding="utf-8"), ensure_ascii=False)
    for name in wanted:
        rs = [(g, e, c) for g, e, c in res if idx[g]["map"] == name and "error" not in e and "error" not in c]
        ends = collections.Counter(e["end"] for g, e, c in rs)
        wl, ll, a100, a300, splits, cs, first, born, att = [], [], [], [], [], collections.Counter(), [], [], []
        for g, e, c in rs:
            w = e["winner"]
            for side, t in e["teams"].items():
                fl = (t["final"] or {}).get("longest", 0)
                (wl if side == w else ll).append(fl)
            if w in c["teams"]:
                tw = c["teams"][w]
                a100.append(tw["alive"].get(100, 0))
                a300.append(tw["alive"].get(300, 0))
                splits.append(tw["splits"])
                att.append(len(tw["headon_as_attacker"]))
                for k, n in tw["child_sizes"]:
                    cs[k] += n
                if tw["split_rounds"]:
                    first.append(tw["split_rounds"][0])
                born.append(e["teams"][w]["champ_born"])
        print(f"{name}: {len(rs)} games, ends {dict(ends)}")
        print(f"   winner longest med {med(wl)} max {max(wl) if wl else None} | loser med {med(ll)}")
        print(f"   winner alive@100 {med(a100)} @300 {med(a300)} splits {med(splits)} child {cs.most_common(3)} "
              f"first split r{med(first)} champion born r{med(born)} head-on attacks {med(att)}")


if __name__ == "__main__":
    main()
