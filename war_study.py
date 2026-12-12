"""Games that ended by elimination (before round 500): per map, both sides' dragons / total length / longest every
25 rounds, the end round, and how our dragons died (cause x whether an enemy head was within 2 the round before).

  python war_study.py DIR [DIR ...]          (our_replays/<battle> dirs)
"""
import collections
import json
import multiprocessing as mp
import os
import statistics as st
import sys

from mech_positions import tdist
from replay_state import events, turns


def one(job):
    path, us, won, map_name = job
    mt = events(path)[0]
    W, H = int(mt.split()[1]), int(mt.split()[2])
    them = "B" if us == "A" else "A"
    deaths = []
    per = collections.defaultdict(lambda: collections.defaultdict(list))
    heads = collections.defaultdict(lambda: collections.defaultdict(list))
    last = 0
    for t in turns(path, render_text=False, deaths=deaths):
        last = max(last, t.round)
        if t.round % 25 == 0:
            per[t.round][t.team].append(t.length)
        heads[t.round][t.team].append(t.head)
    if last >= 499:
        return None
    died = collections.Counter()
    for rnd, did, team, L, cause, head, cur in deaths:
        if team != us or head is None:
            continue
        en = any(tdist(h, head, W, H) <= 2 for h in heads[rnd - 1].get(them, []))
        died[(cause, "enemy near" if en else "no enemy")] += 1
    series = {r: {"us": (len(per[r][us]), sum(per[r][us]), max(per[r][us], default=0)),
                  "them": (len(per[r][them]), sum(per[r][them]), max(per[r][them], default=0))} for r in per}
    return {"map": map_name, "won": won, "end": last, "series": series, "died": died}


def main():
    jobs = []
    for d in sys.argv[1:]:
        idx = json.load(open(os.path.join(d, "index.json"), encoding="utf-8"))
        for gid, g in idx["games"].items():
            p = os.path.join(d, gid + ".replay")
            if os.path.exists(p):
                jobs.append((p, idx["us"], bool(g.get("we_won")), g["map"]))
    with mp.Pool(14) as pool:
        res = [r for r in pool.map(one, jobs) if r]
    by = collections.defaultdict(list)
    for r in res:
        by[r["map"]].append(r)
    print(f"{len(res)} games ended by elimination")
    for m, rs in sorted(by.items()):
        won = sum(r["won"] for r in rs)
        print(f"== {m}: {len(rs)} games, we won {won}; end round median {st.median(r['end'] for r in rs):.0f}")
        for label, sel in (("lost", [r for r in rs if not r["won"]]), ("won", [r for r in rs if r["won"]])):
            if not sel:
                continue
            rows = []
            for rnd in range(0, 500, 25):
                xs = [r for r in sel if rnd in r["series"]]
                if len(xs) < max(1, len(sel) // 2):
                    break
                f = lambda k, i: st.mean(r["series"][rnd][k][i] for r in xs)
                rows.append(f"r{rnd}: {f('us', 0):.0f}/{f('us', 1):.0f}/{f('us', 2):.0f} vs {f('them', 0):.0f}/{f('them', 1):.0f}/{f('them', 2):.0f}")
            print(f"   {label} ({len(sel)}): dragons/total/longest  " + "  ".join(rows))
        died = collections.Counter()
        for r in rs:
            died.update(r["died"])
        n = len(rs)
        print("   our deaths per game: " + ", ".join(f"{c[:6]}/{e} {v / n:.1f}" for (c, e), v in died.most_common(8)))


if __name__ == "__main__":
    main()
