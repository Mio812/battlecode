"""Where do we lose? For every game of our ladder battles: material share (our total length / both totals) and both
longest dragons every 25 rounds, how it ended, and a class for each LOSS:

  opening collapse    share below 0.30 by round 100 (and we never came back above 0.45)
  mid-game slide      share >= 0.30 at 100, below 0.35 by 300
  lost on champion    went to round 500 with at least as much total length, shorter longest dragon
  outgrown            went to round 500 behind in total length (and longest)
  late elimination    wiped out after round 300 with share >= 0.35 at 300

  python loss_analysis.py LABEL=DIR,DIR,... [LABEL=...]      (our_replays/<battle> dirs)
"""
import collections
import json
import multiprocessing as mp
import os
import statistics as st
import sys

from replay_state import turns

CK = tuple(range(0, 500, 25)) + (499,)


def one(job):
    path, us, won, map_name, opp = job
    them = "B" if us == "A" else "A"
    tot = collections.defaultdict(lambda: collections.Counter())
    lng = collections.defaultdict(lambda: collections.Counter())
    last = 0
    for t in turns(path, render_text=False):
        last = max(last, t.round)
        if t.round in CK:
            tot[t.round][t.team] += t.length
            lng[t.round][t.team] = max(lng[t.round][t.team], t.length)
    rounds = sorted(tot)
    share = {r: tot[r][us] / max(1, tot[r][us] + tot[r][them]) for r in rounds}
    end = rounds[-1] if rounds else 0

    def sh(r):
        rr = [x for x in rounds if x <= r]
        return share[rr[-1]] if rr else 0.5
    cls = None
    if not won:
        if last >= 499:
            if tot[end][us] >= tot[end][them]:
                cls = "lost on champion"
            else:
                cls = "outgrown"
        else:
            if sh(100) < 0.30 and max(share.values(), default=0) < 0.45:
                cls = "opening collapse"
            elif sh(300) < 0.35:
                cls = "mid-game slide" if sh(100) >= 0.30 else "opening collapse"
            elif last > 300:
                cls = "late elimination"
            else:
                cls = "mid-game slide"
        if last >= 499 and sh(100) < 0.30 and cls == "outgrown":
            cls = "outgrown (behind from the opening)"
    return {"path": path, "map": map_name, "opp": opp, "won": won, "last": last, "cls": cls,
            "share": {r: share[r] for r in rounds}, "long_us": lng[end][us], "long_them": lng[end][them],
            "tot_us": tot[end][us], "tot_them": tot[end][them]}


def jobs_for(dirs):
    out = []
    for d in dirs:
        idx = json.load(open(os.path.join(d, "index.json"), encoding="utf-8"))
        for gid, g in idx["games"].items():
            p = os.path.join(d, gid + ".replay")
            if os.path.exists(p):
                out.append((p, idx["us"], bool(g.get("we_won")), g["map"], idx["opponent"]))
    return out


def main():
    groups = [a.split("=", 1) for a in sys.argv[1:]]
    allres = []
    with mp.Pool(14) as pool:
        for label, ds in groups:
            res = pool.map(one, jobs_for(ds.split(",")))
            for r in res:
                r["label"] = label
            allres += res
    losses = [r for r in allres if not r["won"]]
    print(f"{len(allres)} games, {len(losses)} losses")
    c = collections.Counter(r["cls"] for r in losses)
    for k, v in c.most_common():
        print(f"  {k:36s} {v:4d}  {v / len(losses):5.1%}")
    print("\nlosses by map and class:")
    maps = sorted({r["map"] for r in allres})
    classes = [k for k, _ in c.most_common()]
    print(f"  {'map':18s} {'games':>5s} {'won':>4s}  " + "  ".join(f"{k[:14]:>14s}" for k in classes))
    for m in maps:
        rs = [r for r in allres if r["map"] == m]
        cm = collections.Counter(r["cls"] for r in rs if not r["won"])
        print(f"  {m:18s} {len(rs):5d} {sum(r['won'] for r in rs):4d}  " + "  ".join(f"{cm.get(k, 0):14d}" for k in classes))
    print("\nlosses by opponent and class:")
    opps = sorted({r["opp"] for r in allres})
    for o in opps:
        rs = [r for r in allres if r["opp"] == o]
        cm = collections.Counter(r["cls"] for r in rs if not r["won"])
        print(f"  {o[:18]:18s} {len(rs):5d} {sum(r['won'] for r in rs):4d}  " + "  ".join(f"{cm.get(k, 0):14d}" for k in classes))
    print("\nmedian material share of LOST games by class, every 50 rounds:")
    for k in classes:
        rs = [r for r in losses if r["cls"] == k]
        row = []
        for rr in (0, 50, 100, 150, 200, 250, 300, 350, 400, 450, 499):
            xs = [r["share"][rr] for r in rs if rr in r["share"]]
            row.append(f"r{rr}:{st.median(xs):.2f}" if xs else f"r{rr}: -  ")
        print(f"  {k[:24]:24s} " + " ".join(row))
    json.dump(allres, open("loss_analysis.json", "w", encoding="utf-8"), ensure_ascii=False)


if __name__ == "__main__":
    main()
