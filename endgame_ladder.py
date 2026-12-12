"""How do our ladder games end? Per game: end round, elimination or round 500, both sides' longest dragon and total
length and dragon count at the end, and at rounds 150/300/400 - where the result is decided.

  python endgame_ladder.py DIR [DIR ...]         (our_replays/<battle> dirs)
"""
import collections
import json
import multiprocessing as mp
import os
import statistics as st
import sys

from replay_state import turns

MARKS = (150, 300, 360, 400, 420, 450, 480)


def one(job):
    path, us, won, map_name = job
    them = "B" if us == "A" else "A"
    snap = {}
    last_round = 0
    cur = collections.defaultdict(dict)          # round -> side -> list of lengths
    for t in turns(path, render_text=False):
        last_round = max(last_round, t.round)
        cur[t.round].setdefault(t.team, []).append(t.length)
    rounds = sorted(cur)
    out = {"map": map_name, "won": won, "end": last_round}
    for r in list(MARKS) + [last_round]:
        rr = max((x for x in rounds if x <= r), default=None)
        if rr is None:
            continue
        d = cur[rr]
        key = "fin" if r == last_round else r
        out[key] = {s: (max(d.get(s, [0]) or [0]), sum(d.get(s, [])), len(d.get(s, []))) for s in (us, them)}
        out[key]["us"], out[key]["them"] = out[key].pop(us), out[key].pop(them)
    return out


def main():
    jobs = []
    for d in sys.argv[1:]:
        idx = json.load(open(os.path.join(d, "index.json"), encoding="utf-8"))
        for gid, g in idx["games"].items():
            p = os.path.join(d, gid + ".replay")
            if os.path.exists(p):
                jobs.append((p, idx["us"], bool(g.get("we_won")), g["map"]))
    with mp.Pool(14) as pool:
        res = pool.map(one, jobs)
    n = len(res)
    elim = [r for r in res if r["end"] < 499]
    full = [r for r in res if r["end"] >= 499]
    print(f"{n} games: won {sum(r['won'] for r in res)}")
    print(f"  ended by elimination before 500: {len(elim)} (we won {sum(r['won'] for r in elim)})")
    print(f"  went to round 500: {len(full)} (we won {sum(r['won'] for r in full)})")
    for label, rs in (("won at 500", [r for r in full if r["won"]]), ("lost at 500", [r for r in full if not r["won"]])):
        if not rs:
            continue
        e = [r["end"] for r in rs]
        print(f"  {label} ({len(rs)}): longest us {st.mean(r['fin']['us'][0] for r in rs):.1f} vs them "
              f"{st.mean(r['fin']['them'][0] for r in rs):.1f};  total us {st.mean(r['fin']['us'][1] for r in rs):.0f} vs "
              f"them {st.mean(r['fin']['them'][1] for r in rs):.0f};  dragons us {st.mean(r['fin']['us'][2] for r in rs):.1f} "
              f"vs {st.mean(r['fin']['them'][2] for r in rs):.1f}")
        lost_more_total = sum(1 for r in rs if (r["fin"]["us"][1] > r["fin"]["them"][1]) != r["won"])
        print(f"     games where the side with MORE total length lost: {lost_more_total}")
    print("  material share by round (all games): " + "  ".join(
        f"r{m}: won {st.mean(r[m]['us'][1] / max(1, r[m]['us'][1] + r[m]['them'][1]) for r in res if m in r and r['won']):.2f}"
        f"/lost {st.mean(r[m]['us'][1] / max(1, r[m]['us'][1] + r[m]['them'][1]) for r in res if m in r and not r['won']):.2f}"
        for m in MARKS))
    print("  round-500 games, per map: longest dragon us/them, total us/them, dragons us/them at each round")
    per5 = collections.defaultdict(list)
    for r in full:
        per5[r["map"]].append(r)
    for m, rs in sorted(per5.items()):
        print(f"   {m} ({len(rs)} games, won {sum(r['won'] for r in rs)})")
        for mk in (300, 360, 400, 420, 450, 480, "fin"):
            xs = [r for r in rs if mk in r]
            if not xs:
                continue
            f = lambda k, i: st.mean(r[mk][k][i] for r in xs)
            print(f"      r{mk}: longest {f('us', 0):5.1f}/{f('them', 0):5.1f}   total {f('us', 1):5.0f}/{f('them', 1):5.0f}   "
                  f"dragons {f('us', 2):5.1f}/{f('them', 2):5.1f}")
    per = collections.defaultdict(list)
    for r in res:
        per[r["map"]].append(r)
    for m, rs in sorted(per.items()):
        el = sum(1 for r in rs if r["end"] < 499)
        print(f"   {m:18s} won {sum(r['won'] for r in rs):2d}/{len(rs)}  eliminations {el:2d} (we won {sum(r['won'] for r in rs if r['end'] < 499)})  "
              f"end longest us {st.mean(r['fin']['us'][0] for r in rs):5.1f} them {st.mean(r['fin']['them'][0] for r in rs):5.1f}")


if __name__ == "__main__":
    main()
