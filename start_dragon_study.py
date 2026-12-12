"""What happens to each side's STARTING LONG DRAGON on a map (Autarky: 14, Dilemma: 11, Slithery: 25), across every
team in the real ladder games we hold? Per side: the longest dragon at rounds 10/30/50/100, the split-reversals of the
side's longest dragon in rounds 0-150 (pendulum), the first round the start dragon's lineage made a normal split
(child < L-3), and the outcome: total length, dragon count and material share at 100/200/300, longest at 499, win.
Sides are grouped by how they handled the start dragon (split early / pendulum / other), and listed per team.

  python start_dragon_study.py MAP_NAME DIR [DIR ...]      ("Autarky", "Prisoners Dilemma", "Slithery Fight")
"""
import collections
import multiprocessing as mp
import statistics as st
import sys

from replay_state import turns
from top_econ import jobs_for

CK = (10, 30, 50, 100, 200, 300, 499)


def one(job):
    path, meta = job
    tot = collections.defaultdict(collections.Counter)
    lng = collections.defaultdict(collections.Counter)
    cnt = collections.defaultdict(collections.Counter)
    seen = collections.defaultdict(set)
    team, length = {}, {}
    rev = collections.Counter()
    first_normal = {}
    start_len = {}
    last = 0
    try:
        for t in turns(path, render_text=False):
            team[t.did] = t.team
            length[t.did] = t.length
            last = max(last, t.round)
            if t.round == 0 and t.born_round == 0:
                start_len[t.team] = max(start_len.get(t.team, 0), t.length)
            if t.round in CK and t.did not in seen[t.round]:
                seen[t.round].add(t.did)
                tot[t.round][t.team] += t.length
                lng[t.round][t.team] = max(lng[t.round][t.team], t.length)
                cnt[t.round][t.team] += 1
            if t.action == "split" and str(t.arg).isdigit() and t.round <= 150:
                k = int(t.arg)
                longest = t.length >= max((L for d, L in length.items() if team[d] == t.team and d != t.did),
                                          default=0)
                if longest and t.length >= 6:
                    if k >= t.length - 3:
                        rev[t.team] += 1
                    elif t.team not in first_normal:
                        first_normal[t.team] = t.round
    except Exception:
        return None
    out = []
    for side in "AB":
        other = "B" if side == "A" else "A"
        row = {"team": meta.get("team" + side), "tid": meta.get("team" + side + "Id"),
               "elo": meta.get("elo" + side), "oelo": meta.get("elo" + other),
               "won": (meta.get("winner") or "").upper() == side, "last": last,
               "rev": rev[side], "first_normal": first_normal.get(side), "start": start_len.get(side, 0)}
        for r in CK:
            if r in tot:
                a, b = tot[r][side], tot[r][other]
                row[f"tot{r}"], row[f"lng{r}"], row[f"cnt{r}"] = a, lng[r][side], cnt[r][side]
                row[f"sh{r}"] = a / max(1, a + b)
        out.append(row)
    return out


def group(r):
    if r.get("lng50", 99) <= 6 and r["rev"] <= 10:
        return "split early"
    if r["rev"] >= 30 and r.get("lng100", 0) >= 10:
        return "pendulum"
    return "other"


def main():
    name, dirs = sys.argv[1], sys.argv[2:]
    jobs = [(p, m) for d in dirs for p, m in jobs_for(d) if m.get("map") == name]
    with mp.Pool(14) as pool:
        res = [x for r in pool.map(one, jobs, chunksize=4) if r for x in r]
    print(f"{name}: {len(jobs)} games, {len(res)} sides")
    groups = collections.defaultdict(list)
    for r in res:
        groups[group(r)].append(r)

    def med(rs, k):
        xs = [r[k] for r in rs if r.get(k) is not None]
        return st.median(xs) if xs else float("nan")
    print(f"  {'group':12s} {'sides':>5s} {'win%':>5s} {'elo':>5s} {'oppelo':>6s} | longest r10/30/50/100 | "
          f"revs0-150 | total r100/200/300 | dragons r100/300 | share r100/300 | longest r499")
    for g in ("split early", "pendulum", "other"):
        rs = groups[g]
        if not rs:
            continue
        w = sum(r["won"] for r in rs) / len(rs)
        print(f"  {g:12s} {len(rs):5d} {w:5.0%} {med(rs, 'elo'):5.0f} {med(rs, 'oelo'):6.0f} | "
              f"{med(rs, 'lng10'):3.0f} {med(rs, 'lng30'):3.0f} {med(rs, 'lng50'):3.0f} {med(rs, 'lng100'):3.0f} | "
              f"{med(rs, 'rev'):5.0f} | {med(rs, 'tot100'):4.0f} {med(rs, 'tot200'):4.0f} {med(rs, 'tot300'):4.0f} | "
              f"{med(rs, 'cnt100'):3.0f} {med(rs, 'cnt300'):3.0f} | {med(rs, 'sh100'):.2f} {med(rs, 'sh300'):.2f} | "
              f"{med(rs, 'lng499'):3.0f}")
    print("\n  per team (>= 6 sides): sides, win%, share of sides in each group, longest r50, total r300, share r300")
    by = collections.defaultdict(list)
    for r in res:
        by[r["team"]].append(r)
    rows = []
    for tm, rs in by.items():
        if len(rs) < 6:
            continue
        gc = collections.Counter(group(r) for r in rs)
        rows.append((sum(r["won"] for r in rs) / len(rs), tm, len(rs), gc, med(rs, "lng50"), med(rs, "tot300"),
                     med(rs, "sh300"), med(rs, "elo")))
    for w, tm, n, gc, l50, t300, s300, elo in sorted(rows, key=lambda x: -x[0]):
        print(f"  {str(tm)[:22]:22s} n={n:3d} win {w:4.0%} elo {elo:5.0f}  split {gc['split early'] / n:4.0%} "
              f"pendulum {gc['pendulum'] / n:4.0%} other {gc['other'] / n:4.0%}  longest r50 {l50:3.0f}  "
              f"total r300 {t300:4.0f}  share r300 {s300:.2f}")


if __name__ == "__main__":
    main()
