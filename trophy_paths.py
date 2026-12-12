"""Trophy opening: where do the two starting dragons go? For each side (top teams vs us), every 5 rounds up to 40:
mean distance of heads from their start column (progress toward the middle), mean distance between the side's two
(or more) heads (spread), share of heads in the own half, pearls eaten so far, and turns spent within 3 of an enemy.

  python trophy_paths.py DIR [DIR ...]
"""
import collections
import sys

from mech_positions import tdist
from replay_state import events, turns
from top_econ import jobs_for


def one(job):
    path, meta = job
    if str(meta.get("map", "")).lower() != "trophy":
        return None
    mt = events(path)[0]
    W, H = int(mt.split()[1]), int(mt.split()[2])
    rows = collections.defaultdict(list)
    for t in turns(path, render_text=False):
        if t.round > 40:
            break
        rows[t.round].append((t.team, t.head, t.ate or 0))
    out = collections.defaultdict(collections.Counter)
    ate = collections.Counter()
    for r in range(0, 41):
        for side in "AB":
            who = "us" if meta["team" + side + "Id"] == 939 else "top"
            mine = [(h, a) for tm, h, a in rows.get(r, []) if tm == side]
            ate[side] += sum(a for _, a in mine)
            if r % 5 or not mine:
                continue
            b = out[(who, r)]
            b["n"] += 1
            xs = [h % W for h, _ in mine]
            start_x = 4 if side == "A" else 20
            b["advance"] += sum(abs(x - start_x) for x in xs) / len(xs)
            b["own half"] += sum(1 for x in xs if (x < 12.5) == (side == "A")) / len(xs)
            hs = [h for h, _ in mine]
            if len(hs) >= 2:
                b["spread"] += sum(tdist(a, c, W, H) for i, a in enumerate(hs) for c in hs[i + 1:]) / (len(hs) * (len(hs) - 1) / 2)
                b["n2"] += 1
            b["ate"] += ate[side]
            b["dragons"] += len(mine)
    return out


def main():
    jobs = [j for d in sys.argv[1:] for j in jobs_for(d)]
    import multiprocessing as mp
    with mp.Pool(14) as pool:
        res = [r for r in pool.map(one, jobs) if r]
    tot = collections.defaultdict(collections.Counter)
    for r in res:
        for k, v in r.items():
            tot[k].update(v)
    print(f"{len(res)} Trophy games; per side, every 5 rounds: dragons, x-distance from the start column, share in own half, "
          f"mean head-to-head distance within the side, pearls eaten so far")
    for r in range(0, 41, 5):
        line = f"  r{r:2d}: "
        for who in ("top", "us"):
            b = tot[(who, r)]
            n = b["n"] or 1
            line += (f"{who}: dragons {b['dragons'] / n:4.1f} advance {b['advance'] / n:4.1f} own half {b['own half'] / n:4.0%} "
                     f"spread {b['spread'] / max(1, b['n2']):4.1f} ate {b['ate'] / n:4.1f}   ")
        print(line)


if __name__ == "__main__":
    main()
