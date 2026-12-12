"""Vision coverage of the map's pearl production: at each round, the share of the empirical spawn rate that lies
inside at least one of a side's 7x7 windows (and the share seen by BOTH sides). Pearls outside everyone's view sit
until someone passes - 2/3 of spawn attempts fail on an uneaten pearl."""
import collections
import json
import multiprocessing as mp
import os
import sys

import mech_positions
from replay_state import turns

END = 150


def one(job):
    path, us, rate = job
    name, W, H, _ = mech_positions.spawn_events(path)
    rmap = rate[name]
    total = sum(rmap.values()) or 1.0
    by_round = collections.defaultdict(lambda: {"A": [], "B": []})
    for t in turns(path, render_text=False):
        if t.round >= END:
            break
        by_round[t.round][t.team].append(t.head)
    them = "B" if us == "A" else "A"
    acc = collections.defaultdict(lambda: [0.0, 0.0, 0.0, 0])

    def seen(heads):
        cells = set()
        for h in heads:
            hx, hy = h % W, h // W
            for dy in range(-3, 4):
                for dx in range(-3, 4):
                    cells.add(((hy + dy) % H) * W + (hx + dx) % W)
        return cells

    for rnd, sides in by_round.items():
        su, st = seen(sides[us]), seen(sides[them])
        a = acc[rnd // 25]
        a[0] += sum(rmap.get(c, 0.0) for c in su) / total
        a[1] += sum(rmap.get(c, 0.0) for c in st) / total
        a[2] += sum(rmap.get(c, 0.0) for c in su | st) / total
        a[3] += 1
    return dict(acc)


def main():
    jobs0 = []
    for b in sys.argv[1:]:
        idx = json.load(open(os.path.join("our_replays", b, "index.json"), encoding="utf-8"))
        for gid in idx["games"]:
            p = os.path.join("our_replays", b, gid + ".replay")
            if os.path.exists(p):
                jobs0.append((p, idx["us"]))
    with mp.Pool(14) as pool:
        sps = pool.map(mech_positions.spawn_events, [p for p, _ in jobs0])
    cnt = collections.defaultdict(collections.Counter)
    games = collections.Counter()
    for name, W, H, sp in sps:
        games[name] += 1
        for rnd, c in sp:
            cnt[name][c] += 1
    rate = {n: {c: v / (games[n] * END) for c, v in cnt[n].items()} for n in cnt}
    with mp.Pool(14) as pool:
        res = pool.map(one, [(p, us, rate) for p, us in jobs0])
    print(f"{len(res)} games: share of the map's pearl production inside a side's combined 7x7 views")
    for b in range(END // 25):
        t = [0.0, 0.0, 0.0, 0]
        for r in res:
            v = r.get(b)
            if v:
                t = [t[i] + v[i] for i in range(4)]
        n = max(1, t[3])
        print(f"   rounds {b * 25:3d}-{b * 25 + 24:3d}: us {t[0] / n:.1%}  them {t[1] / n:.1%}  either {t[2] / n:.1%}")


if __name__ == "__main__":
    main()
