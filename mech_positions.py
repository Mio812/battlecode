"""Where do the dragons stand? For each map, the empirical spawn rate of every tile (spawn events per round over the
games), then for every dragon-turn in the first 150 rounds: the spawn rate within 2 steps of its head ("how rich is
where it stands"), and how many of its teammates are within 3 steps (crowding). Both sides of the same games.

Also timing: in the rounds just BEFORE a pearl spawns, is a dragon already heading there (distance shrinking)?

  python mech_positions.py BATTLE [BATTLE ...]
"""
import collections
import json
import multiprocessing as mp
import os
import sys

from mapdata_build import decode_text
from replay_state import events, turns

END = 150


def spawn_events(path):
    map_text, _, _, evs = events(path)
    md = decode_text(map_text)
    W = md["W"]
    out, rnd, after_death = [], -1, False
    for ev in evs:
        if ev[0] == "round":
            rnd = ev[1] if ev[1] is not None else rnd + 1
            after_death = False
            if rnd >= END:
                break
        elif ev[0] == "action":
            after_death = False
        elif ev[0] == "death":
            after_death = True
        elif ev[0] == "tile" and ev[2] and not after_death and rnd >= 0:
            out.append((rnd, ev[1][1] * W + ev[1][0]))
    name = next((l.split(None, 1)[1] for l in map_text.splitlines() if l.startswith("MAP_NAME")), "?")
    return name, md["W"], md["H"], out


def tdist(a, b, W, H):
    ax, ay, bx, by = a % W, a // W, b % W, b // W
    dx, dy = abs(ax - bx), abs(ay - by)
    return min(dx, W - dx) + min(dy, H - dy)


def one(job):
    path, us, rate = job
    them = "B" if us == "A" else "A"
    name, W, H, sp = spawn_events(path)
    rate_map = rate[name]
    rich = {}                                     # cell -> spawn rate within 2 steps (torus, ignores kelp)

    def richness(c):
        if c not in rich:
            x0, y0 = c % W, c // W
            s = 0.0
            for dy in range(-2, 3):
                for dx in range(-2 + abs(dy), 3 - abs(dy)):
                    s += rate_map.get(((y0 + dy) % H) * W + (x0 + dx) % W, 0.0)
            rich[c] = s
        return rich[c]

    acc = {s: collections.defaultdict(lambda: [0.0, 0.0, 0]) for s in ("us", "them")}   # bin -> [rich, crowd, n]
    by_round = collections.defaultdict(list)
    for t in turns(path, render_text=False):
        if t.round >= END:
            break
        by_round[t.round].append((t.team, t.head, t.did))
    for rnd, lst in by_round.items():
        b = rnd // 25
        for team, head, did in lst:
            side = "us" if team == us else "them"
            crowd = sum(1 for tm, h, d in lst if tm == team and d != did and tdist(h, head, W, H) <= 3)
            a = acc[side][b]
            a[0] += richness(head)
            a[1] += crowd
            a[2] += 1
    # timing: for each spawn, did the side's nearest dragon get closer during the 3 rounds before it appeared?
    timing = {s: [0, 0] for s in ("us", "them")}
    for rnd, cell in sp:
        if rnd < 4:
            continue
        for side, team in (("us", us), ("them", them)):
            before = [min((tdist(h, cell, W, H) for tm, h, d in by_round.get(r, []) if tm == team), default=99)
                      for r in (rnd - 3, rnd)]
            if before[0] <= 6:                    # it was in view-ish range 3 rounds earlier
                timing[side][0] += before[1] < before[0]
                timing[side][1] += 1
    return {s: {b: v for b, v in acc[s].items()} for s in acc}, timing


def main():
    battles = sys.argv[1:]
    jobs0 = []
    for b in battles:
        idx = json.load(open(os.path.join("our_replays", b, "index.json"), encoding="utf-8"))
        for gid in idx["games"]:
            p = os.path.join("our_replays", b, gid + ".replay")
            if os.path.exists(p):
                jobs0.append((p, idx["us"]))
    with mp.Pool(14) as pool:
        sps = pool.map(spawn_events, [p for p, _ in jobs0])
    cnt = collections.defaultdict(collections.Counter)
    games = collections.Counter()
    for name, W, H, sp in sps:
        games[name] += 1
        for rnd, c in sp:
            cnt[name][c] += 1
    rate = {n: {c: v / (games[n] * END) for c, v in cnt[n].items()} for n in cnt}
    with mp.Pool(14) as pool:
        res = pool.map(one, [(p, us, rate) for p, us in jobs0])
    print(f"{len(res)} games. Where dragons stand (first {END} rounds): richness = expected spawns per round within "
          f"2 steps of the head; crowding = teammates within 3 steps")
    for b in range(END // 25):
        row = []
        for s in ("us", "them"):
            tot = [0.0, 0.0, 0]
            for acc, _ in res:
                v = acc[s].get(b)
                if v:
                    tot = [tot[0] + v[0], tot[1] + v[1], tot[2] + v[2]]
            row.append((tot[0] / max(1, tot[2]), tot[1] / max(1, tot[2])))
        print(f"   rounds {b * 25:3d}-{b * 25 + 24:3d}: richness us {row[0][0]:.4f} them {row[1][0]:.4f}   "
              f"crowding us {row[0][1]:.2f} them {row[1][1]:.2f}")
    for s in ("us", "them"):
        a = sum(t[s][0] for _, t in res)
        n = sum(t[s][1] for _, t in res)
        print(f"   timing ({s}): nearest dragon within 6 got closer in the 3 rounds before a spawn: {a / max(1, n):.1%} of {n}")


if __name__ == "__main__":
    main()
