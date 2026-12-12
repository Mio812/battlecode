"""Blocked pearl spawns. Docs: at the start of every round each tile's countdown ticks; at zero the tile spawns a pearl
only if it is EMPTY (no dragon segment, no pearl) and draws a new countdown either way - a blocked attempt loses a
whole [min_gap, max_gap] cycle. Replays up to 2026-09-27 ~15:00 UTC record every countdown reset, so every attempt:
success = a pearl appears on that tile in that round; failure = only a new countdown. Who blocked it = what stood on
the tile as the round started (the previous round's end).

  python mech_blocked.py BATTLE [BATTLE ...]
"""
import collections
import json
import multiprocessing as mp
import os
import sys

from replay_state import events, turns


def one(job):
    path, us = job
    snaps = {}

    def hook(rnd, bodies, team, pearls):
        occ = {}
        for did, cells in bodies.items():
            for c in cells:
                occ[c] = team[did]
        snaps[rnd] = (occ, set(pearls))

    for _ in turns(path, render_text=False, round_hook=hook):
        pass
    map_text, _, _, evs = events(path)
    W = int(map_text.split()[1])
    rnd, spawned, attempts = -1, set(), []
    for ev in evs:
        if ev[0] == "round":
            rnd = ev[1] if ev[1] is not None else rnd + 1
            spawned = set()
        elif ev[0] == "tile" and ev[2] and rnd >= 0:
            spawned.add(tuple(ev[1]))
        elif ev[0] == "countdown" and rnd >= 0:
            c = ev[1][1] * W + ev[1][0]
            if tuple(ev[1]) in spawned:
                attempts.append((rnd, "spawned"))
                continue
            occ, pearls = snaps.get(rnd, ({}, set()))
            if c in pearls:
                cause = "old pearl"
            elif c in occ:
                cause = "blocked by us" if occ[c] == us else "blocked by them"
            else:
                cause = "unknown"
            attempts.append((rnd, cause))
    return attempts


def main():
    jobs = []
    for b in sys.argv[1:]:
        idx = json.load(open(os.path.join("our_replays", b, "index.json"), encoding="utf-8"))
        for gid in idx["games"]:
            p = os.path.join("our_replays", b, gid + ".replay")
            if os.path.exists(p):
                jobs.append((p, idx["us"]))
    with mp.Pool(14) as pool:
        res = pool.map(one, jobs)
    for lo, hi in ((0, 150), (150, 500)):
        c = collections.Counter(cause for g in res for r, cause in g if lo <= r < hi)
        n = sum(c.values())
        print(f"rounds {lo}-{hi - 1}: {n} spawn attempts in {len(res)} games -> " +
              ", ".join(f"{k} {v / n:.1%}" for k, v in c.most_common()))
    per = collections.defaultdict(collections.Counter)
    for g in res:
        for r, cause in g:
            if r < 150:
                per[r // 25][cause] += 1
    print("first 150 rounds, per 25 rounds: blocked by us / blocked by them / spawned")
    for b, c in sorted(per.items()):
        print(f"   rounds {b * 25:3d}-{b * 25 + 24:3d}: {c['blocked by us']:6d} / {c['blocked by them']:6d} / "
              f"{c['spawned']:6d}")


if __name__ == "__main__":
    main()
