"""Per segment: how often does each side's body lie on a tile that can spawn (published TILE rate > 0), and on a tile
whose countdown fires NEXT round (so the body blocks it)? First 150 rounds of pre-update games (countdowns known)."""
import collections
import json
import multiprocessing as mp
import os
import sys

from mapdata_build import decode_text
from replay_state import events, turns


def one(job):
    path, us = job
    map_text, _, _, evs = events(path)
    W = int(map_text.split()[1])
    spawnable = set()
    for l in map_text.splitlines():
        p = l.split()
        if p and p[0] == "TILE" and len(p) >= 5 and int(p[3]) > 0:
            spawnable.add(int(p[2]) * W + int(p[1]))
    # countdown values as known at each round start: due[cell] = round of the next attempt
    due, rnd = {}, -1
    fire = collections.defaultdict(set)          # round -> cells attempting a spawn that round
    for ev in evs:
        if ev[0] == "round":
            rnd = ev[1] if ev[1] is not None else rnd + 1
        elif ev[0] == "countdown":
            c = ev[1][1] * W + ev[1][0]
            nxt = (ev[2] - 1 if rnd < 0 else rnd + ev[2])
            fire[nxt].add(c)
    acc = {"us": collections.Counter(), "them": collections.Counter()}

    def hook(r, bodies, team, pearls):
        if r >= 150:
            return
        f = fire.get(r, set())
        for did, cells in bodies.items():
            side = "us" if team[did] == us else "them"
            a = acc[side]
            a["segments"] += len(cells)
            for c in cells:
                if c in spawnable:
                    a["on_spawn_tile"] += 1
                if c in f:
                    a["blocking_now"] += 1

    for _ in turns(path, render_text=False, round_hook=hook):
        pass
    return acc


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
    for side in ("us", "them"):
        t = collections.Counter()
        for r in res:
            t.update(r[side])
        print(f"{side:4s}: segment-rounds {t['segments']:9d}   on a spawnable tile {t['on_spawn_tile'] / t['segments']:.1%}   "
              f"blocking a spawn that fires this round: {t['blocking_now'] / t['segments'] * 1000:.2f} per 1000 segment-rounds")


if __name__ == "__main__":
    main()
