"""Rebuild a playable local map file from real replays of one map (e.g. an unseen tournament map). The replay's map
text has the walls, portals and starting dragons, but every TILE line reads 0 0 (no spawn gaps). The gaps come from the
games themselves: each countdown the engine draws for a tile is in [min gap, max gap], so over many games the smallest
and largest drawn values estimate the range. Tiles that never showed a countdown never spawn.

  python replay_to_map.py OUT.map REPLAY [REPLAY ...]
"""
import collections
import sys

from replay_state import events


def main():
    out, paths = sys.argv[1], sys.argv[2:]
    base = None
    draws = collections.defaultdict(list)
    for p in paths:
        mt, _, _, evs = events(p)
        if base is None:
            base = mt
        elif mt.split("TILE_COUNT")[0] != base.split("TILE_COUNT")[0]:
            print("skip (other map):", p)
            continue
        rnd = -1
        for ev in evs:
            if ev[0] == "round":
                rnd = ev[1] if ev[1] is not None else rnd + 1
            elif ev[0] == "countdown" and rnd >= 0:      # drawn in play: a fresh gap (the opening ones are offsets)
                draws[tuple(ev[1])].append(ev[2])
    lines = []
    n_spawn = 0
    for l in base.splitlines():
        p = l.split()
        if p and p[0] == "TILE" and len(p) == 5:
            xy = (int(p[1]), int(p[2]))
            v = draws.get(xy)
            if v:
                n_spawn += 1
                l = f"TILE {xy[0]} {xy[1]} {min(v)} {max(v)}"
        lines.append(l)
    open(out, "w", encoding="utf-8", newline="\n").write("\n".join(lines) + "\n")
    print(out, f"{len(paths)} replays, {n_spawn} spawn tiles, {sum(len(v) for v in draws.values())} countdowns")


if __name__ == "__main__":
    main()
