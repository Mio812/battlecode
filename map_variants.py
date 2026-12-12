"""How many versions of each map does the ladder play now? Groups recent ladder games by the structure embedded in the
replay (size, kelp, portals, starting dragons) - and, for pearls, by which tiles spawn early."""
import collections
import hashlib
import json
import multiprocessing as mp
import os
import sys

from mapdata_build import decode_text
from replay_state import events


def sig(path):
    map_text, _, _, evs = events(path)
    md = decode_text(map_text)
    name = next((l.split(None, 1)[1] for l in map_text.splitlines() if l.startswith("MAP_NAME")), "?")
    h = lambda x: hashlib.md5(repr(sorted(x)).encode()).hexdigest()[:6]
    struct = f"{md['W']}x{md['H']} kelp {h(md['kelp'])} portals {h(md['portal'].items())} dragons {len(md['dragons'])}"
    rnd, spawned = -1, set()
    for ev in evs:
        if ev[0] == "round":
            rnd = ev[1] if ev[1] is not None else rnd + 1
            if rnd > 40:
                break
        elif ev[0] == "death":
            break
        elif ev[0] == "tile" and ev[2]:
            spawned.add(tuple(ev[1]))
    return name, struct, spawned


def main():
    idx = json.load(open("top_live/index.json", encoding="utf-8"))
    recent = [os.path.join("top_live", g + ".replay") for g, r in idx.items()
              if (r.get("at") or "") >= "2026-09-27T15:30" and os.path.exists(os.path.join("top_live", g + ".replay"))]
    with mp.Pool(14) as pool:
        res = pool.map(sig, recent[:int(sys.argv[1]) if len(sys.argv) > 1 else 600], chunksize=4)
    by = collections.defaultdict(collections.Counter)
    tiles = collections.defaultdict(list)
    for name, struct, spawned in res:
        by[name][struct] += 1
        tiles[name].append(spawned)
    for name in sorted(by):
        print(f"{name:18s} {sum(by[name].values()):4d} games, {len(by[name])} structure(s): " +
              "; ".join(f"{s} x{n}" for s, n in by[name].most_common(4)))
        # early spawn tiles: how different are games from each other (Jaccard of the union per game vs the most common)
        allt = collections.Counter(t for s in tiles[name] for t in s)
        common = {t for t, c in allt.items() if c >= 0.2 * len(tiles[name])}
        rare = sum(1 for s in tiles[name] for t in s if t not in common)
        print(f"{'':18s} early pearls on tiles rarely used in other games: {rare} of {sum(len(s) for s in tiles[name])}")


if __name__ == "__main__":
    main()
