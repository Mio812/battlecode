"""Are the ladder's pearl spawns what the published map says? For each map: pearls that APPEAR (not dropped by deaths)
per tile over recent ladder games vs the TILE rates in maps_ladder/<map>.map. Also: do two ladder games agree?

  python spawn_check.py [N_GAMES_PER_MAP]
"""
import collections
import json
import multiprocessing as mp
import os
import sys

from replay_state import events

MAPS = {"Trophy": "trophy", "Prisoners Dilemma": "prisoners_dilemma", "Schooltime": "schooltime", "Portals": "portals",
        "Slithery Fight": "slithery_fight", "Queen Of Spades": "queen_of_spades", "Default": "default",
        "Autarky": "autarky", "Devil": "devil", "Trauma": "trauma"}


def spawns(path, rounds=60):
    """Pearls appearing in the first `rounds` rounds on tiles no dragon died next to (death drops excluded roughly:
    only rounds before the first death)."""
    _, _, _, evs = events(path)
    rnd, first_death, out = -1, None, collections.Counter()
    W = None
    for ev in evs:
        if ev[0] == "round":
            rnd = ev[1] if ev[1] is not None else rnd + 1
            if rnd >= rounds:
                break
        elif ev[0] == "death" and first_death is None:
            first_death = rnd
        elif ev[0] == "tile" and ev[2] and first_death is None and rnd >= 0:
            out[tuple(ev[1])] += 1
    return out


def tile_rates(name):
    rates = {}
    for l in open(os.path.join("maps_ladder", name + ".map"), encoding="utf-8"):
        p = l.split()
        if p and p[0] == "TILE" and len(p) >= 5:
            rates[(int(p[1]), int(p[2]))] = (int(p[3]), int(p[4]))
    return rates


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    idx = json.load(open("top_live/index.json", encoding="utf-8"))
    by = collections.defaultdict(list)
    for gid, r in sorted(idx.items(), key=lambda kv: kv[1].get("at") or "", reverse=True):
        if r["map"] in MAPS and len(by[r["map"]]) < n and os.path.exists(os.path.join("top_live", gid + ".replay")):
            by[r["map"]].append(os.path.join("top_live", gid + ".replay"))
    with mp.Pool(14) as pool:
        for m, paths in sorted(by.items()):
            res = pool.map(spawns, paths)
            tot = collections.Counter()
            for c in res:
                tot.update(c)
            rates = tile_rates(MAPS[m])
            # tiles the published map says can spawn (first field > 0) vs tiles that did spawn on the ladder
            can = {t for t, v in rates.items() if v[0] > 0}
            did = set(tot)
            outside = did - can
            print(f"{m:18s} games {len(paths):3d}  tiles that spawned {len(did):4d}  allowed by the published map "
                  f"{len(can):4d}  spawned OUTSIDE the published spawn tiles: {len(outside):4d} "
                  f"({sum(tot[t] for t in outside)} of {sum(tot.values())} pearls)", flush=True)


if __name__ == "__main__":
    main()
