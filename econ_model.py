"""The game's economics from the rules, measured on replays (ours + top teams'), per map:
  - production: pearls that actually spawned per round (tile spawns, not death drops), by phase;
  - harvest curve: a side's pearls eaten per round (spawns + drops) as a function of how many dragons it has,
    and per-dragon eating rate by dragon-count bucket (where does adding harvesters stop paying?);
  - share: the side's share of all spawned pearls vs its share of dragons.

  python econ_model.py DIR [DIR ...]           (top_collect dirs or our_replays/<battle> dirs)
"""
import collections
import multiprocessing as mp
import statistics as st
import sys

from mech_positions import spawn_events
from replay_state import turns
from top_econ import jobs_for


def one(job):
    path, meta = job
    try:
        name, W, H, _ = spawn_events(path)
    except Exception:
        return None
    # all spawns over the whole game (spawn_events stops at 150; count again here without the cap)
    from replay_state import events
    mt, _, _, evs = events(path)
    rnd, after_death = -1, False
    spawns = collections.Counter()
    for ev in evs:
        if ev[0] == "round":
            rnd = ev[1] if ev[1] is not None else rnd + 1
            after_death = False
        elif ev[0] in ("action", "update", "turn"):
            after_death = False
        elif ev[0] == "death":
            after_death = True
        elif ev[0] == "tile" and ev[2] and not after_death and rnd >= 0:
            spawns[rnd // 50] += 1
    n = collections.defaultdict(collections.Counter)      # (side) -> round -> dragons
    ate = collections.defaultdict(collections.Counter)    # (side) -> round -> pearls eaten
    last = 0
    deaths = []
    for t in turns(path, render_text=False, deaths=deaths):
        n[t.team][t.round] += 1
        ate[t.team][t.round] += t.ate or 0
        last = max(last, t.round)
    lost = collections.defaultdict(collections.Counter)
    for rnd_, did, team, L, cause, head, cur in deaths:
        lost[team][rnd_] += L
    return {"lost": {s: dict(v) for s, v in lost.items()}, "map": meta["map"], "last": last, "spawns": dict(spawns),
            "n": {s: dict(v) for s, v in n.items()},
            "ate": {s: dict(v) for s, v in ate.items()}}


LO, HI = 20, 499


def bucket(k):
    for b in (4, 8, 12, 16, 24, 32, 48, 64, 96):
        if k <= b:
            return b
    return 999


def main():
    global LO, HI
    args = sys.argv[1:]
    if args and args[0].startswith("--rounds="):
        LO, HI = map(int, args[0][9:].split("-"))
        args = args[1:]
    jobs = [j for d in args for j in jobs_for(d)]
    with mp.Pool(14) as pool:
        res = [r for r in pool.map(one, jobs, chunksize=4) if r]
    by = collections.defaultdict(list)
    for r in res:
        by[r["map"]].append(r)
    print(f"{len(res)} games")
    for m, rs in sorted(by.items()):
        prod = collections.defaultdict(list)
        for r in rs:
            for b in range(10):
                rounds = min(50, max(0, r["last"] + 1 - b * 50))
                if rounds >= 25:
                    prod[b].append(r["spawns"].get(b, 0) / rounds)
        curve = collections.defaultdict(lambda: [0, 0, 0, 0])       # bucket -> [pearls, dragon-rounds, side-rounds, lost]
        for r in rs:
            for side in r["n"]:
                for rnd, k in r["n"][side].items():
                    if rnd < LO or rnd > HI:
                        continue
                    c = curve[bucket(k)]
                    c[0] += r["ate"][side].get(rnd, 0)
                    c[1] += k
                    c[2] += 1
                    c[3] += r["lost"].get(side, {}).get(rnd, 0)
        print(f"== {m} ({len(rs)} games)  pearls spawned per round by 50-round phase: " +
              " ".join(f"{st.mean(prod[b]):.2f}" for b in range(10) if prod[b]))
        print("     dragons on a side -> eats / loses / NET per round:  " +
              "  ".join(f"<={b}: {c[0] / c[2]:.2f}/{c[3] / c[2]:.2f}/{(c[0] - c[3]) / c[2]:+.2f}"
                        for b, c in sorted(curve.items()) if c[2] >= 200))


if __name__ == "__main__":
    main()
