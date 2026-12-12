"""Walk back from each of our pocket deaths (length >= 3, 'wall', trapped by walls and our own body only) through the
same dragon's turns: when did it last have a real choice (2+ free moves), what did it pick, and was it born (split
child) in the corridor?

  python death_trace.py DIR [DIR ...]
"""
import collections
import json
import multiprocessing as mp
import os
import sys

from death_scene import scene
from replay_state import events, turns


def one(job):
    path, us = job
    mt = events(path)[0]
    W, H = int(mt.split()[1]), int(mt.split()[2])
    name = next((l.split(None, 1)[1] for l in mt.splitlines() if l.startswith("MAP_NAME")), "?")
    hist = collections.defaultdict(list)
    out = []
    for t in turns(path, render_text=True):
        if t.team != us:
            continue
        try:
            sc = scene(t, W, H)
        except Exception:
            sc = None
        hist[t.did].append((t.round, t.head, sc, t.action, t.arg, t.length, t.born_round, t.born_len))
        if t.round < 150 and t.length >= 3 and t.outcome == "wall" and sc and set(sc.values()) <= {"wall", "own body"}:
            h = hist[t.did]
            k = len(h) - 1
            back = 0
            while k >= 0 and h[k][2] is not None and sum(v == "free" for v in h[k][2].values()) <= 1:
                k -= 1
                back += 1
            choice = h[k] if k >= 0 else None
            out.append({"map": name, "back": back, "born_round": t.born_round, "born_len": t.born_len,
                        "death_round": t.round, "turns_alive": len(h),
                        "choice": None if choice is None else {"round": choice[0], "scene": choice[2],
                                                                "action": choice[3], "arg": choice[4], "L": choice[5]},
                        "trace": [(r, a, g, L, "".join(v[0] if v != "free" else "." for v in (s or {}).values()))
                                  for r, _, s, a, g, L, _, _ in h[-6:]]})
    return out


def main():
    jobs = []
    for d in sys.argv[1:]:
        idx = json.load(open(os.path.join(d, "index.json"), encoding="utf-8"))
        for gid in idx["games"]:
            p = os.path.join(d, gid + ".replay")
            if os.path.exists(p):
                jobs.append((p, idx["us"]))
    with mp.Pool(14) as pool:
        res = [r for rs in pool.map(one, jobs) for r in rs]
    print(f"{len(res)} pocket deaths")
    nochoice = [r for r in res if r["choice"] is None]
    print(f"  never had a real choice since birth: {len(nochoice)}  (born as a split child: "
          f"{sum(1 for r in nochoice if r['born_round'] is not None and r['born_round'] > 0)})")
    c = collections.Counter(r["back"] for r in res if r["choice"] is not None)
    print("  turns between the last real choice and death:", sorted(c.items())[:10])
    alive = collections.Counter(min(r["turns_alive"], 10) for r in res)
    print("  turns the dragon lived (10 = 10+):", sorted(alive.items()))
    bl = collections.Counter((r["born_len"], r["turns_alive"] <= 3) for r in res)
    print("  (length at birth, lived <= 3 turns):", bl.most_common(6))
    for r in res[:8]:
        print("  e.g.", r["map"], "died r", r["death_round"], "born r", r["born_round"], "len", r["born_len"],
              "lived", r["turns_alive"], "trace (round, action, arg, L, NESW: w=wall o=own a=ally e=enemy p=portal .=free):",
              r["trace"])


if __name__ == "__main__":
    main()
