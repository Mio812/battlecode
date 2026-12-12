"""The turn BEFORE a trapped death: what did the dragon see when it stepped into the pocket it died in? For each of
our deaths (length >= 3, 'wall', first 150 rounds, trapped with only walls/own body around): the move it made the turn
before, how many walls the destination had, whether a pearl lay there, and what the other three moves offered.

  python death_entry.py DIR [DIR ...]
"""
import collections
import json
import multiprocessing as mp
import os
import sys

from death_scene import parse, scene
from replay_state import events, turns

OFF = {"N": (0, -1), "E": (1, 0), "S": (0, 1), "W": (-1, 0)}


def walls_at(hz, vt, cx, cy):
    """walls around window cell (cx, cy) from the window's edge lines (None if the cell's edges are not all in view)"""
    try:
        return sum(e == "w" for e in (hz[cy][cx], hz[cy + 1][cx], vt[cy][cx], vt[cy][cx + 1]))
    except IndexError:
        return None


def one(job):
    path, us = job
    mt = events(path)[0]
    W, H = int(mt.split()[1]), int(mt.split()[2])
    name = next((l.split(None, 1)[1] for l in mt.splitlines() if l.startswith("MAP_NAME")), "?")
    last = {}
    out = []
    for t in turns(path, render_text=True):
        if t.team != us:
            continue
        if t.round < 150 and t.length >= 3 and t.outcome == "wall":
            try:
                sc = scene(t, W, H)
            except Exception:
                sc = None
            prev = last.get(t.did)
            if sc and prev is not None and set(sc.values()) <= {"wall", "own body"}:
                p = prev
                x0, y0, tiles, bodies, hz, vt = parse(p.text)
                psc = scene(p, W, H)
                mv = (p.arg or "?")[:1] if p.action == "move" else p.action
                info = {"map": name, "round": t.round, "L": t.length, "prev_action": p.action, "prev_arg": p.arg,
                        "prev_scene": psc, "L_prev": p.length}
                if mv in OFF:
                    dx, dy = OFF[mv]
                    cx, cy = 3 + dx, 3 + dy
                    info["dest_walls"] = walls_at(hz, vt, cx, cy)
                    tl = tiles[cy * 7 + cx]
                    info["dest_pearl"] = tl[2]
                    info["free_alts"] = sum(1 for d, v in psc.items() if d != mv and v == "free")
                out.append(info)
        last[t.did] = t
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
    print(f"{len(res)} pocket deaths with the turn before known ({len(jobs)} games)")
    c = collections.Counter((r.get("prev_action"), r.get("dest_walls"), r.get("dest_pearl"), r.get("free_alts")) for r in res)
    print("  (action the turn before, walls around its destination, pearl there, other free moves it had): count")
    for k, v in c.most_common(15):
        print(f"     {v:4d}  {k}")
    m = collections.Counter(r["map"] for r in res)
    print("  by map (per game on that map is in the next column):", dict(m.most_common()))
    lens = collections.Counter((r["L_prev"], r["L"]) for r in res)
    print("  (length before, length at death):", lens.most_common(8))
    for r in res[:4]:
        print("  e.g.", r)


if __name__ == "__main__":
    main()
