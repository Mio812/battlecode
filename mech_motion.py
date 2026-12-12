"""How do single dragons move in the opening? For each side, per dragon: net displacement over 10 rounds (straight
sweeping ~10, wiggling ~2-4), and new tiles brought into view per round (the 7x7 window's fresh cells)."""
import collections
import json
import multiprocessing as mp
import os
import sys

from replay_state import turns

END = 150


def tdist(a, b, W, H):
    ax, ay, bx, by = a % W, a // W, b % W, b // W
    dx, dy = abs(ax - bx), abs(ay - by)
    return min(dx, W - dx) + min(dy, H - dy)


def one(job):
    path, us = job
    from replay_state import game_info
    gi = game_info(path)
    W, H = gi["W"], gi["H"]
    heads = collections.defaultdict(dict)
    team = {}
    for t in turns(path, render_text=False):
        if t.round >= END:
            break
        heads[t.did][t.round] = t.head
        team[t.did] = t.team
    out = {s: collections.Counter() for s in ("us", "them")}
    for did, h in heads.items():
        side = "us" if team[did] == us else "them"
        rs = sorted(h)
        seen = set()
        for r in rs:
            if r + 10 in h:
                out[side]["disp10"] += tdist(h[r], h[r + 10], W, H)
                out[side]["n10"] += 1
            hx, hy = h[r] % W, h[r] // W
            fresh = 0
            for dy in range(-3, 4):
                for dx in range(-3, 4):
                    c = ((hy + dy) % H) * W + (hx + dx) % W
                    if c not in seen:
                        seen.add(c)
                        fresh += 1
            if r != rs[0]:
                out[side]["fresh"] += fresh
                out[side]["turns"] += 1
    return out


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
        print(f"{side:4s}: net displacement over 10 rounds {t['disp10'] / max(1, t['n10']):.2f} steps   "
              f"new tiles seen per dragon-round {t['fresh'] / max(1, t['turns']):.2f}")


if __name__ == "__main__":
    main()
