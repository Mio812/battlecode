"""First ROUNDS rounds of one ladder game: every death of ours (round, id, length, cause, what the dragon saw: NESW),
plus our splits, and the initial dragons' fate.

  python early_trace.py REPLAY US [ROUNDS]
"""
import sys

from death_scene import scene
from replay_state import events, turns


def main():
    path, us = sys.argv[1], sys.argv[2]
    upto = int(sys.argv[3]) if len(sys.argv) > 3 else 30
    mt = events(path)[0]
    W, H = int(mt.split()[1]), int(mt.split()[2])
    deaths = []
    last = {}
    for t in turns(path, render_text=True, deaths=deaths):
        if t.round > upto:
            break
        if t.team != us:
            continue
        if t.action == "split":
            print(f"r{t.round} id {t.did} L{t.length} SPLIT {t.arg}")
        if t.outcome not in (None, "alive"):
            try:
                sc = scene(t, W, H)
                sc = "".join(v[0] if v != "free" else "." for v in sc.values())
            except Exception:
                sc = "?"
            print(f"r{t.round} id {t.did} L{t.length} {t.action} {t.arg} -> {t.outcome}  sides NESW {sc}  born {t.born_round}/{t.born_len}")
        last[t.did] = t
    for rnd, did, team, L, cause, head, cur in deaths:
        if team == us and rnd <= upto and (last.get(did) is None or last[did].outcome in (None, "alive")):
            print(f"r{rnd} id {did} L{L} died {cause} during another's turn (id {cur})")


if __name__ == "__main__":
    main()
