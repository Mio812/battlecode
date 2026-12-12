"""Trace one side's longest dragon through a replay: every 10 rounds from FROM its id/length, and the fate of each
dragon that was the longest at some checkpoint (splits with their size, death cause and round).

  python champ_replay.py REPLAY SIDE [FROM]
"""
import collections
import sys

from replay_state import turns


def main():
    path, side = sys.argv[1], sys.argv[2]
    start = int(sys.argv[3]) if len(sys.argv) > 3 else 380
    deaths = []
    rows = collections.defaultdict(list)
    acts = collections.defaultdict(list)
    for t in turns(path, render_text=False, deaths=deaths):
        if t.round >= start and t.team == side:
            rows[t.round].append((t.length, t.did))
            if t.action in ("split", "suicide"):
                acts[t.did].append((t.round, t.action, t.arg, t.length))
    champs = []
    for r in range(start, 500, 10):
        if rows.get(r):
            L, d = max(rows[r])
            champs.append(d)
            print(f"r{r}: longest id {d} L{L}  dragons {len(rows[r])}")
    for d in dict.fromkeys(champs):
        dd = [x for x in deaths if x[1] == d]
        print(f"  id {d}: actions {acts.get(d, [])[:8]}  death {dd[0][:5] if dd else 'alive at end'}")


if __name__ == "__main__":
    main()
