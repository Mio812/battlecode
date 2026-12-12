"""Where does a local re-run of a ladder game first diverge? Prints the first differing turn and the actions around it."""
import json
import os
import sys

import engine_check
from replay_state import turns


def main():
    d, gid = sys.argv[1], sys.argv[2]
    g = json.load(open(os.path.join(d, "games.json"), encoding="utf-8"))[gid]
    path = os.path.join(d, gid + ".replay")
    res, missing, lengths = engine_check.rerun(path, g["map"].lower().replace(" ", "_"), int(g["seed"], 16))
    ref = [(t.round, t.proc_turn, t.did, t.team, t.length, t.action, t.arg) for t in turns(path, render_text=False)]
    for rnd, pt, did, team, L, act, arg in ref:
        got = lengths.get((did, rnd))
        if got != L:
            print(f"first difference: round {rnd} dragon {did} (team {team}): ladder length {L}, local {got}")
            near = [x for x in ref if rnd - 2 <= x[0] <= rnd and (x[2] == did or x[0] == rnd - 1)]
            for x in near[:30]:
                print("   ", x)
            break
    else:
        print("no difference in lengths")


if __name__ == "__main__":
    main()
