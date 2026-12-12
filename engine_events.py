"""First differing EVENT between a ladder replay and the local engine re-run with the recorded actions."""
import json
import os
import sys
import tempfile

import engine_check
import rl_env
from replay_state import events


def main():
    d, gid = sys.argv[1], sys.argv[2]
    g = json.load(open(os.path.join(d, "games.json"), encoding="utf-8"))[gid]
    path = os.path.join(d, gid + ".replay")
    engine_check.rerun(path, g["map"].lower().replace(" ", "_"), int(g["seed"], 16))
    raw = rl_env.engine().replay("A", "B")
    tmp = os.path.join(tempfile.mkdtemp(), "local.replay")
    open(tmp, "wb").write(raw)
    keep = ("round", "tile", "death", "split", "action")    # the ladder hides pearl countdowns (and init updates)
    def norm(e):                                           # action events: drop the CPU-points count
        return e[:5] if e[0] == "action" else e
    ea = [norm(e) for e in events(path)[3] if e[0] in keep]
    eb = [norm(e) for e in events(tmp)[3] if e[0] in keep]
    rnd = -1
    for i, (x, y) in enumerate(zip(ea, eb)):
        if x[0] == "round":
            rnd = x[1] if x[1] is not None else rnd + 1
        if x != y:
            print(f"first different event #{i} in round {rnd}:\n  ladder: {x}\n  local:  {y}")
            for k in range(max(0, i - 6), i):
                print("   before:", ea[k])
            return
    print("all compared events identical", len(ea), len(eb))


if __name__ == "__main__":
    main()
