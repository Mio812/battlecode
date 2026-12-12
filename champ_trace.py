"""Play one local game and trace our champion: every 10 rounds from FROM, our longest dragon (id, length), the number
of our dragons, and what happened to earlier longest dragons (died how / split).

  python champ_trace.py CAND.json MAP SEED SIDE [OPP] [FROM]
"""
import collections
import json
import os
import sys
import tempfile

import rl_env
from replay_state import turns
from rl_worker import _policy, _proc
from tune import write_params


def main():
    cand, mp_, seed, side = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
    opp = sys.argv[5] if len(sys.argv) > 5 else "proc:rl_opp/v8bc.exe"
    start = int(sys.argv[6]) if len(sys.argv) > 6 else 200
    me = _proc(write_params(os.path.join("tune_runs", "_mech", "trace"), json.load(open(cand))))
    op = _proc(opp) if opp.startswith("proc:") else rl_env.Team(_policy(opp), greedy=True)
    a, b = (me, op) if side == "A" else (op, me)
    r = rl_env.play(mp_, a, b, seed, keep_replay=True)
    tmp = os.path.join(tempfile.mkdtemp(), "g.replay")
    open(tmp, "wb").write(r["replay"])
    deaths = []
    rows = collections.defaultdict(list)
    acts = collections.defaultdict(list)
    for t in turns(tmp, render_text=False, deaths=deaths):
        if t.round >= start:
            rows[t.round].append((t.team, t.did, t.length, t.head))
            if t.team == side and t.action in ("split",):
                acts[t.did].append((t.round, t.action, t.arg, t.length))
    print("winner", r["winner"], "we are", side)
    champs = []
    for rnd in range(start, 500, 10):
        mine = [x for x in rows.get(rnd, []) if x[0] == side]
        theirs = [x for x in rows.get(rnd, []) if x[0] != side]
        if not mine:
            continue
        top = max(mine, key=lambda x: x[2])
        champs.append(top[1])
        print(f"r{rnd}: our longest id {top[1]} L{top[2]}  our dragons {len(mine)} total {sum(x[2] for x in mine)}   "
              f"their longest {max((x[2] for x in theirs), default=0)} dragons {len(theirs)}")
    for did in dict.fromkeys(champs):
        d = [x for x in deaths if x[1] == did]
        print(f"  champion id {did}: splits {acts.get(did, [])[:6]}  death {d[0][:5] if d else 'alive at end'}")


if __name__ == "__main__":
    main()
