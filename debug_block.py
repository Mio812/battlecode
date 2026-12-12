import collections, os, sys, tempfile
import rl_env
from obsfeat import parse_block
from replay_state import events, turns
from rl_worker import _proc, _policy
from tune import write_params
import json

def main():
    cfg = write_params("tune_runs/_mech/dbg", json.load(open("candBX.json")))
    me = _proc(cfg)
    opp = rl_env.Team(_policy("bc2_c.npz"), greedy=True)
    r = rl_env.play("schooltime", me, opp, 6001, keep_replay=True)
    p = os.path.join(tempfile.mkdtemp(), "g.replay"); open(p, "wb").write(r["replay"])
    map_text, _, _, evs = events(p)
    W, H = int(map_text.split()[1]), int(map_text.split()[2])
    snaps = {}
    def hook(rnd, bodies, team, pearls):
        occ = {}
        for did, cells in bodies.items():
            for i, c in enumerate(cells):
                occ[c] = (team[did], did, i)
        snaps[rnd] = (occ, set(pearls))
    blocks = {}
    for t in turns(p, round_hook=hook):
        blocks[(t.did, t.round)] = t
    rnd, spawned, found = -1, set(), 0
    for ev in evs:
        if ev[0] == "round":
            rnd = ev[1] if ev[1] is not None else rnd + 1; spawned = set()
            if rnd > 150: break
        elif ev[0] == "tile" and ev[2] and rnd >= 0:
            spawned.add(tuple(ev[1]))
        elif ev[0] == "countdown" and rnd >= 0 and tuple(ev[1]) not in spawned:
            cell = ev[1][1] * W + ev[1][0]
            occ, pearls = snaps.get(rnd, ({}, set()))
            o = occ.get(cell)
            if o and o[0] == "A" and o[2] == 0 and cell not in pearls:
                t = blocks.get((o[1], rnd - 1))
                if t is None: continue
                ob = parse_block(t.text, W, H)
                x, y = cell % W, cell // W
                line = next((l for l in t.text.split("\n") if l.startswith(f"{x} {y} ")), None)
                print(f"round {rnd}: our dragon {o[1]} head blocked tile ({x},{y}); at round {rnd-1} it saw '{line}' "
                      f"(ptime {ob['ptime'].get(cell)}) L={ob['L']} and did {t.action} {t.arg}")
                found += 1
                if found >= 6: return

main()
