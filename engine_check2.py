"""Does the local engine play exactly as the server? Re-run real ladder games (our_replays/<battle>) in the local
engine: the server's own seed (replay header), the replay's own walls and starting dragons in the server's order, the
official map file's pearl beds (TILE lines - a replay leaves them out), and every dragon replaying exactly the action
the replay recorded for it. Compare every dragon's length at every turn, and the result.

  python engine_check2.py MAPDIR BATTLE_DIR [BATTLE_DIR ...]      (MAPDIR: the official map files, e.g. maps127)
"""
import json
import os
import sys

import replay_decode as RD
import rl_env
from replay_state import events, game_info, struct_u64, turns

LF = "\n"
NAMES = {"Around UNSW": "unsw", "Prisoners Dilemma": "dilemma", "Slithery Fight": "slithery_fight",
         "Queen Of Spades": "queen_of_spades", "Tower Defense": "tower_defense"}


def seed_of(path):
    m, root = RD.load(path)
    return struct_u64(root, 8)


def recorded(path):
    acts = {}
    for t in turns(path, render_text=False):
        if t.action == "move" and t.arg:
            acts[(t.did, t.round)] = "MOVE " + t.arg + LF
        elif t.action == "split" and t.arg is not None:
            acts[(t.did, t.round)] = f"SPLIT {t.arg}" + LF
        elif t.action == "suicide":
            acts[(t.did, t.round)] = "SPLIT 1" + LF
        else:
            acts[(t.did, t.round)] = ""
    return acts


def map_text(path, mapdir, name):
    rep = events(path)[0]
    off = open(os.path.join(mapdir, NAMES.get(name, name.lower().replace(" ", "_")) + ".map")).read()
    tiles = {}
    for l in off.splitlines():
        p = l.split()
        if p and p[0] == "TILE":
            tiles[(p[1], p[2])] = l
    out = []
    for l in rep.splitlines():
        p = l.split()
        if p and p[0] == "TILE" and len(p) == 5:
            l = tiles.get((p[1], p[2]), l)
        out.append(l)
    return "\n".join(out) + "\n"


def rerun(path, mapdir, name):
    acts = recorded(path)
    raw = map_text(path, mapdir, name).encode()
    missing = [0]
    lengths = {}

    def reply(did, block):
        head = block[:80].split(b"\n", 3)
        rnd = int(head[0].split()[1])
        lengths[(did, rnd)] = int(head[2].split()[1])
        a = acts.get((did, rnd))
        if a is None:
            missing[0] += 1
            a = ""
        return (a + "PROTOCOL 3" + LF + "ENDTURN" + LF).encode()

    res = rl_env.engine().run(raw, reply, None, None, lambda s: None, 0, seed_of(path))
    return res, missing[0], lengths


def main():
    mapdir = sys.argv[1]
    n_same = n = 0
    for d in sys.argv[2:]:
        idx = json.load(open(os.path.join(d, "index.json"), encoding="utf-8"))
        for gid, g in idx["games"].items():
            path = os.path.join(d, gid + ".replay")
            if not os.path.exists(path):
                continue
            res, missing, lengths = rerun(path, mapdir, g["map"])
            info = game_info(path)
            want = (info.get("winner"), info["A"]["total"] if "A" in info else None, info["B"]["total"] if "B" in info else None)
            got = (res.winner, res.a_length, res.b_length)
            ref = {(t.did, t.round): t.length for t in turns(path, render_text=False)}
            same_len = sum(1 for k, v in ref.items() if lengths.get(k) == v)
            ok = want == got and same_len == len(ref)
            n += 1
            n_same += ok
            print(f"{gid} {g['map']:16s} server: winner {want[0]} totals {want[1]}/{want[2]}   local: winner {got[0]} "
                  f"totals {got[1]}/{got[2]}   turn lengths matched {same_len}/{len(ref)}  unknown turns {missing}  "
                  f"{'SAME' if ok else 'DIFFERENT'}", flush=True)
    print(f"{n_same}/{n} games identical")


if __name__ == "__main__":
    main()
