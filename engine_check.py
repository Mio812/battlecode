"""Does our local engine (toolkit 1.1.0's wasm) still play by the ladder's rules? The toolkit went 1.1.0 -> 1.2.2 on
2026-09-27 with no changelog. Re-run ladder games in the local engine with the ladder's own seed, every dragon
replaying exactly the action the replay recorded for it, and compare the outcome round by round.

  python engine_check.py BATTLE_DIR [GAME_ID ...]
"""
import json
import os
import sys

import rl_env
from replay_state import game_info, turns

LF = "\n"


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


def rerun(path, map_name, seed):
    acts = recorded(path)
    raw = open(os.path.join("maps_ladder", map_name + ".map"), "rb").read()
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

    res = rl_env.engine().run(raw, reply, None, None, lambda s: None, 0, seed)
    return res, missing[0], lengths


def main():
    d = sys.argv[1]
    games = json.load(open(os.path.join(d, "games.json"), encoding="utf-8"))
    ids = sys.argv[2:] or sorted(games)
    for gid in ids:
        g = games[gid]
        path = os.path.join(d, gid + ".replay")
        mp = g["map"].lower().replace(" ", "_")
        res, missing, lengths = rerun(path, mp, int(g["seed"], 16))
        info = game_info(path)
        want = (info.get("winner"), info["A"]["total"] if "A" in info else None, info["B"]["total"] if "B" in info else None)
        got = (res.winner, res.a_length, res.b_length)
        # per-turn lengths as the replay saw them vs as the local engine produced them
        ref = {(t.did, t.round): t.length for t in turns(path, render_text=False)}
        same_len = sum(1 for k, v in ref.items() if lengths.get(k) == v)
        print(f"{gid} {g['map']:16s} ladder: winner {want[0]} lengths {want[1]}/{want[2]}   local: winner {got[0]} "
              f"lengths {got[1]}/{got[2]}   turns matched {same_len}/{len(ref)}  unknown turns {missing}  "
              f"{'SAME' if want == got and same_len == len(ref) else 'DIFFERENT'}", flush=True)


if __name__ == "__main__":
    main()
