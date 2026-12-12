"""Verify replay_state against the engine: every round block the engine really sent must be rebuilt exactly.

  ~/AppData/Roaming/uv/tools/unswbc/Scripts/python.exe verify_replay_state.py BOT_A BOT_B [maps...]
Per map: turns compared, turns that differ, and the first differing lines.
"""
import json
import os
import sys
import tempfile

import unswbc.engine as E
from unswbc import cli

from replay_state import turns

LADDER = ["autarky", "big_empty", "default", "default_small", "devil", "dilemma",
          "queen_of_spades", "schooltime", "stronghold", "trauma", "trophy"]


def capture(mp, a, b, seed, replay_path):
    cap = []
    orig = E.EngineModule.run

    def run(self, map_bytes, bot_reply, on_death=None, bot_spawn=None, on_notice=None, debug=E.DEBUG_ALL, seed=0):
        def br(did, inp):
            cap.append((did, inp.decode(errors="replace")))
            return bot_reply(did, inp)
        return orig(self, map_bytes, br, on_death, bot_spawn, lambda line: None, debug, seed)

    E.EngineModule.run = run
    old = sys.stdout
    sys.stdout = open(os.devnull, "w")
    try:
        cli.main(["run", mp, a, b, "--seed", str(seed), "-o", replay_path])
    finally:
        sys.stdout.close()
        sys.stdout = old
        E.EngineModule.run = orig
    return cap


def main():
    a, b = sys.argv[1], sys.argv[2]
    maps = sys.argv[3:] or LADDER
    tmp = tempfile.mkdtemp()
    for name in maps:
        rp = os.path.join(tmp, name + ".replay")
        cap = capture(os.path.join("maps", name + ".map"), a, b, 1, rp)
        got = {}
        for did, text in cap:
            got.setdefault(did, []).append(text)
        n = bad = 0
        examples = []
        seen = {}
        for t in turns(rp):
            k = seen.get(t.did, 0)
            seen[t.did] = k + 1
            real = got.get(t.did, [])
            if k >= len(real):
                bad += 1
                if len(examples) < 3:
                    examples.append(f"r{t.round} d{t.did}: no captured input #{k}")
                continue
            n += 1
            want = [l for l in real[k].splitlines() if l.strip()]
            have = [l for l in t.text.splitlines() if l.strip()]
            if want != have:
                bad += 1
                if len(examples) < 3:
                    diff = [(i, w, h) for i, (w, h) in enumerate(zip(want, have)) if w != h][:4]
                    examples.append(f"r{t.round} d{t.did} k{k}: len {len(want)}/{len(have)} {diff}")
        extra = sum(len(v) for v in got.values()) - sum(seen.values())
        print(json.dumps({"map": name, "turns": n, "differ": bad, "uncaptured_or_extra": extra,
                          "examples": examples}), flush=True)


if __name__ == "__main__":
    main()
