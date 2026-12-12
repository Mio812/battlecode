"""Verify the .map decoder edge-by-edge against the windows the engine actually sends to dragons.

  ~/AppData/Roaming/uv/tools/unswbc/Scripts/python.exe verify_mapdata.py MAP BOT_A BOT_B
Prints: edges checked, kelp the decoder missed, phantom kelp the decoder invented, portal id mismatches.
"""
import json
import os
import sys

import unswbc.engine as E
from unswbc import cli

from mapdata_build import decode, window_edges

STATE = {"checked": 0, "missed": 0, "phantom": 0, "portal_bad": 0, "turns": 0, "examples": []}


def main():
    mp, a, b = sys.argv[1], sys.argv[2], sys.argv[3]
    m = decode(mp)
    W, H = m["W"], m["H"]
    orig = E.EngineModule.run

    def run(self, map_bytes, bot_reply, on_death=None, bot_spawn=None, on_notice=None, debug=E.DEBUG_ALL, seed=0):
        def br(did, inp):
            try:
                kelp, portal, seen = window_edges(inp.decode(errors="replace"), W, H)
            except Exception as exc:            # a parse failure is itself a finding
                STATE["examples"].append(f"parse error: {exc!r}")
                return bot_reply(did, inp)
            STATE["turns"] += 1
            for side in seen:
                STATE["checked"] += 1
                in_map = side in m["kelp"]
                in_win = side in kelp
                if in_win and not in_map:
                    STATE["missed"] += 1
                    if len(STATE["examples"]) < 5:
                        STATE["examples"].append(f"missed kelp {side} (x={side[0] % W},y={side[0] // W},d={side[1]})")
                elif in_map and not in_win:
                    STATE["phantom"] += 1
                    if len(STATE["examples"]) < 5:
                        STATE["examples"].append(f"phantom kelp {side} (x={side[0] % W},y={side[0] // W},d={side[1]})")
                if (side in portal) != (side in m["portal"]) or (side in portal and portal[side] != m["portal"][side]):
                    STATE["portal_bad"] += 1
            return bot_reply(did, inp)

        return orig(self, map_bytes, br, on_death, bot_spawn, lambda line: None, debug, seed)

    E.EngineModule.run = run
    devnull = open(os.devnull, "w")
    old = sys.stdout
    sys.stdout = devnull
    try:
        cli.main(["run", mp, a, b, "--seed", "1", "--no-replay"])
    finally:
        sys.stdout = old
    print(json.dumps({"map": os.path.basename(mp), **STATE}))


if __name__ == "__main__":
    main()
