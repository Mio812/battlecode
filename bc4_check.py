"""Two checks of the C++ policy bot on REAL expert states (top_replays):
  1. feature parity: the bot's features (BC_DUMP) == bc_data.features for the same round blocks
  2. imitation: how often the bot's action equals the expert's actual action (BC_ONLY, with our safety vetoes)

  python bc_check.py EXE GAME_ID [GAME_ID ...]
"""
import collections
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

import bc_data
import bc4_data
from obsfeat import parse_block
from replay_state import game_info, turns
from shadow import action_of

LF = "\n"


def run(exe, did, team, W, H, blocks, params):
    d = tempfile.mkdtemp()
    open(os.path.join(d, "params.txt"), "w").write(params)
    stream = f"ID {did}{LF}TEAM {team}{LF}MAP {W} {H}{LF}UNIT_LIMIT 64{LF}" + LF.join(blocks) + LF
    out = subprocess.run([exe], input=stream.encode(), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, cwd=d,
                         timeout=300).stdout.decode(errors="replace").replace("\r\n", LF)
    return out.split("ENDTURN" + LF)[:len(blocks)]


def main():
    exe = os.path.abspath(sys.argv[1])
    src = os.environ.get("BC_SRC", "top_live4")
    teams = {int(x) for x in os.environ.get("BC_TEAMS", "264,91,213,566,306,842,55,952,112,87").split(",")}
    idx = json.load(open(os.path.join(src, "index.json"), encoding="utf-8"))
    feat = collections.Counter()
    imit = collections.Counter()
    for gid in sys.argv[2:]:
        r = idx[gid]
        sides = [s for s in "AB" if r.get("team" + s + "Id") in teams]
        path = os.path.join(src, gid + ".replay")
        info = game_info(path)
        W, H = info["W"], info["H"]
        mapname = bc_data.map_key(r["map"])
        by = {}
        for t in turns(path):
            if t.team in sides:
                by.setdefault(t.did, []).append(t)
        for did, ts in list(by.items())[:40]:
            blocks = [t.text for t in ts]
            outs = run(exe, did, ts[0].team, W, H, blocks, "BC_DUMP 1\nBC_ONLY 1\nBC_SPLIT 1\nBC_BLIND_FEAT 1\n")
            for t, o in zip(ts, outs):
                # 1. features
                line = next((l for l in o.splitlines() if l.startswith("LOG BCF")), None)
                if line is None:
                    feat["missing"] += 1
                    continue
                parts = line.split()
                g_cc = np.array([int(v) for v in parts[3].strip(",").split(",")], np.int32)
                s_cc = np.array([float(v) for v in parts[4].strip(",").split(",")], np.float32)
                g_py, s_py = bc4_data.blind_features(parse_block(t.text, W, H), t.did, t.team)
                g_py = g_py.reshape(-1).astype(np.int32)
                feat["turns"] += 1
                gd = np.nonzero(g_cc != g_py)[0]
                if len(gd):
                    feat["grid_diff_turns"] += 1
                    for k in gd[:3]:
                        feat[f"grid_ch{k // 49}"] += 1
                sd = np.nonzero(np.abs(s_cc - s_py) > 1e-3)[0]
                if len(sd):
                    feat["scal_diff_turns"] += 1
                    for k in sd[:3]:
                        feat[f"scal_{k}"] += 1
                # 2. imitation
                y, _ = bc_data.label(t)
                a = action_of(o)
                ours = ("NESW".index(a[1][0]) if a and a[0] == "move" and a[1][0] in "NESW" else
                        (4 if a and a[0] == "split" and a[1] >= 2 else 5))
                imit["n"] += 1
                imit["same"] += int(ours == y)
    print("features:", dict(feat))
    print(f"imitation: {imit['same']}/{imit['n']} = {imit['same'] / max(1, imit['n']):.3f}")


if __name__ == "__main__":
    main()
