"""Does the deployed C++ bot (RL_MODE) make exactly the decisions the policy made in training (rl_env)?
Plays a game in rl_env with the model (greedy, both sides), records every dragon's raw round blocks and actions,
then feeds each dragon's blocks to the C++ bot built with the same weights and compares action by action.

  python rl_parity.py MODEL.pt BOTDIR MAP [SEED]
BOTDIR must hold the RL bot sources (main.cpp, helper.hpp, bc_net.hpp, mapdb) - its bc_weights.hpp is regenerated.
"""
import collections
import os
import subprocess
import sys
import tempfile

import numpy as np
import torch

import rl_env
from shadow import action_of

LF = "\n"
MINGW = os.path.expanduser(r"~\AppData\Local\Microsoft\WinGet\Packages"
                           r"\BrechtSanders.WinLibs.POSIX.UCRT_Microsoft.Winget.Source_8wekyb3d8bbwe\mingw64\bin")


def build(model, bot):
    subprocess.run([sys.executable, "bc_export.py", bot, model], check=True, stdout=subprocess.DEVNULL)
    subprocess.run([sys.executable, "gen_cpp_data.py", bot], check=True, stdout=subprocess.DEVNULL)
    exe = os.path.join(bot, "rl_parity.exe")
    env = dict(os.environ, PATH=MINGW + os.pathsep + os.environ["PATH"])
    subprocess.run([os.path.join(MINGW, "g++.exe"), "-O2", "-std=c++20", "-static", "-o", exe, os.path.join(bot, "main.cpp")], check=True,
                   env=env)
    return os.path.abspath(exe)


def code(act):
    if act is None:
        return -1
    if act[0] == "move":
        return "NESW".index(act[1][0])
    return 4 if act[1] == 2 else 5


def main():
    model, bot, mp_ = sys.argv[1], sys.argv[2], sys.argv[3]
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 1
    sd = torch.load(model, map_location="cpu")
    pol = rl_env.NumpyPolicy(sd)
    a, b = rl_env.Team(pol, greedy=True, trace=True), rl_env.Team(pol, greedy=True, trace=True)
    r = rl_env.play(mp_, a, b, seed)
    exe = build(model, bot)
    W, H = r["W"], r["H"]
    by = collections.defaultdict(list)
    for did, team, block, act in a.trace + b.trace:
        by[did].append((team, block, act))
    same = diff = 0
    first_turn_diff = 0
    examples = []
    tmp = tempfile.mkdtemp()
    open(os.path.join(tmp, "params.txt"), "w").write("RL_MODE 1\nRL_POS 1\nDIAG 0\n")
    for did, turns in by.items():
        team = turns[0][0]
        stream = f"ID {did}{LF}TEAM {team}{LF}MAP {W} {H}{LF}UNIT_LIMIT 64{LF}" + "".join(t[1] for t in turns)
        out = subprocess.run([exe], input=stream.encode(), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                             cwd=tmp, timeout=300).stdout.decode(errors="replace").replace("\r\n", LF)
        outs = out.split("ENDTURN" + LF)
        for k, (team, block, act) in enumerate(turns):
            got = code(action_of(outs[k])) if k < len(outs) else -2
            if got == act:
                same += 1
            else:
                diff += 1
                first_turn_diff += k == 0
                if len(examples) < 8:
                    examples.append((did, block.split(LF, 1)[0], k, "env", act, "cpp", got))
    print(f"{mp_} seed {seed}: {same + diff} decisions, identical {same} ({same / max(1, same + diff):.4f}), "
          f"different {diff} (of which on a dragon's first turn {first_turn_diff})")
    for e in examples:
        print("  ", e)


if __name__ == "__main__":
    main()
