"""Decision parity between the Python v6.2 and a C++ port on REAL game states: every dragon's exact round blocks
(rebuilt from a replay by replay_state, verified 0-diff against the engine) are fed to both bots; their actions
(MOVE / SPLIT) are compared turn by turn. A port is right when the decisions match, whatever the game outcome.

  python parity.py PY_BOT CPP_EXE REPLAY [REPLAY ...]      (side analysed: our own, from the replay's index.json)
"""
import collections
import json
import os
import subprocess
import sys

from replay_state import game_info, turns
from shadow import Shadow, action_of

CRLF = "\r\n"
LF = "\n"


def run_exe(exe, did, team, W, H, blocks):
    stream = f"ID {did}{LF}TEAM {team}{LF}MAP {W} {H}{LF}UNIT_LIMIT 64{LF}" + LF.join(blocks) + LF
    out = subprocess.run([exe], input=stream.encode(), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                         timeout=120).stdout.decode(errors="replace")
    out = out.replace(CRLF, LF)                  # a Windows build writes CRLF
    return out.split("ENDTURN" + LF)[:len(blocks)]


def main():
    py_bot, exe = sys.argv[1], os.path.abspath(sys.argv[2])
    sh = Shadow(py_bot)
    tot = collections.Counter()
    examples = []
    for path in sys.argv[3:]:
        idx = json.load(open(os.path.join(os.path.dirname(path), "index.json"), encoding="utf-8"))
        us = idx["us"].upper()
        info = game_info(path)
        W, H = info["W"], info["H"]
        by = {}
        for t in turns(path):
            if t.team == us:
                by.setdefault(t.did, []).append(t)
        for did, ts in by.items():
            blocks = [t.text for t in ts]
            a_py = sh.run(did, us, W, H, blocks)
            a_cc = run_exe(exe, did, us, W, H, blocks)
            for t, p, c in zip(ts, a_py, a_cc):
                ap, ac = action_of(p), action_of(c)
                tot["turns"] += 1
                if ap == ac:
                    tot["same"] += 1
                else:
                    kind = f"{ap[0] if ap else None}->{ac[0] if ac else None}"
                    tot["diff " + kind] += 1
                    if len(examples) < 12:
                        examples.append((info["map"], t.round, did, t.length, ap, ac))
    n = max(1, tot["turns"])
    print(f"turns {tot['turns']}  identical {tot['same'] / n:.2%}")
    for k, v in sorted(tot.items()):
        if k.startswith("diff"):
            print(f"  {k}: {v}")
    for e in examples:
        print("  e.g.", e)


if __name__ == "__main__":
    main()
