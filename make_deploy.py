"""Build a deployable bot directory from the current tunebot (latest v8/main.cpp + map db) and a candidate's params:
BOTDIR/params.txt = the fixed switches + the candidate json, then gen_cpp_data.py bakes params and map data in (the
judge runs C++ bots with no files).

  python make_deploy.py BOTDIR CAND.json
then check judge CPU (wasm sandbox) and wasm/native equality with `unswbc run ... --sandbox` as for v12.
"""
import json
import os
import shutil
import subprocess
import sys

FIXED = {"BC_W": 0, "BC_ONLY": 0, "BC_SPLIT": 0, "SEARCH_W": 0, "DIAG": 0}


def main():
    bot, cand = sys.argv[1], sys.argv[2]
    if os.path.exists(bot):
        shutil.rmtree(bot)
    shutil.copytree("tunebot", bot)
    shutil.copy(os.path.join("v8", "main.cpp"), os.path.join(bot, "main.cpp"))
    p = json.load(open(cand))
    with open(os.path.join(bot, "params.txt"), "w") as f:
        for k, v in {**FIXED, **p}.items():
            f.write(f"{k} {v}\n")
    print(bot, len(p), "params from", cand)
    subprocess.run([sys.executable, "gen_cpp_data.py", bot], check=True)


if __name__ == "__main__":
    main()
