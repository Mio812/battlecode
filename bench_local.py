"""Measure our bot with the SAME yardstick as the ladder's top teams (endgame_scan on saved replays), so local games
compare in absolute terms (longest dragon at round 500, champion growth, how games end) instead of win rate only.

  python bench_local.py BOT OPP [--maps m1 m2 ...] [--seeds 1 2] [--jobs 12]
Replays go to local_replays/BOT_vs_OPP/; results to local_replays/BOT_vs_OPP/scan.json.
"""
import argparse
import json
import multiprocessing as mp
import os
import subprocess

from endgame_scan import scan

LADDER = ["autarky", "default", "devil", "dilemma", "portals", "queen_of_spades", "schooltime",
          "slithery_fight", "trauma", "trophy"]   # the live ladder pool (GET /maps, 2026-09-27)
UNSWBC = os.path.expanduser("~/.local/bin/unswbc")


def one(job):
    mp_, a, b, seed, out = job
    if not os.path.exists(out):
        cmd = ["unswbc", "run", f"maps/{mp_}.map", a, b, "--seed", str(seed), "-o", out, "--no-logs", "--no-draw"]
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, shell=False,
                       env={**os.environ, "PATH": os.path.dirname(UNSWBC) + os.pathsep + os.environ["PATH"]})
    if not os.path.exists(out):
        return {"game": os.path.basename(out), "error": "no replay"}
    r = scan(out)
    r["file"] = os.path.basename(out)
    r["us"] = "A" if os.path.basename(out).startswith("0_") else "B"
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bot")
    ap.add_argument("opp")
    ap.add_argument("--maps", nargs="*", default=LADDER)
    ap.add_argument("--seeds", nargs="*", type=int, default=[1, 2])
    ap.add_argument("--jobs", type=int, default=12)
    args = ap.parse_args()
    d = os.path.join("local_replays", f"{args.bot}_vs_{args.opp}")
    os.makedirs(d, exist_ok=True)
    jobs = []
    for m in args.maps:
        for s in args.seeds:
            jobs.append((m, args.bot, args.opp, s, os.path.join(d, f"0_{m}_{s}.replay")))   # we are A
            jobs.append((m, args.opp, args.bot, s, os.path.join(d, f"1_{m}_{s}.replay")))   # we are B
    with mp.Pool(args.jobs) as pool:
        res = pool.map(one, jobs)
    json.dump(res, open(os.path.join(d, "scan.json"), "w", encoding="utf-8"))
    print(f"{len(res)} games -> {d}/scan.json")


if __name__ == "__main__":
    main()
