"""Death forensics across maps: runs probe.py for each map/seed and aggregates the death taxonomy.

  python forensics.py BOT_A BOT_B [--seeds 1] [--maps ...] [--jobs 8]
BOT_A should be built with DIAG on (params P={"DIAG": True}) so every death can be classified.
"""
import argparse
import collections
import concurrent.futures as cf
import json
import os
import subprocess

ROOT = os.path.dirname(os.path.abspath(__file__))
PY = os.path.join(os.path.expanduser("~"), "AppData", "Roaming", "uv", "tools", "unswbc", "Scripts", "python.exe")


def one(mp, a, b, seed):
    out = subprocess.run([PY, "probe.py", os.path.join("maps", mp + ".map"), a, b, "--seed", str(seed)],
                         cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace").stdout
    line = out.strip().splitlines()[-1] if out.strip() else "{}"
    try:
        return mp, seed, json.loads(line)
    except ValueError:
        return mp, seed, {"error": out[-300:]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bot_a")
    ap.add_argument("bot_b")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1])
    ap.add_argument("--maps", nargs="+", default=None)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--team", default="A")
    args = ap.parse_args()
    maps = args.maps or ["autarky", "big_empty", "default", "default_small", "devil", "dilemma", "queen_of_spades", "schooltime", "stronghold", "trauma", "trophy"]

    cause, cause_len, acts, exc = collections.Counter(), collections.Counter(), collections.Counter(), collections.Counter()
    trig = collections.Counter()
    block = collections.Counter()
    friendly = 0
    per_map = []
    with cf.ThreadPoolExecutor(args.jobs) as pool:
        for mp, seed, d in pool.map(lambda x: one(*x), [(m, args.bot_a, args.bot_b, s) for m in maps for s in args.seeds]):
            if "error" in d:
                print("ERROR", mp, seed, d["error"])
                continue
            t = d[args.team]
            cause.update(t["cause"])
            cause_len.update(t["cause_len"])
            acts.update(t["acts"])
            trig.update(t.get("trigger", {}))
            block.update(t.get("block", {}))
            exc.update(d.get("exceptions", {}))
            friendly += d.get("friendly_headon_rounds", 0)
            per_map.append((mp, seed, d["winner"], t["peak_longest"], t["final_max"], t["eaten"], t["died_length"],
                            sum(t["cause"].values())))

    print(f"{'map':16s} seed win  peakL finalMax eaten diedL deaths")
    for r in sorted(per_map):
        print(f"{r[0]:16s} {r[1]:>4} {str(r[2]):>4} {r[3]:>6} {r[4]:>8} {r[5]:>5} {r[6]:>5} {r[7]:>6}")
    total = sum(cause.values())
    if per_map:
        n = len(per_map)
        cornered = sum(v for k, v in cause.items() if k.startswith("cornered"))
        print(f"\nSUMMARY {args.bot_a}: deaths {total} | cornered {100 * cornered / max(total, 1):.1f}% | "
              f"avg peak longest {sum(r[3] for r in per_map) / n:.1f} | avg final longest {sum(r[4] for r in per_map) / n:.1f} | "
              f"eaten {sum(r[5] for r in per_map)} | length lost to deaths {sum(r[6] for r in per_map)}")
    print(f"\nteam {args.team} deaths by forensic class ({total} deaths):")
    for k, v in cause.most_common():
        print(f"  {v:6d}  {100 * v / max(total, 1):5.1f}%   length lost {cause_len[k]:6d}   {k}")
    print("\ndecision mix (turns):", dict(acts.most_common()))
    print("\nwhat triggers emergency splits (E) and last resorts (L): act, length, non-fatal moves, best area")
    for k, v in trig.most_common(18):
        print(f"  {v:6d}  {k}")
    names = {".": "free", "k": "kelp", "p": "portal", "s": "own body", "a": "ally body", "A": "ally head",
             "e": "enemy body", "E": "enemy head"}
    tot_sides = sum(block.values())
    if tot_sides:
        print("\nwhat surrounds a cornered dragon (all 4 sides, E+L turns):")
        for k, v in block.most_common():
            print(f"  {100 * v / tot_sides:5.1f}%  {names.get(k, k)}")
    print("friendly head-on rounds:", friendly)
    print("exceptions:", dict(exc.most_common(5)) or "none")


if __name__ == "__main__":
    main()
