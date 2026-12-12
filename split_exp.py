"""Split-policy mechanism experiment: one knob at a time, measured by the engine probe.

Every variant = the reference (v3c: spread-out fix) with ONE split knob changed. Each plays the reference on all
maps from both sides. Reported per variant and per supply regime (abundant vs scarce): win rate, how games end,
our longest / total length at the end, dragons alive, deaths, and how often WE are wiped out.
  python split_exp.py [--seeds 1] [--jobs 10]
"""
import argparse
import collections
import concurrent.futures as cf
import json
import os
import shutil
import subprocess

ROOT = os.path.dirname(os.path.abspath(__file__))
PY = os.path.join(os.path.expanduser("~"), "AppData", "Roaming", "uv", "tools", "unswbc", "Scripts", "python.exe")
REF_P = {"W_ALLY": 15.0, "W_ALLYHEAD": 300.0}
VARIANTS = {                               # name -> knob change on top of the reference
    "BASE": {},
    "MINLEN16": {"SPLIT_MIN_LEN": 16},
    "MINLEN32": {"SPLIT_MIN_LEN": 32},
    "UNTIL0": {"SPLIT_UNTIL": 0},
    "UNTIL150": {"SPLIT_UNTIL": 150},
    "CAP8": {"TEAM_CAP": 8},
    "CAP64": {"TEAM_CAP": 64},
}
ABUNDANT = {"devil", "stronghold", "trauma", "dilemma", "big_empty", "autarky", "schooltime", "arena"}


def build(name, knob):
    d = os.path.join(ROOT, "sx_" + name)
    if os.path.exists(d):
        shutil.rmtree(d)
    shutil.copytree(os.path.join(ROOT, "v3"), d, ignore=shutil.ignore_patterns("__pycache__"))
    with open(os.path.join(d, "params.py"), "w", encoding="utf-8") as fh:
        fh.write("P = " + repr({**REF_P, **knob}) + "\n")
    return "sx_" + name


def one(task):
    name, bot, ref, mp, side, seed = task
    a, b = (bot, ref) if side == "A" else (ref, bot)
    for _ in range(2):                     # one retry: very high concurrency can upset the toolkit's rebuild
        out = subprocess.run([PY, "probe.py", os.path.join("maps", mp + ".map"), a, b, "--seed", str(seed)],
                             cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace").stdout
        try:
            d = json.loads(out.strip().splitlines()[-1])
        except (ValueError, IndexError):
            d = {"error": out[-200:]}
        if "error" not in d:
            return name, mp, side, seed, d
    return name, mp, side, seed, d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[1])
    ap.add_argument("--jobs", type=int, default=10)
    ap.add_argument("--out", default="split_exp_results.json")
    ap.add_argument("--reuse", action="store_true", help="aggregate the saved results instead of playing")
    args = ap.parse_args()
    if args.reuse:
        with open(os.path.join(ROOT, args.out), encoding="utf-8") as fh:
            results = json.load(fh)
    else:
        maps = ["autarky", "big_empty", "default", "default_small", "devil", "dilemma", "queen_of_spades", "schooltime", "stronghold", "trauma", "trophy"]
        ref = build("REF", {})
        bots = {n: build(n, k) for n, k in VARIANTS.items()}
        tasks = [(n, bots[n], ref, mp, side, s) for n in VARIANTS for mp in maps for side in "AB" for s in args.seeds]
        results = []
        with cf.ThreadPoolExecutor(args.jobs) as pool:
            for r in pool.map(one, tasks):
                results.append(r)
        with open(os.path.join(ROOT, args.out), "w", encoding="utf-8") as fh:
            json.dump(results, fh)             # results to disk before printing (Kaggriculture rule)

    agg = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(list)))
    errors = 0
    for name, mp, side, seed, d in results:
        if "error" in d:
            errors += 1
            continue
        me = d[side]
        won = d["winner"] == side
        draw = d["winner"] is None
        by_elim = d["end_reason"] == 0
        regime = "abundant" if mp in ABUNDANT else "scarce"
        for key in (regime, "all"):
            g = agg[name][key]
            g["score"].append(1.0 if won else 0.5 if draw else 0.0)
            g["we_wiped"].append(1.0 if (by_elim and not won and not draw) else 0.0)
            g["they_wiped"].append(1.0 if (by_elim and won) else 0.0)
            g["longest"].append(me["final_max"])
            g["total"].append(me["final_total"])
            g["dragons"].append(me["final_dragons"])
            g["deaths"].append(sum(me["deaths"].values()))

    def m(v):
        return sum(v) / len(v) if v else float("nan")

    print(f"errors: {errors}")
    for regime in ("abundant", "scarce", "all"):
        print(f"\n== {regime} maps ==")
        print(f"{'variant':10s} {'n':>3s} {'score':>6s} {'weWiped':>8s} {'theyWiped':>9s} {'longest':>8s} {'total':>7s} {'dragons':>8s} {'deaths':>7s}")
        for name in VARIANTS:
            g = agg[name][regime]
            print(f"{name:10s} {len(g['score']):>3d} {m(g['score']):>6.2f} {m(g['we_wiped']):>8.2f} {m(g['they_wiped']):>9.2f}"
                  f" {m(g['longest']):>8.1f} {m(g['total']):>7.1f} {m(g['dragons']):>8.1f} {m(g['deaths']):>7.1f}")


if __name__ == "__main__":
    main()
