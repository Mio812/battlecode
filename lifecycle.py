"""Per-dragon lifecycle analysis (what kills long dragons, how fast dragons eat, how long they live).

  python lifecycle.py [--bot v3cD] [--opps v3cD swarm] [--seeds 1] [--jobs 8] [--reuse]
Our bot plays team A (built with DIAG so deaths get a forensic class). Raw results go to disk first.
"""
import argparse
import collections
import concurrent.futures as cf
import json
import os
import statistics as st
import subprocess

ROOT = os.path.dirname(os.path.abspath(__file__))
PY = os.path.join(os.path.expanduser("~"), "AppData", "Roaming", "uv", "tools", "unswbc", "Scripts", "python.exe")
ABUNDANT = {"devil", "stronghold", "trauma", "dilemma", "big_empty", "autarky", "schooltime", "arena"}


def one(task):
    bot, opp, mp, seed = task
    for _ in range(2):
        out = subprocess.run([PY, "probe.py", os.path.join("maps", mp + ".map"), bot, opp, "--seed", str(seed)],
                             cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace").stdout
        try:
            d = json.loads(out.strip().splitlines()[-1])
            if "error" not in d:
                return opp, mp, seed, d
        except (ValueError, IndexError):
            d = {"error": out[-200:]}
    return opp, mp, seed, d


def med(v):
    return st.median(v) if v else float("nan")


def report(rows, label):
    drag = [(mp, x) for _, mp, _, d in rows if "error" not in d for x in d["A"]["dragons"]]
    if not drag:
        return
    print(f"\n==================== {label}  ({len(rows)} games, {len(drag)} of our dragons) ====================")
    by_origin = collections.defaultdict(list)
    for _, x in drag:
        by_origin[x["origin"]].append(x)
    print(f"{'origin':10s} {'n':>5s} {'medLife':>8s} {'meanLife':>9s} {'reach8':>7s} {'reach16':>8s} {'reach32':>8s} {'eaten/drag':>11s} {'died%':>6s}")
    for o, xs in sorted(by_origin.items(), key=lambda kv: -len(kv[1])):
        life = [x["life"] for x in xs]
        print(f"{o:10s} {len(xs):>5d} {med(life):>8.0f} {sum(life) / len(life):>9.1f} "
              f"{sum(x['max'] >= 8 for x in xs) / len(xs):>7.2f} {sum(x['max'] >= 16 for x in xs) / len(xs):>8.2f} "
              f"{sum(x['max'] >= 32 for x in xs) / len(xs):>8.2f} {sum(x['eaten'] for x in xs) / len(xs):>11.1f} "
              f"{sum(x['death'] != 'survived' for x in xs) / len(xs):>6.2f}")
    longs = [x for _, x in drag if x["max"] >= 16]
    print(f"\ndragons that ever reached length >= 16: {len(longs)}; their fate:")
    fate = collections.Counter(x["death"] for x in longs)
    for k, v in fate.most_common():
        lens = [x["len_at_death"] for x in longs if x["death"] == k and x["len_at_death"] is not None]
        extra = f"   median length when it died {med(lens):.0f}" if lens else ""
        print(f"  {v:4d}  {k}{extra}")
    champs = []
    for _, mp, _, d in rows:
        if "error" in d or not d["A"]["dragons"]:
            continue
        c = max(d["A"]["dragons"], key=lambda x: x["max"])
        champs.append((mp, c))
    print("\nper game, our longest-ever dragon (the would-be champion):")
    for mp, c in sorted(champs, key=lambda z: z[0]):
        print(f"  {mp:16s} max {c['max']:>3}  lived {c['life']:>3} rounds (born r{c['birth']:>3}, {c['origin']})  ate {c['eaten']:>3}  -> {c['death']}")
    el, tl = collections.Counter(), collections.Counter()
    for _, _, _, d in rows:
        if "error" in d:
            continue
        el.update(d["A"]["eat_by_len"])
        tl.update(d["A"]["turns_by_len"])
    print("\npearls eaten per dragon-turn, by the dragon's length:")
    for b in ("2-3", "4-7", "8-15", "16-31", "32+"):
        if tl[b]:
            print(f"  L {b:6s} {el[b] / tl[b]:.3f}   ({tl[b]} dragon-turns)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bot", default="v3cD")
    ap.add_argument("--opps", nargs="+", default=["v3cD", "swarm"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[1])
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--out", default="lifecycle_results.json")
    ap.add_argument("--reuse", action="store_true")
    args = ap.parse_args()
    path = os.path.join(ROOT, args.out)
    if args.reuse:
        rows = json.load(open(path, encoding="utf-8"))
    else:
        maps = ["autarky", "big_empty", "default", "default_small", "devil", "dilemma", "queen_of_spades", "schooltime", "stronghold", "trauma", "trophy"]
        tasks = [(args.bot, o, mp, s) for o in args.opps for mp in maps for s in args.seeds]
        with cf.ThreadPoolExecutor(args.jobs) as pool:
            rows = list(pool.map(one, tasks))
        json.dump(rows, open(path, "w", encoding="utf-8"))
    errs = [r for r in rows if "error" in r[3]]
    print("errors:", len(errs))
    for opp in args.opps:
        for regime in ("abundant", "scarce"):
            sub = [r for r in rows if r[0] == opp and ((r[1] in ABUNDANT) == (regime == "abundant"))]
            report(sub, f"vs {opp} | {regime} maps")


if __name__ == "__main__":
    main()
