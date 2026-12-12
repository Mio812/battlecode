"""Paired-seed evaluation harness for UNSW Battlecode bots.

Plays CANDIDATE vs OPPONENT on every map, from both sides, on the same fixed seeds
(the engine is deterministic given --seed), and reports:
  * win / draw / loss for the candidate, per map and overall
  * how the candidate's own dragons died (walls / self / others / head-on / no action)
Usage:
  python harness.py CANDIDATE OPPONENT [--seeds 1 2 3] [--maps a b] [--jobs 4] [--sandbox]
"""
import argparse
import collections
import concurrent.futures as cf
import json
import os
import re
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
# the ladder's map pool (GET /maps, 2026-09-26): 11 maps, byte-identical to the bundled files.
# arena and Colosseum are NOT played on the ladder, so they must not weigh on our decisions.
LADDER_MAPS = ["autarky", "default", "devil", "dilemma", "portals", "queen_of_spades", "schooltime",
          "slithery_fight", "trauma", "trophy"]   # the live ladder pool (GET /maps, 2026-09-27)
UNSWBC = os.path.join(os.path.expanduser("~"), ".local", "bin", "unswbc")
RESULT = re.compile(r"team ([AB]) wins after (\d+) rounds \((?:by|on) ([^)]+)\)")  # "by elimination" / "on length"
DRAW = re.compile(r"\bdraw\b", re.I)
DEATH = re.compile(r"round (\d+): bot (\d+) \(team ([AB])\) died: (.+)")


def play(map_name, bot_a, bot_b, seed, sandbox):
    cmd = [UNSWBC, "run", os.path.join("maps", map_name + ".map"), bot_a, bot_b,
           "--seed", str(seed), "--no-replay"]
    if sandbox:
        cmd.append("--sandbox")
    t0 = time.time()
    out = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True,
                         encoding="utf-8", errors="replace").stdout
    winner, rounds, how = None, None, None
    m = RESULT.search(out)
    if m:
        winner, rounds, how = m.group(1), int(m.group(2)), m.group(3)
    elif DRAW.search(out):
        winner = "draw"
    deaths = [(int(r), t, why.strip()) for r, _, t, why in DEATH.findall(out)]
    return {"map": map_name, "seed": seed, "a": bot_a, "b": bot_b, "winner": winner,
            "rounds": rounds, "how": how, "deaths": deaths, "secs": round(time.time() - t0, 1),
            "raw_tail": out.strip().splitlines()[-3:] if winner is None else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("candidate")
    ap.add_argument("opponent")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--maps", nargs="+", default=None)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--sandbox", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    maps = args.maps or LADDER_MAPS
    tasks = []
    for mp in maps:
        for s in args.seeds:
            tasks.append((mp, args.candidate, args.opponent, s, "A"))   # candidate plays team A
            tasks.append((mp, args.opponent, args.candidate, s, "B"))   # candidate plays team B

    results = []
    with cf.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futs = {pool.submit(play, mp, a, b, s, args.sandbox): side for mp, a, b, s, side in tasks}
        for f in cf.as_completed(futs):
            r = f.result()
            r["cand_side"] = futs[f]
            results.append(r)

    per_map = collections.defaultdict(lambda: [0, 0, 0])   # W D L
    deaths = collections.Counter()
    how = collections.Counter()
    total = [0, 0, 0]
    errors = []
    for r in results:
        side = r["cand_side"]
        if r["winner"] is None:
            errors.append(r)
            continue
        idx = 1 if r["winner"] == "draw" else (0 if r["winner"] == side else 2)
        per_map[r["map"]][idx] += 1
        total[idx] += 1
        how[("win " if idx == 0 else "loss " if idx == 2 else "") + str(r["how"] or "draw")] += 1
        for _, team, why in r["deaths"]:
            if team == side:
                deaths[why] += 1

    games = sum(total)
    print(f"\n{args.candidate} vs {args.opponent} | seeds {args.seeds} | {games} games"
          f"{' | SANDBOX' if args.sandbox else ''}")
    print(f"{'map':22s}  W  D  L")
    for mp in maps:
        w, d, l = per_map[mp]
        print(f"{mp:22s} {w:2d} {d:2d} {l:2d}")
    score = (total[0] + 0.5 * total[1]) / games if games else 0
    print(f"TOTAL  W{total[0]} D{total[1]} L{total[2]}   score {score:.3f}")
    print("how games ended:", dict(how.most_common()))
    print("candidate's own deaths:", dict(deaths.most_common()))
    if errors:
        print(f"{len(errors)} games without a parsed result:")
        for e in errors[:5]:
            print("  ", e["map"], e["seed"], e["raw_tail"])
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(results, fh, indent=1)


if __name__ == "__main__":
    main()
