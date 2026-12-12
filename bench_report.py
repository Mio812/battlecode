"""Summarise a bench_local scan in the ladder's terms: per map, W/L, how games ended, our longest at the end.
  python bench_report.py local_replays/BOT_vs_OPP/scan.json"""
import collections
import json
import sys

LADDER_WINNER_LONGEST = {"Big Empty": 59.5, "Schooltime": 43.5, "Stronghold": 69, "Trauma": 27, "Autarky": 31}


def main():
    res = json.load(open(sys.argv[1]))
    by = collections.defaultdict(list)
    for r in res:
        if "error" in r:
            print("ERR", r)
            continue
        us = r["us"]
        them = "B" if us == "A" else "A"
        t, o = r["teams"].get(us, {}), r["teams"].get(them, {})
        by[r["map"]].append((r["winner"] == us, r["winner"] is None, r["end"], r.get("teams") and r["end"],
                             (t.get("final") or {}).get("longest", 0), (o.get("final") or {}).get("longest", 0)))
    tw = tl = 0
    for m in sorted(by):
        rows = by[m]
        w = sum(1 for x in rows if x[0]); l = sum(1 for x in rows if not x[0] and not x[1])
        tw += w; tl += l
        ends = collections.Counter(("elim-win" if x[0] else "elim-loss") if x[2] == "eliminated" else "r500" for x in rows)
        ref = LADDER_WINNER_LONGEST.get(m)
        print(f"{m:18s} W{w} L{l}  ends {dict(ends)}  our longest@end {[x[4] for x in rows]}  opp {[x[5] for x in rows]}"
              + (f"  (ladder winners' median {ref})" if ref else ""))
    print(f"TOTAL W{tw} L{tl}  score {tw / max(1, tw + tl):.3f}")


if __name__ == "__main__":
    main()
