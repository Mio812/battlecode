"""Where do we lose against real ladder bots? Scans every downloaded scrim (our_replays/<battle>/) with the same
yardsticks as the top-team study (endgame_scan + combat_scan) and prints per-map / per-opponent summaries and a
line per lost game.

  python scrim_report.py [BATTLE_ID ...]     (default: every battle under our_replays/)  -> scrim_report.json
"""
import collections
import json
import multiprocessing as mp
import os
import statistics as st
import sys

import combat_scan
import endgame_scan


def one(job):
    path, meta = job
    e = endgame_scan.scan(path)
    c = combat_scan.scan(path)
    return {"path": path, "meta": meta, "eg": e, "cb": c}


def alive_at(team, r):
    a = team.get("alive", {})
    return a.get(r, a.get(str(r), 0))          # int keys in memory, str keys after a JSON round trip


def med(x):
    return st.median(x) if x else None


def main():
    root = "our_replays"
    battles = sys.argv[1:] or sorted(os.listdir(root))
    jobs = []
    for b in battles:
        ip = os.path.join(root, str(b), "index.json")
        if not os.path.exists(ip):
            continue
        idx = json.load(open(ip, encoding="utf-8"))
        for gid, g in idx["games"].items():
            p = os.path.join(root, str(b), gid + ".replay")
            if os.path.exists(p):
                jobs.append((p, {"battle": b, "game": gid, "map": g["map"], "us": idx["us"],
                                 "opp": idx["opponent"], "opp_elo": idx["opponentElo"], "won": g.get("we_won")}))
    with mp.Pool(12) as pool:
        res = pool.map(one, jobs)
    json.dump(res, open(os.environ.get("SCRIM_OUT", "scrim_report.json"), "w", encoding="utf-8"), ensure_ascii=False)

    by_map = collections.defaultdict(list)
    by_opp = collections.defaultdict(list)
    for r in res:
        by_map[r["meta"]["map"]].append(r)
        by_opp[(r["meta"]["opp_elo"], r["meta"]["opp"])].append(r)
    print("== per opponent")
    for (elo, opp), rs in sorted(by_opp.items(), reverse=True):
        print(f"  {elo} {opp[:24]:26s} {sum(1 for r in rs if r['meta']['won'])}/{len(rs)}")
    print("== per map (all opponents)")
    for m, rs in sorted(by_map.items()):
        w = sum(1 for r in rs if r["meta"]["won"])
        ends = collections.Counter()
        a100u, a100t, lu, lt, attu, attt = [], [], [], [], [], []
        for r in rs:
            us = r["meta"]["us"].upper()
            them = "B" if us == "A" else "A"
            eg, cb = r["eg"], r["cb"]
            won = r["meta"]["won"]
            ends[("W-" if won else "L-") + ("elim" if eg.get("end") == "eliminated" else "r500")] += 1
            tu, tt = cb["teams"].get(us, {}), cb["teams"].get(them, {})
            a100u.append(alive_at(tu, 100))
            a100t.append(alive_at(tt, 100))
            attu.append(len(tu.get("headon_as_attacker", [])))
            attt.append(len(tt.get("headon_as_attacker", [])))
            lu.append(((eg["teams"].get(us) or {}).get("final") or {}).get("longest", 0))
            lt.append(((eg["teams"].get(them) or {}).get("final") or {}).get("longest", 0))
        print(f"  {m:18s} {w}/{len(rs)}  {dict(ends)}  alive@100 us {med(a100u)} them {med(a100t)}  "
              f"head-on attacks us {med(attu)} them {med(attt)}  longest@end us {med(lu)} them {med(lt)}")
    print("== lost games")
    for r in sorted(res, key=lambda r: (r["meta"]["map"], -r["meta"]["opp_elo"])):
        if r["meta"]["won"]:
            continue
        us = r["meta"]["us"].upper()
        them = "B" if us == "A" else "A"
        eg, cb = r["eg"], r["cb"]
        tu, tt = cb["teams"].get(us, {}), cb["teams"].get(them, {})
        cu = ", ".join(f"{k}:{alive_at(tu, k)}/{alive_at(tt, k)}" for k in (50, 100, 150, 200, 300, 400))
        fu = (eg["teams"].get(us) or {}).get("final") or {}
        ft = (eg["teams"].get(them) or {}).get("final") or {}
        print(f"  {r['meta']['map']:17s} vs {r['meta']['opp'][:16]:16s} ({r['meta']['opp_elo']}) "
              f"{'ELIM' if eg.get('end') == 'eliminated' else 'r500'} @{cb.get('last_round')}  alive us/them {cu}  "
              f"final longest {fu.get('longest')}/{ft.get('longest')} total {fu.get('total')}/{ft.get('total')}  "
              f"splits {tu.get('splits')}/{tt.get('splits')} sprints {tu.get('sprints')}/{tt.get('sprints')} "
              f"attacks {len(tu.get('headon_as_attacker', []))}/{len(tt.get('headon_as_attacker', []))}")


if __name__ == "__main__":
    main()
