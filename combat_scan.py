"""How do strong teams wipe each other out? Per game and team: dragons alive over time, splits (child sizes),
sprints, and every death with who caused it - in particular head-on trades (attacker length vs victim length).

  python combat_scan.py   -> combat_scan.json
"""
import collections
import json
import multiprocessing as mp
import os
import sys

from replay_state import game_info, turns


def scan(path):
    try:
        info = game_info(path)
        deaths = []
        alive = collections.defaultdict(lambda: collections.Counter())
        team, splits, sprints, moves = {}, collections.defaultdict(list), collections.Counter(), collections.Counter()
        lengths = {}
        for t in turns(path, render_text=False, deaths=deaths):
            team[t.did] = t.team
            alive[t.round][t.team] += 1
            lengths[(t.round, t.did)] = t.length
            if t.action == "split":
                splits[t.team].append((t.round, t.length, t.arg))
            elif t.action == "move":
                moves[t.team] += 1
                if t.arg and len(t.arg) > 1:
                    sprints[t.team] += 1
    except Exception as exc:
        return {"game": os.path.basename(path)[:-7], "error": repr(exc)[:200]}
    out = {"game": os.path.basename(path)[:-7], "map": info["map"], "end": info.get("end"),
           "winner": info.get("winner"), "last_round": max(alive) if alive else None, "teams": {}}
    for side in "AB":
        d_own = collections.Counter()
        headon_att, headon_vic = [], []
        for (r, did, tm, L, cause, hd, turn_of) in deaths:
            if tm != side:
                continue
            if cause == "head-on":
                if turn_of == did:
                    # we moved into their head: find the other dragon that died in the same step
                    other = [x for x in deaths if x[0] == r and x[6] == turn_of and x[1] != did and x[4] == "head-on"]
                    headon_att.append((L, other[0][3] if other else None, other[0][2] if other else None))
                else:
                    atk = [x for x in deaths if x[0] == r and x[1] == turn_of and x[4] == "head-on"]
                    headon_vic.append((L, atk[0][3] if atk else None, atk[0][2] if atk else None))
            else:
                d_own[cause] += 1
        curve = {r: alive[r][side] for r in range(0, 500, 25) if r in alive}
        out["teams"][side] = {
            "alive": curve, "splits": len(splits[side]),
            "child_sizes": collections.Counter(s[2] for s in splits[side]).most_common(5),
            "split_rounds": [s[0] for s in splits[side]][:200],
            "split_parent_len": collections.Counter(min(s[1], 20) for s in splits[side]).most_common(6),
            "sprints": sprints[side], "moves": moves[side],
            "deaths_other": dict(d_own),
            "headon_as_attacker": headon_att, "headon_as_victim": headon_vic,
            "final": info.get(side),
        }
    return out


def main():
    idx = json.load(open("top_replays/index.json", encoding="utf-8"))
    paths = [os.path.join("top_replays", g + ".replay") for g in sorted(idx)]
    res = []
    with mp.Pool(int(os.environ.get("JOBS", "12"))) as pool:
        for r in pool.imap_unordered(scan, paths):
            g = r["game"]
            if "error" not in r:
                for side in r["teams"]:
                    r["teams"][side]["name"] = idx[g]["team" + side]
                    r["teams"][side]["elo"] = idx[g]["elo" + side]
            res.append(r)
            print(g, r.get("map"), r.get("error", ""), file=sys.stderr, flush=True)
    json.dump(res, open("combat_scan.json", "w", encoding="utf-8"), ensure_ascii=False)


if __name__ == "__main__":
    main()
