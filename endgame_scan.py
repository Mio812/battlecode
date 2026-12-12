"""How do strong teams build the round-500 winner? For every game and team: the champion's (longest dragon at the
end) length curve, where its growth came from, and teammate deaths that fed it (died near its head, late).

  python endgame_scan.py            -> endgame_scan.json + a per-map table
"""
import collections
import json
import multiprocessing as mp
import os
import sys

from replay_state import game_info, turns

MARKS = (100, 200, 300, 350, 400, 450, 499)


def tdist(a, b, W, H):
    ax, ay, bx, by = a % W, a // W, b % W, b // W
    dx, dy = abs(ax - bx), abs(ay - by)
    return min(dx, W - dx) + min(dy, H - dy)


def scan(path):
    try:
        info = game_info(path)
    except Exception as exc:
        return {"game": os.path.basename(path), "error": repr(exc)}
    W, H = info["W"], info["H"]
    lens = collections.defaultdict(dict)            # did -> {round: length}
    heads = collections.defaultdict(dict)           # did -> {round: head cell}
    team = {}
    deaths = []                                     # (round, did, team, length, cause, head, action)
    actions = collections.Counter()
    for t in turns(path, render_text=False):
        team[t.did] = t.team
        lens[t.did][t.round] = t.length
        heads[t.did][t.round] = t.head
        a = t.action if t.action != "split" else f"split{t.arg if t.arg is not None and t.arg <= 2 else 'N'}"
        if t.action == "move" and t.arg and len(t.arg) > 1:
            a = "sprint"
        actions[(t.team, a)] += 1
        if t.outcome != "alive":
            deaths.append((t.round, t.did, t.team, t.length, t.outcome, t.head, t.action, t.arg))
    out = {"game": os.path.basename(path)[:-7], "map": info["map"], "end": info.get("end"),
           "winner": info.get("winner"), "teams": {}}
    for side in "AB":
        mine = [d for d in lens if team[d] == side]
        if not mine:
            continue
        last = max(max(lens[d]) for d in mine)
        champ = max(mine, key=lambda d: (max(lens[d]), lens[d][max(lens[d])]))
        curve = {}
        for r in MARKS:
            alive = [lens[d][r] for d in mine if r in lens[d]]
            curve[r] = max(alive) if alive else 0
        ch = lens[champ]
        ccurve = {r: ch.get(r) for r in MARKS}
        fed = collections.Counter()
        for (r, did, tm, L, cause, hd, act, arg) in deaths:
            if tm != side or did == champ:
                continue
            ch_head = heads[champ].get(r) or heads[champ].get(r - 1)
            near = ch_head is not None and tdist(hd, ch_head, W, H) <= 4
            bucket = "late" if r >= 300 else "early"
            fed[(bucket, "near" if near else "far", cause)] += 1
        out["teams"][side] = {
            "final": info.get(side), "curve": curve, "champ": champ, "champ_born": min(ch),
            "champ_curve": ccurve, "champ_max": max(ch.values()),
            "deaths": {"|".join(k): v for k, v in fed.items()},
            "actions": {k[1]: v for k, v in actions.items() if k[0] == side},
        }
    return out


def main():
    idx = json.load(open("top_replays/index.json", encoding="utf-8"))
    paths = [os.path.join("top_replays", g + ".replay") for g in sorted(idx)]
    res = []
    with mp.Pool(int(os.environ.get("JOBS", "12"))) as pool:
        for r in pool.imap_unordered(scan, paths):
            if "error" not in r:
                g = r["game"]
                for side in r["teams"]:
                    r["teams"][side]["name"] = idx[g]["team" + side]
                    r["teams"][side]["elo"] = idx[g]["elo" + side]
            res.append(r)
            print(r["game"], r.get("map"), r.get("error", ""), flush=True, file=sys.stderr)
    json.dump(res, open("endgame_scan.json", "w", encoding="utf-8"), ensure_ascii=False)


if __name__ == "__main__":
    main()
