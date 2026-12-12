"""Where do champions' pearls come from late in the game? For every round-500 game, rounds FROM..499, per side: the
pearls eaten by that side's longest dragon (the champion that round), by origin - a tile spawn, a drop from its own
team's death, a drop from the other team's death - and the same for all its other dragons.

  python feed_source.py [--from 400] DIR [DIR ...]      (top_collect dirs or our_replays/<battle> dirs)
"""
import argparse
import collections
import multiprocessing as mp

from replay_state import events, turns
from top_econ import jobs_for


def one(job):
    path, meta, start = job
    team, length = {}, {}
    last = 0
    for t in turns(path, render_text=False):
        team[t.did] = t.team
        length[(t.did, t.round)] = t.length
        last = max(last, t.round)
    if last < 499:
        return None
    mt, _, _, evs = events(path)
    W = int(mt.split()[1])
    rnd = -1
    origin = {}                      # cell -> "spawn" / "drop:A" / "drop:B"
    dying = None                     # team whose death drops are being placed now
    pending = []                     # (cell, origin) removed since the current mover's action
    eaten = collections.Counter()
    for ev in evs:
        k = ev[0]
        if k == "round":
            rnd = ev[1] if ev[1] is not None else rnd + 1
            dying = None
            pending = []
            continue
        if k == "death":
            dying = team.get(ev[1])
            continue
        if k == "action":
            pending = []
            dying = None
            continue
        if k == "update":             # the head moved: a pearl removed at the new head cell was eaten by it
            did, hd = ev[1], ev[3]
            hc = hd[1] * W + hd[0]
            for c, o in pending:
                if c == hc and rnd >= start:
                    eaten[(team.get(did), did, rnd, o)] += 1
            pending = []
            dying = None
            continue
        if k == "tile":
            c = ev[1][1] * W + ev[1][0]
            if ev[2]:
                origin[c] = ("drop:" + dying) if dying else "spawn"
            else:
                pending.append((c, origin.pop(c, "spawn")))
            continue
        if k in ("turn", "split", "countdown"):
            dying = None
    # champion per side per round
    by_round = collections.defaultdict(list)
    for (d, r), L in length.items():
        if r >= start:
            by_round[(team[d], r)].append((L, d))
    champ = {key: max(v)[1] for key, v in by_round.items()}
    out = {}
    for side in "AB":
        c = collections.Counter()
        for (s, did, r, o), n in eaten.items():
            if s != side:
                continue
            who = "champion" if champ.get((side, r)) == did else "others"
            kind = "spawn" if o == "spawn" else ("own drop" if o == "drop:" + side else "enemy drop")
            c[(who, kind)] += n
        out[side] = {"team": meta["team" + side + "Id"], "name": meta["team" + side], "won": meta["winner"] == side.lower(),
                     "eaten": c}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--from", dest="start", type=int, default=400)
    a = ap.parse_args()
    jobs = [(p, m, a.start) for d in a.dirs for p, m in jobs_for(d)]
    with mp.Pool(14) as pool:
        res = [r for r in pool.map(one, jobs, chunksize=4) if r]
    per = collections.defaultdict(list)
    for r in res:
        for v in r.values():
            per[(v["team"], v["name"])].append(v)
    print(f"{len(res)} round-500 games; pearls eaten per game in rounds {a.start}-499 (champion = longest dragon that round)")
    for (tid, name), vs in sorted(per.items(), key=lambda kv: -sum(v["won"] for v in kv[1]) / len(kv[1])):
        if len(vs) < 3:
            continue
        n = len(vs)
        c = collections.Counter()
        for v in vs:
            c.update(v["eaten"])
        print(f"{str(name)[:20]:20s} n {n:3d} win {sum(v['won'] for v in vs) / n:4.2f}  champion: " +
              " ".join(f"{k} {c[('champion', k)] / n:5.1f}" for k in ("spawn", "own drop", "enemy drop")) +
              "   others: " + " ".join(f"{k} {c[('others', k)] / n:5.1f}" for k in ("spawn", "own drop", "enemy drop")))


if __name__ == "__main__":
    main()
