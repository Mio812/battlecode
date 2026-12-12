"""One compact story per real game: both sides' total length / longest dragon / dragon count every 50 rounds, deaths by
cause per phase (0-99, 100-299, 300-499) with the length lost, split-reversals of the longest dragon (split(k) with
k >= L-3) per phase, and how it ended.

  python game_story.py [--map=slithery_fight] [--lost] DIR [DIR ...]       (our_replays/<battle> dirs)
"""
import collections
import json
import os
import sys

from replay_state import game_info, turns

CK = (50, 100, 150, 200, 250, 300, 350, 400, 450, 499)
PH = ((0, 99, "0-99"), (100, 299, "100-299"), (300, 499, "300+"))


def phase(r):
    return next(p for a, b, p in PH if a <= r <= b)


def story(path, us, opp, won):
    them = "B" if us == "A" else "A"
    deaths = []
    team, length = {}, {}
    tot = collections.defaultdict(collections.Counter)
    lng = collections.defaultdict(collections.Counter)
    cnt = collections.defaultdict(collections.Counter)
    rev = collections.defaultdict(collections.Counter)
    seen_round = collections.defaultdict(set)
    last = 0
    for t in turns(path, render_text=False, deaths=deaths):
        team[t.did] = t.team
        length[t.did] = t.length
        last = max(last, t.round)
        if t.round in CK and t.did not in seen_round[t.round]:
            seen_round[t.round].add(t.did)
            tot[t.round][t.team] += t.length
            lng[t.round][t.team] = max(lng[t.round][t.team], t.length)
            cnt[t.round][t.team] += 1
        if t.action == "split" and str(t.arg).isdigit() and int(t.arg) >= t.length - 3:
            side_long = max((L for d, L in length.items() if team[d] == t.team and d != t.did), default=0)
            if t.length >= side_long and t.length >= 8:
                rev[t.team][phase(t.round)] += 1
    dc = {s: collections.defaultdict(collections.Counter) for s in "AB"}
    dl = {s: collections.defaultdict(collections.Counter) for s in "AB"}
    for rnd, did, tm, L, cause, head, cur in deaths:
        dc[tm][phase(rnd)][cause] += 1
        dl[tm][phase(rnd)][cause] += L
    info = game_info(path)
    lines = [f"{os.path.basename(path)}  {info['map']}  vs {opp}  {'WON' if won else 'lost'}  "
             f"(ended r{last}{', ' + str(info.get('end')) if info.get('end') else ''})"]
    for side, name in ((us, "us  "), (them, "them")):
        row = " ".join(f"{tot[r][side]:3d}/{lng[r][side]:2d}/{cnt[r][side]:2d}" if r in tot else "     -     "
                       for r in CK)
        lines.append(f"   {name} total/longest/dragons @" + ",".join(str(r) for r in CK))
        lines.append(f"        {row}")
        for a, b, p in PH:
            c = dc[side][p]
            if c or rev[side][p]:
                parts = [f"{k} {v}x/{dl[side][p][k]}" for k, v in c.most_common()]
                lines.append(f"        deaths {p:8s}: " + ", ".join(parts) +
                             (f"   | longest split-reversals {rev[side][p]}" if rev[side][p] else ""))
    return "\n".join(lines)


def main():
    args = sys.argv[1:]
    only = next((a[6:].lower() for a in args if a.startswith("--map=")), None)
    lost_only = "--lost" in args
    dirs = [a for a in args if not a.startswith("--")]
    for d in dirs:
        idx = json.load(open(os.path.join(d, "index.json"), encoding="utf-8"))
        for gid, g in idx["games"].items():
            p = os.path.join(d, gid + ".replay")
            if not os.path.exists(p):
                continue
            if only and g["map"].lower().replace(" ", "_") != only:
                continue
            if lost_only and g.get("we_won"):
                continue
            print(story(p, idx["us"], idx["opponent"], g.get("we_won")))


if __name__ == "__main__":
    main()
