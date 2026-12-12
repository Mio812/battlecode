"""The opening against strong teams, mechanism by mechanism: per 25 rounds of the first 150, both sides' dragons,
material, pearls eaten, splits (and the length at which they split), deaths (by cause) and sprints."""
import collections
import json
import multiprocessing as mp
import os
import sys

from replay_state import turns

BIN = 25
END = 150


def one(job):
    path, us = job
    them = "B" if us == "A" else "A"
    st = {s: collections.defaultdict(collections.Counter) for s in "AB"}
    deaths = []
    split_len = {s: collections.Counter() for s in "AB"}
    for t in turns(path, render_text=False, deaths=deaths):
        if t.round >= END:
            break
        b = t.round // BIN
        c = st[t.team][b]
        c["dragon_turns"] += 1
        c["material_turns"] += t.length
        c["ate"] += t.ate or 0
        if t.action == "split":
            c["splits"] += 1
            split_len[t.team][t.length] += 1
        if t.action == "move" and t.arg and len(t.arg) > 1:
            c["sprints"] += 1
    for rnd, did, team, L, cause, head, cur in deaths:
        if rnd < END:
            st[team][rnd // BIN]["died_" + cause] += 1
            st[team][rnd // BIN]["lost_len"] += L
    return {"us": {b: dict(v) for b, v in st[us].items()}, "them": {b: dict(v) for b, v in st[them].items()},
            "split_len_us": dict(split_len[us]), "split_len_them": dict(split_len[them])}


def main():
    battles = sys.argv[1:]
    jobs = []
    for b in battles:
        idx = json.load(open(os.path.join("our_replays", b, "index.json"), encoding="utf-8"))
        for gid in idx["games"]:
            p = os.path.join("our_replays", b, gid + ".replay")
            if os.path.exists(p):
                jobs.append((p, idx["us"]))
    with mp.Pool(14) as pool:
        res = pool.map(one, jobs)
    n = len(res)
    keys = ["dragon_turns", "material_turns", "ate", "splits", "sprints", "lost_len", "died_head-on", "died_wall",
            "died_other body", "died_self", "died_no valid action"]
    print(f"{n} games; per game per {BIN} rounds (dragons / material = average over the rounds)")
    for side in ("us", "them"):
        print(f"== {side}")
        for k in keys:
            vals = []
            for b in range(END // BIN):
                s = sum(r[side].get(b, {}).get(k, 0) for r in res) / n
                if k in ("dragon_turns", "material_turns"):
                    s /= BIN
                vals.append(s)
            print(f"   {k:22s} " + " ".join(f"{v:7.1f}" for v in vals))
    for side in ("us", "them"):
        tot = collections.Counter()
        for r in res:
            tot.update({int(k): v for k, v in r["split_len_" + side].items()})
        s = sum(tot.values())
        print(f"   split at length ({side}): " + ", ".join(f"L{k}: {v / s:.0%}" for k, v in sorted(tot.items())[:8]))


if __name__ == "__main__":
    main()
