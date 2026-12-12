"""Per-game audit of our unranked scrims: WHO exactly did each game play against (both submission ids), on which map,
from which side, with which seed, and the final scores - so version comparisons only use identical conditions.

  ~/AppData/Roaming/uv/tools/unswbc/Scripts/python.exe scrim_audit.py fetch     -> our_replays/<battle>/games.json
  python scrim_audit.py report                                                   -> matched comparisons
"""
import collections
import io
import json
import os
import sys

ROOT = "our_replays"
OURS = 939


def battles():
    for b in sorted(os.listdir(ROOT)):
        ip = os.path.join(ROOT, b, "index.json")
        if os.path.exists(ip):
            yield b, json.load(open(ip, encoding="utf-8"))


def fetch():
    from ladder import call
    from newmap_fetch import polite
    for b, idx in battles():
        out = os.path.join(ROOT, b, "games.json")
        have = json.load(open(out, encoding="utf-8")) if os.path.exists(out) else {}
        for gid in idx["games"]:
            if gid in have and have[gid].get("status") == "completed":
                continue
            m = polite(call, f"/battles/{gid}")
            mt = m.get("match", {})
            have[gid] = {k: mt.get(k) for k in ("teamAId", "teamBId", "submissionAId", "submissionBId", "status",
                                                 "winner", "scoresA", "scoresB", "seed", "ranked", "requestedAt",
                                                 "completedAt", "mapId")}
            have[gid]["map"] = m.get("mapName")
            have[gid]["eloA"], have[gid]["eloB"] = m.get("teamAElo"), m.get("teamBElo")
            have[gid]["nameA"], have[gid]["nameB"] = m.get("teamAName"), m.get("teamBName")
        json.dump(have, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(b, idx["opponent"], len(have), "games", flush=True)


def panel():
    """The submission each opponent of our panel is playing NOW (from its latest battle) vs what we last met."""
    from ladder import call
    from newmap_fetch import polite
    last = {}
    for b, idx in battles():
        p = os.path.join(ROOT, b, "games.json")
        if os.path.exists(p):
            for g in json.load(open(p, encoding="utf-8")).values():
                them = "B" if g["teamAId"] == OURS else "A"
                last[g["team" + them + "Id"]] = (g["name" + them], g["submission" + them + "Id"], g["requestedAt"])
    for tid, (name, sub, at) in sorted(last.items(), key=lambda kv: kv[1][0]):
        prof = polite(call, f"/teams/{tid}")
        rec = (prof.get("recent") or [{}])[0]
        now = None
        if rec.get("id"):
            mt = polite(call, f"/battles/{rec['id']}").get("match", {})
            now = mt.get("submissionAId") if mt.get("teamAId") == tid else mt.get("submissionBId")
        print(f"  {tid:5d} {name[:18]:18s} elo {prof.get('team', {}).get('elo')}  rank {prof.get('rank')}  "
              f"we last met #{sub} ({at[:16]})  now #{now}  {'SAME' if now == sub else 'CHANGED'}", flush=True)


def rows():
    for b, idx in battles():
        p = os.path.join(ROOT, b, "games.json")
        if not os.path.exists(p):
            continue
        for gid, g in json.load(open(p, encoding="utf-8")).items():
            us = "A" if g["teamAId"] == OURS else "B"
            them = "B" if us == "A" else "A"
            yield {"battle": b, "game": gid, "map": g["map"], "us": us, "opp": g["name" + them],
                   "our_sub": g["submission" + us + "Id"], "opp_sub": g["submission" + them + "Id"],
                   "won": None if g["status"] != "completed" or not g["winner"] else g["winner"].upper() == us,
                   "draw": g["status"] == "completed" and not g["winner"],
                   "s_us": g["scores" + us], "s_them": g["scores" + them], "seed": g["seed"],
                   "at": g["requestedAt"]}


def report():
    R = list(rows())
    ver = {7526: "v6.1", 7614: "v6.2", 8086: "v7s", 8097: "v8bc", 9337: "candA"}
    print(f"{len(R)} games; our side:", collections.Counter(r["us"] for r in R),
          " distinct seeds:", len({r["seed"] for r in R}))
    # 1. what each round actually played against
    print("\n== opponent submission per round (our version -> their submission)")
    by_opp = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in R:
        by_opp[r["opp"]][(ver.get(r["our_sub"], r["our_sub"]), r["opp_sub"])].append(r)
    for opp, cells in by_opp.items():
        s = "  ".join(f"{v} vs #{os_}: {sum(1 for r in rs if r['won'])}/{len(rs)}"
                      for (v, os_), rs in sorted(cells.items(), key=lambda kv: kv[1][0]["at"]))
        print(f"  {opp[:16]:16s} {s}")
    # 2. matched comparisons: same opponent submission, same map, same side (seeds differ, so a cell may hold repeats)
    print("\n== matched comparisons (same opponent submission + map + side; seeds differ)")
    cell = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in R:
        if r["won"] is not None or r["draw"]:
            cell[(r["opp"], r["opp_sub"], r["map"], r["us"])][ver.get(r["our_sub"], r["our_sub"])].append(r)
    order = []
    for r in sorted(R, key=lambda r: r["at"]):
        v = ver.get(r["our_sub"], r["our_sub"])
        if v not in order:
            order.append(v)

    def share(r):                      # our share of all material at the end: 1 = they were wiped out
        t = (r["s_us"] or 0) + (r["s_them"] or 0)
        return 0.5 if t == 0 else (r["s_us"] or 0) / t

    def sign_p(k, n):                  # two-sided sign test
        from math import comb
        if n == 0:
            return 1.0
        k = min(k, n - k)
        return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)

    for i, a in enumerate(order):
        for b in order[i + 1:]:
            cs = [c for c in cell.values() if c.get(a) and c.get(b)]
            if not cs:
                continue
            wa = sum(sum(x["won"] for x in c[a]) / len(c[a]) for c in cs)
            wb = sum(sum(x["won"] for x in c[b]) / len(c[b]) for c in cs)
            up = sum(1 for c in cs if sum(x["won"] for x in c[b]) / len(c[b]) > sum(x["won"] for x in c[a]) / len(c[a]))
            dn = sum(1 for c in cs if sum(x["won"] for x in c[b]) / len(c[b]) < sum(x["won"] for x in c[a]) / len(c[a]))
            sh = sum(sum(map(share, c[b])) / len(c[b]) - sum(map(share, c[a])) / len(c[a]) for c in cs) / len(cs)
            opps = sorted({k[0][:10] for k, c in cell.items() if c.get(a) and c.get(b)})
            print(f"  {a:5s} -> {b:5s}: {len(cs):2d} cells ({', '.join(opps)})  wins {wa:4.1f} -> {wb:4.1f}   "
                  f"better {up} / worse {dn} (sign test p={sign_p(up, up + dn):.2f})   material share {sh:+.3f}")
    # 3. naive (what we reported before) vs matched
    print("\n== naive totals per version (mixes different opponent submissions)")
    tot = collections.defaultdict(lambda: [0, 0])
    for r in R:
        if r["won"] is not None:
            t = tot[ver.get(r["our_sub"], r["our_sub"])]
            t[0] += r["won"]
            t[1] += 1
    for v, (w, n) in tot.items():
        print(f"  {v}: {w}/{n}")
    # 4. score margins: a finer yardstick than win/loss
    print("\n== score margin (ours - theirs) per version and map class")
    war = {"Trophy", "Prisoners Dilemma", "Queen Of Spades", "Default", "Devil"}
    for v in order:
        for cls, ms in (("war", war), ("growth", None)):
            xs = [r for r in R if ver.get(r["our_sub"], r["our_sub"]) == v and r["s_us"] is not None and
                  ((r["map"] in ms) if ms else (r["map"] not in war))]
            if xs:
                xs_m = sorted(r["s_us"] - r["s_them"] for r in xs)
                print(f"  {v:5s} {cls:6s} n={len(xs):2d}  median margin {xs_m[len(xs_m) // 2]:+5d}  "
                      f"ours/theirs mean {sum(r['s_us'] for r in xs) / len(xs):6.1f}/"
                      f"{sum(r['s_them'] for r in xs) / len(xs):6.1f}")
    json.dump(R, open("scrim_audit.json", "w", encoding="utf-8"), ensure_ascii=False, indent=0)


if __name__ == "__main__":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
    cmd = (sys.argv[1:] or ["report"])[0]
    {"fetch": fetch, "panel": panel}.get(cmd, report)()
