"""One pass over the leaderboard's top K teams (and ours): every battle of theirs since SINCE (ISO, UTC) that has finished,
every game's replay into OUT/<game id>.replay with OUT/index.json (top_* format: map, winner, teams). Meant for the
tournament brackets (unseen maps): read-only, the key never leaves the toolkit client, requests are paced.

  ~/AppData/Roaming/uv/tools/unswbc/Scripts/python.exe sprint_fetch.py SINCE [K] [OUT]
"""
import io
import json
import os
import sys

from ladder import call, download_replay
from top_collect import paced

OURS = 939


def main():
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
    since = sys.argv[1]
    k = int(sys.argv[2]) if len(sys.argv) > 2 else 40
    out = sys.argv[3] if len(sys.argv) > 3 else "sprint_live"
    os.makedirs(out, exist_ok=True)
    ip = os.path.join(out, "index.json")
    index = json.load(open(ip, encoding="utf-8")) if os.path.exists(ip) else {}
    seen_b = {v["battle"] for v in index.values()}
    lb = sorted(paced(call, "/leaderboard"), key=lambda r: r.get("rank") or 10 ** 6)
    teams = [t["id"] for t in lb[:k]]
    if OURS not in teams:
        teams.append(OURS)
    maps = {}
    for tid in teams:
        prof = paced(call, f"/teams/{tid}")
        for rb in prof.get("recent", []):
            bid = rb["id"]
            if rb.get("at", "") < since or bid in seen_b or rb.get("outcome") in ("live", "queued"):
                continue
            info = paced(call, f"/battles/{bid}")
            mt = info.get("match", {})
            if any(g.get("status") != "completed" for g in info.get("games", [])):
                continue
            seen_b.add(bid)
            for g in info.get("games", []):
                gid = str(g["id"])
                if not g.get("hasReplay") or gid in index:
                    continue
                path = os.path.join(out, gid + ".replay")
                try:
                    paced(download_replay, g["id"], path)
                except Exception as exc:
                    print("  skip", gid, repr(exc)[:100], flush=True)
                    continue
                index[gid] = {"battle": bid, "map": g.get("mapName"), "winner": g.get("winner"),
                              "teamA": info.get("teamAName"), "teamB": info.get("teamBName"),
                              "teamAId": mt.get("teamAId"), "teamBId": mt.get("teamBId"),
                              "ranked": mt.get("ranked"), "at": rb.get("at")}
                maps[g.get("mapName")] = maps.get(g.get("mapName"), 0) + 1
            json.dump(index, open(ip, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
            print(bid, info.get("teamAName"), "vs", info.get("teamBName"), rb.get("at"),
                  [g.get("mapName") for g in info.get("games", [])], flush=True)
    print("new games by map:", maps)


if __name__ == "__main__":
    main()
