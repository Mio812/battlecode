"""Collect ladder games on given maps (e.g. newly added ones) from the top teams' recent battles, politely:
one request every PACE seconds, exponential back-off on HTTP 429, index saved after every game.

  ~/AppData/Roaming/uv/tools/unswbc/Scripts/python.exe newmap_fetch.py TOP_N "Map A" ["Map B" ...]
"""
import io
import json
import os
import sys
import time
import urllib.error

from unswbc import api

from ladder import call, download_replay

PACE = 1.5
IDX = os.path.join("top_replays", "index.json")


def polite(fn, *a):
    wait = 30
    while True:
        try:
            out = fn(*a)
            time.sleep(PACE)
            return out
        except (urllib.error.HTTPError, api.ApiError) as exc:
            code = getattr(exc, "code", None) or getattr(exc, "status", None)
            if code != 429 or wait > 600:
                raise
            print(f"  429 - waiting {wait}s", flush=True)
            time.sleep(wait)
            wait *= 2


def main():
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
    top_n = int(sys.argv[1])
    wanted = set(sys.argv[2:])
    index = json.load(open(IDX, encoding="utf-8"))
    lb = sorted(polite(call, "/leaderboard"), key=lambda r: r.get("rank") or 10 ** 6)[:top_n]
    seen = set()
    got = 0
    for t in lb:
        prof = polite(call, f"/teams/{t['id']}")
        for r in prof.get("recent", []):
            if r["id"] in seen:
                continue
            seen.add(r["id"])
            info = polite(call, f"/battles/{r['id']}")
            mt = info.get("match", {})
            for g in info.get("games", []):
                if g.get("mapName") not in wanted or not g.get("hasReplay"):
                    continue
                gid = str(g["id"])
                p = os.path.join("top_replays", gid + ".replay")
                if not os.path.exists(p):
                    polite(download_replay, g["id"], p)
                index[gid] = {"battle": r["id"], "map": g.get("mapName"), "winner": g.get("winner"),
                              "teamA": info.get("teamAName"), "teamB": info.get("teamBName"),
                              "teamAId": mt.get("teamAId"), "teamBId": mt.get("teamBId"),
                              "eloA": info.get("teamAElo"), "eloB": info.get("teamBElo"),
                              "subA": mt.get("submissionAId"), "subB": mt.get("submissionBId"),
                              "at": mt.get("completedAt")}
                json.dump(index, open(IDX, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
                got += 1
                print(f"  {gid} {g.get('mapName')} {info.get('teamAName')} vs {info.get('teamBName')}", flush=True)
    print("games on", sorted(wanted), ":", got)


if __name__ == "__main__":
    main()
