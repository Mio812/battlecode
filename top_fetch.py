"""Download replays of the ladder's top teams (all battles are public; the key never leaves the toolkit client).

  ~/AppData/Roaming/uv/tools/unswbc/Scripts/python.exe top_fetch.py [TOP_N] [MIN_OPP_ELO] [all] [BATTLE_ID ...]
Writes top_replays/<game id>.replay and top_replays/index.json (map, teams, ratings, winner per game).
Ranked battles only (five random ladder maps, both teams trying to win), against opponents rated >= MIN_OPP_ELO;
"all" also takes unranked ones (same programs, maps picked by the requester). Extra battle ids are fetched as given.
"""
import io
import json
import os
import sys
import time

from ladder import call, download_replay

OUT = "top_replays"


def main():
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
    top_n = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    min_opp = int(sys.argv[2]) if len(sys.argv) > 2 else 1850
    take_all = "all" in sys.argv[3:]
    extra = [int(a) for a in sys.argv[3:] if a.isdigit()]
    os.makedirs(OUT, exist_ok=True)
    idx_path = os.path.join(OUT, "index.json")
    index = json.load(open(idx_path, encoding="utf-8")) if os.path.exists(idx_path) else {}
    lb = call("/leaderboard")
    teams = sorted(lb, key=lambda r: r.get("rank") or 10 ** 6)[:top_n]
    battles = {}
    for t in teams:
        prof = call(f"/teams/{t['id']}")
        for r in prof.get("recent", []):
            if (r.get("ranked") or take_all) and (r.get("opponentElo") or 0) >= min_opp:
                battles[r["id"]] = r
        time.sleep(0.3)
    for bid in extra:
        battles[bid] = {"id": bid}
    print(f"{len(battles)} ranked battles among top {top_n} (opponent >= {min_opp})")
    for bid in sorted(battles):
        info = call(f"/battles/{bid}")
        mt = info.get("match", {})
        for g in info.get("games", []):
            gid = str(g["id"])
            if not g.get("hasReplay"):
                continue
            path = os.path.join(OUT, gid + ".replay")
            if not os.path.exists(path):
                try:
                    n = download_replay(g["id"], path)
                except Exception as exc:              # keep going: one missing replay is not fatal
                    print("  skip", gid, repr(exc)[:120])
                    continue
                time.sleep(0.3)
            else:
                n = os.path.getsize(path)
            index[gid] = {"battle": bid, "map": g.get("mapName"), "winner": g.get("winner"),
                          "teamA": info.get("teamAName"), "teamB": info.get("teamBName"),
                          "teamAId": mt.get("teamAId"), "teamBId": mt.get("teamBId"),
                          "eloA": info.get("teamAElo"), "eloB": info.get("teamBElo"),
                          "subA": mt.get("submissionAId"), "subB": mt.get("submissionBId"),
                          "at": mt.get("completedAt"), "bytes": n}
            print(f"  {gid} {g.get('mapName'):16s} {info.get('teamAName')} vs {info.get('teamBName')} "
                  f"winner {g.get('winner')} {n // 1024} KB", flush=True)
        json.dump(index, open(idx_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        time.sleep(0.3)
    print(f"{len(index)} games indexed")


if __name__ == "__main__":
    main()
