"""Download every game of OUR finished battles (ranked ladder games and scrims) since a time, into
our_replays/<battle>/ with index.json (same format as scrim.py fetch, plus time / opponent id / elo change).

  ~/AppData/Roaming/uv/tools/unswbc/Scripts/python.exe ladder_fetch.py SINCE_ISO [--ranked-only]
prints one line per battle and the list of battle dirs (for loss_analysis.py LABEL=dir,dir,...).
The API key never leaves the toolkit client.
"""
import io
import json
import os
import sys

from ladder import call, download_replay
from newmap_fetch import polite           # 1.5 s between requests, back off on HTTP 429

OURS = 939


def main():
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
    since = sys.argv[1]
    ranked_only = "--ranked-only" in sys.argv
    rows = polite(call, "/battles?limit=200")
    rows = [r for r in rows if r["at"] >= since and r.get("outcome") in ("win", "loss", "draw")
            and (r.get("ranked") or not ranked_only)]
    dirs = []
    for r in sorted(rows, key=lambda r: r["at"]):
        bid = r["id"]
        d = os.path.join("our_replays", str(bid))
        os.makedirs(d, exist_ok=True)
        info = polite(call, f"/battles/{bid}")
        mt = info.get("match", {})
        us = "A" if mt.get("teamAId") == OURS else "B"
        idx = {"battle": bid, "us": us, "opponent": info.get("teamBName") if us == "A" else info.get("teamAName"),
               "opponentId": mt.get("teamBId") if us == "A" else mt.get("teamAId"),
               "opponentElo": info.get("teamBElo") if us == "A" else info.get("teamAElo"),
               "ranked": mt.get("ranked"), "at": r["at"], "eloChange": r.get("eloChange"), "games": {}}
        for g in info.get("games", []):
            if not g.get("hasReplay"):
                idx["games"][str(g["id"])] = {"map": g.get("mapName"), "status": g.get("status")}
                continue
            p = os.path.join(d, f"{g['id']}.replay")
            if not os.path.exists(p):
                polite(download_replay, g["id"], p)
            idx["games"][str(g["id"])] = {"map": g.get("mapName"), "winner": g.get("winner"),
                                         "we_won": (g.get("winner") or "").upper() == us}
        json.dump(idx, open(os.path.join(d, "index.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        won = sum(1 for g in idx["games"].values() if g.get("we_won"))
        print(r["at"][:16], bid, "ranked" if idx["ranked"] else "scrim ", f"{str(idx['opponent'])[:20]:20s}",
              idx["opponentElo"], f"{won}/{len(idx['games'])}", flush=True)
        dirs.append(d.replace(os.sep, "/"))
    print("DIRS " + ",".join(dirs))


if __name__ == "__main__":
    main()
