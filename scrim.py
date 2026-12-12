"""Unranked scrims against real ladder bots (the user approved this test bed; unranked battles move no rating).

  ~/AppData/Roaming/uv/tools/unswbc/Scripts/python.exe scrim.py maps
  ... scrim.py pick                       candidate opponents at ranks 30..300 with an active bot
  ... scrim.py challenge TEAM_ID [...]    one unranked battle per team, one game on each map of the live pool
  ... scrim.py status                     our recent battles
  ... scrim.py fetch BATTLE_ID [...]      download every game's replay into our_replays/<battle>/ (+ index.json)
The API key never leaves the toolkit client (auth.key() is passed straight to api.request).
"""
import io
import json
import os
import sys
import time

from unswbc import api, auth

from ladder import call, download_replay
from newmap_fetch import polite           # 1.5 s between requests, back off on HTTP 429

OURS = 939
LADDER = ["autarky", "big_empty", "default", "default_small", "devil", "dilemma",
          "queen_of_spades", "schooltime", "stronghold", "trauma", "trophy"]


def post(path, obj):
    return api.request(path, key=auth.key(), method="POST", body=json.dumps(obj).encode(),
                       content_type="application/json")


def ladder_map_ids():
    maps = call("/maps")
    rows = maps.get("maps", maps) if isinstance(maps, dict) else maps
    ids = {}
    for m in rows:
        key = (m.get("slug") or m.get("name") or "").lower().replace(" ", "_")
        ids[key] = m.get("id")
    return ids, rows


def main():
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    if cmd == "maps":
        ids, rows = ladder_map_ids()
        for m in rows:
            print({k: m.get(k) for k in ("id", "name", "slug", "width", "height", "active", "inPool") if k in m})
    elif cmd == "pick":
        lb = sorted(call("/leaderboard"), key=lambda r: r.get("rank") or 10 ** 6)
        for target in (30, 50, 75, 100, 150, 200, 250, 300):
            for r in lb[target - 1:target + 10]:
                if r.get("hasBot") and r["id"] != OURS:
                    print(r["rank"], r["id"], r["elo"], r["name"])
                    break
    elif cmd == "challenge":
        ids, rows = ladder_map_ids()
        map_ids = [m["id"] for m in rows if m.get("active") and not m.get("private")]   # the live ladder pool
        print("maps:", [m["name"] for m in rows if m.get("active") and not m.get("private")])
        for tid in sys.argv[2:]:
            try:
                res = post("/battles", {"teamId": int(tid), "ranked": False, "mapIds": map_ids})
            except api.ApiError as exc:
                print(tid, "ERROR", exc)
                continue
            b = res.get("battle", res.get("match", res))
            print(tid, "->", json.dumps({k: b.get(k) for k in ("id", "status", "teamAId", "teamBId", "ranked")
                                          if isinstance(b, dict)}, ensure_ascii=False), flush=True)
            time.sleep(1)
    elif cmd == "status":
        prof = call(f"/teams/{OURS}")
        print("elo", prof.get("team", {}).get("elo"), "rank", prof.get("rank"), "record", prof.get("record"))
        for r in prof.get("recent", []):
            print({k: r.get(k) for k in ("id", "ranked", "opponent", "opponentElo", "results", "outcome", "at")})
    elif cmd == "fetch":
        for bid in sys.argv[2:]:
            info = polite(call, f"/battles/{bid}")
            d = os.path.join("our_replays", str(bid))
            os.makedirs(d, exist_ok=True)
            mt = info.get("match", {})
            us = "A" if mt.get("teamAId") == OURS else "B"
            idx = {"battle": bid, "us": us, "opponent": info.get("teamBName") if us == "A" else info.get("teamAName"),
                   "opponentElo": info.get("teamBElo") if us == "A" else info.get("teamAElo"),
                   "ranked": mt.get("ranked"), "games": {}}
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
            print(bid, idx["opponent"], idx["opponentElo"], f"{won}/{len(idx['games'])} won", flush=True)
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
