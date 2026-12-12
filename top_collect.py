"""Keep collecting the CURRENT top teams' games (all battles are public, read-only): every POLL minutes, take the
leaderboard's top K teams, read each one's recent battles (the API shows 6 per team, so polling often loses nothing),
and download every game not yet held. Also snapshots the leaderboard each poll, so each game's ratings at the time
are known. The key never leaves the toolkit client; requests are paced (API limit 120/min, leaderboard 30/min).

  ~/AppData/Roaming/uv/tools/unswbc/Scripts/python.exe top_collect.py [K] [POLL_MIN] [HOURS]
    -> top_live/<game id>.replay, top_live/index.json, top_live/leaderboard.jsonl
"""
import io
import json
import os
import sys
import time

from ladder import call, download_replay

OUT = os.environ.get("TOP_OUT", "top_live")    # TOP_OUT=top_live2: games after the 9/27 ladder change
PACE = 1.0


def paced(fn, *a):
    for attempt in range(6):
        try:
            r = fn(*a)
            time.sleep(PACE)
            return r
        except Exception as exc:                  # HTTP 429 or a transient error: back off
            if attempt == 5:
                raise
            time.sleep(10 * (attempt + 1))
            last = exc
    raise last


def main():
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
    k = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    poll = float(sys.argv[2]) if len(sys.argv) > 2 else 20
    hours = float(sys.argv[3]) if len(sys.argv) > 3 else 24
    os.makedirs(OUT, exist_ok=True)
    ip = os.path.join(OUT, "index.json")
    index = json.load(open(ip, encoding="utf-8")) if os.path.exists(ip) else {}
    seen = {v["battle"] for v in index.values()}
    t_end = time.time() + hours * 3600
    while time.time() < t_end:
        t0 = time.time()
        lb = sorted(paced(call, "/leaderboard"), key=lambda r: r.get("rank") or 10 ** 6)
        snap = {"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "top": [(r["rank"], r["id"], r["name"], r["elo"]) for r in lb[:40]]}
        open(os.path.join(OUT, "leaderboard.jsonl"), "a", encoding="utf-8").write(
            json.dumps(snap, ensure_ascii=False) + "\n")
        elo_now = {r["id"]: r["elo"] for r in lb}
        new_games = 0
        for t in lb[:k]:
            prof = paced(call, f"/teams/{t['id']}")
            for rb in prof.get("recent", []):
                bid = rb["id"]
                if bid in seen or rb.get("outcome") in ("live", "queued"):
                    continue
                info = paced(call, f"/battles/{bid}")
                mt = info.get("match", {})
                if mt.get("status") not in (None, "completed") and any(g.get("status") != "completed"
                                                                       for g in info.get("games", [])):
                    continue                      # still running: take it next poll
                seen.add(bid)
                for g in info.get("games", []):
                    gid = str(g["id"])
                    if not g.get("hasReplay") or gid in index:
                        continue
                    path = os.path.join(OUT, gid + ".replay")
                    try:
                        paced(download_replay, g["id"], path)
                    except Exception as exc:
                        print("  skip", gid, repr(exc)[:100], flush=True)
                        continue
                    index[gid] = {"battle": bid, "map": g.get("mapName"), "winner": g.get("winner"),
                                  "teamA": info.get("teamAName"), "teamB": info.get("teamBName"),
                                  "teamAId": mt.get("teamAId"), "teamBId": mt.get("teamBId"),
                                  "subA": mt.get("submissionAId"), "subB": mt.get("submissionBId"),
                                  "eloA": elo_now.get(mt.get("teamAId")), "eloB": elo_now.get(mt.get("teamBId")),
                                  "ranked": mt.get("ranked"), "at": mt.get("requestedAt"),
                                  "rankA": next((r["rank"] for r in lb if r["id"] == mt.get("teamAId")), None),
                                  "rankB": next((r["rank"] for r in lb if r["id"] == mt.get("teamBId")), None)}
                    new_games += 1
                json.dump(index, open(ip, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
        print(f"{snap['at']} top{k}: +{new_games} games, {len(index)} held", flush=True)
        time.sleep(max(0.0, min(poll * 60 - (time.time() - t0), t_end - time.time())))


if __name__ == "__main__":
    main()
