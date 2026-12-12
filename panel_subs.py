"""The submission each team of a scrim panel is playing right now (from its latest battle), with rank and rating -
recorded before and after every round, so version comparisons only use games against the same submissions.

  ~/AppData/Roaming/uv/tools/unswbc/Scripts/python.exe panel_subs.py LABEL TEAM_ID [TEAM_ID ...]
    -> appends to panel_subs.jsonl
"""
import io
import json
import sys
import time

from ladder import call
from newmap_fetch import polite


def main():
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
    label, ids = sys.argv[1], [int(x) for x in sys.argv[2:]]
    lb = {r["id"]: r for r in polite(call, "/leaderboard")}
    rec = {"label": label, "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "teams": {}}
    for tid in ids:
        prof = polite(call, f"/teams/{tid}")
        sub = None
        for rb in prof.get("recent", []):
            mt = polite(call, f"/battles/{rb['id']}").get("match", {})
            sub = mt.get("submissionAId") if mt.get("teamAId") == tid else mt.get("submissionBId")
            if sub:
                break
        r = lb.get(tid, {})
        rec["teams"][tid] = {"name": r.get("name"), "rank": r.get("rank"), "elo": r.get("elo"), "sub": sub}
        print(f"  {tid:5d} #{r.get('rank')} {r.get('elo')} {str(r.get('name'))[:24]:24s} submission {sub}", flush=True)
    open("panel_subs.jsonl", "a", encoding="utf-8").write(json.dumps(rec, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
