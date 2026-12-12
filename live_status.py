"""Where we stand right now (read-only): our rank/rating, the prize and final cut lines, and our latest ladder battles.

  ~/AppData/Roaming/uv/tools/unswbc/Scripts/python.exe live_status.py [N_RECENT]
"""
import io
import sys

from ladder import call
from newmap_fetch import polite

OURS = 939


def main():
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
    n_recent = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    lb = polite(call, "/leaderboard")
    rows = sorted(lb, key=lambda r: r.get("rank") or 10 ** 9)
    me = next((r for r in rows if r.get("id") == OURS), {})
    print(f"teams on the ladder {len(rows)}   us: rank {me.get('rank')}  elo {me.get('elo')}")
    for k in (1, 5, 10, 20, 30, 50, 100):
        if k <= len(rows):
            r = rows[k - 1]
            print(f"  #{k:<3d} {r.get('elo')}  {str(r.get('name'))[:24]}")
    print("teams just above us:")
    i = rows.index(me) if me in rows else 0
    for r in rows[max(0, i - 5):i + 3]:
        print(f"  #{r.get('rank'):<4d} {r.get('elo')}  {str(r.get('name'))[:24]}  (id {r.get('id')})")
    prof = polite(call, f"/teams/{OURS}")
    print(f"record {prof.get('record')}  peak {prof.get('peak')}")
    print("our latest battles:")
    for rb in (prof.get("recent") or [])[:n_recent]:
        print(f"  {str(rb.get('at'))[:16]}  {'ranked' if rb.get('ranked') else 'scrim '}  "
              f"vs {str(rb.get('opponent'))[:20]:20s} (id {rb.get('opponentId')}, elo {rb.get('opponentElo')})  "
              f"{rb.get('wins')}-{rb.get('losses')}  elo {rb.get('eloChange'):+}" if rb.get('eloChange') is not None else
              f"  {str(rb.get('at'))[:16]}  scrim   vs {str(rb.get('opponent'))[:20]:20s} {rb.get('wins')}-{rb.get('losses')}")

if __name__ == "__main__":
    main()
