"""Paired local test: VAR vs REF, both against OPP on the same map/seed/side (bench_local.py replays).
  python pair_local.py REF VAR OPP
Our bots are deterministic, so the two games are identical until the change point; reports where they first
diverge, results and the longest dragon at the end."""
"""Paired endgame test: v8f0 (fix off) vs v8f1 (fix on), both against v62, same map/seed/side.
Checks the two games are identical before the endgame, then compares result and longest dragon at the end."""
import collections, os, sys
sys.path.insert(0, r"C:\Users\Mio\Documents\battlecode")
os.chdir(r"C:\Users\Mio\Documents\battlecode")
from replay_state import events, game_info

def first_diff_round(p0, p1):
    _, _, _, e0 = events(p0)
    _, _, _, e1 = events(p1)
    rnd = -1
    for a, b in zip(e0, e1):
        if a[0] == "round":
            rnd = a[1]
        if a != b:
            return rnd
    return None

REF, VAR, OPP = sys.argv[1], sys.argv[2], sys.argv[3]
rows = []
for f in sorted(os.listdir(f"local_replays/{REF}_vs_{OPP}")):
    if not f.endswith(".replay"):
        continue
    p0, p1 = f"local_replays/{REF}_vs_{OPP}/{f}", f"local_replays/{VAR}_vs_{OPP}/{f}"
    if not os.path.exists(p1):
        continue
    us = "A" if f.startswith("0_") else "B"
    them = "B" if us == "A" else "A"
    g0, g1 = game_info(p0), game_info(p1)
    m = f[2:].rsplit("_", 1)[0]
    rows.append((m, f, g0.get("winner") == us, g1.get("winner") == us, g0.get("end"), g1.get("end"),
                 g0[us]["longest"], g1[us]["longest"], g0[them]["longest"], g1[them]["longest"],
                 g0[us]["total"], g1[us]["total"], first_diff_round(p0, p1)))
by = collections.defaultdict(list)
for r in rows:
    by[r[0]].append(r)
tw0 = tw1 = 0
for m, rs in sorted(by.items()):
    w0 = sum(r[2] for r in rs); w1 = sum(r[3] for r in rs)
    tw0 += w0; tw1 += w1
    up = sum(1 for r in rs if r[3] and not r[2]); dn = sum(1 for r in rs if r[2] and not r[3])
    L0 = sum(r[6] for r in rs) / len(rs); L1 = sum(r[7] for r in rs) / len(rs)
    div = sorted(r[12] for r in rs if r[12] is not None)
    same = sum(1 for r in rs if r[12] is None)
    print(f"{m:15s} n={len(rs)} wins off {w0} -> on {w1} (L->W {up}, W->L {dn})  our longest at end {L0:5.1f} -> {L1:5.1f}  "
          f"first divergence round min {div[0] if div else '-'} median {div[len(div)//2] if div else '-'}  identical games {same}")
print(f"TOTAL wins off {tw0} -> on {tw1} of {len(rows)}")
for r in rows:
    if r[2] != r[3]:
        print("  flip", r[1], "off:", "W" if r[2] else "L", r[4], f"longest {r[6]}/{r[8]}", "| on:", "W" if r[3] else "L", r[5], f"longest {r[7]}/{r[9]}", "diverged at", r[12])
