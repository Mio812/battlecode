"""Ledger of our champion's length in a class of lost games (loss_analysis.json): from round FROM, follow the longest
dragon; every round-to-round change of the longest dragon's length is booked as
  eat          same dragon, longer
  split        same dragon, shorter, and it split this round (the child takes segments)
  sprint       same dragon, shorter, and it moved several steps (a sprint of n steps costs n-1 segments)
  shrink       same dragon, shorter, no split / sprint seen
  handover     another dragon is now the longest (the old one died or split away its rear, or was overtaken):
               booked as the difference of the two lengths, with the old champion's fate
for us and them.

  python champ_ledger.py CLASS [FROM]
"""
import collections
import json
import os
import sys

from replay_state import turns


def main():
    cls, start = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 350
    label = sys.argv[3] if len(sys.argv) > 3 else None
    games = [g for g in json.load(open(os.environ.get("LEDGER_FILE", "loss_analysis.json"), encoding="utf-8"))
             if (cls == "all500" and g.get("last", 0) >= 499) or (cls == "all" and g.get("last", 0) >= start)
             or g["cls"] == cls]
    if label:
        games = [g for g in games if g.get("label") == label]
    book = {"us": collections.Counter(), "them": collections.Counter()}
    count = {"us": collections.Counter(), "them": collections.Counter()}
    for g in games:
        us = json.load(open(os.path.join(os.path.dirname(g["path"]), "index.json"), encoding="utf-8"))["us"]
        deaths = []
        rows = collections.defaultdict(dict)       # round -> did -> (team, length, action, arg)
        for t in turns(g["path"], render_text=False, deaths=deaths):
            if t.round >= start:
                rows[t.round][t.did] = (t.team, t.length, t.action, t.arg)
        fate = {did: cause for rnd, did, tm, L, cause, head, cur in deaths}
        for who, side in (("us", us), ("them", "B" if us == "A" else "A")):
            prev = None
            for r in sorted(rows):
                mine = [(v[1], d) for d, v in rows[r].items() if v[0] == side]
                if not mine:
                    continue
                L, d = max(mine)
                if prev is not None:
                    pL, pd = prev
                    if d == pd:
                        delta = L - pL
                        if delta > 0:
                            book[who]["eat"] += delta
                        elif delta < 0:
                            act = rows[r - 1].get(d, (None, None, None, None)) if (r - 1) in rows else (None,) * 4
                            a, arg = act[2], act[3]
                            if a == "split":
                                book[who]["split"] += -delta
                                count[who]["split"] += 1
                            elif a == "move" and arg and len(arg) > 1:
                                book[who]["sprint"] += -delta
                                count[who]["sprint"] += 1
                            else:
                                book[who]["shrink"] += -delta
                                count[who]["shrink"] += 1
                    else:
                        if L < pL:
                            key = "handover: old " + (fate.get(pd, "alive (split away / overtaken)"))
                            book[who][key] += pL - L
                            count[who][key] += 1
                        else:
                            book[who]["handover up"] += L - pL
                prev = (L, d)
    n = len(games)
    print(f"{n} games of class '{cls}', rounds {start}+: our and their champion ledger per game (length, events)")
    for who in ("us", "them"):
        print(f"  {who}: +eat {book[who]['eat'] / n:.1f}   +handover up {book[who]['handover up'] / n:.1f}")
        for k, v in sorted(book[who].items(), key=lambda kv: -kv[1]):
            if k in ("eat", "handover up"):
                continue
            print(f"      -{k:44s} {v / n:5.1f}  ({count[who][k] / n:.2f} times)")


if __name__ == "__main__":
    main()
