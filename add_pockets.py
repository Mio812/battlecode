"""Add a 'Q <cell> <size> ...' line to every map file of a bot's map db: the cells inside POCKETS - regions cut off
from the rest of the map by a single cell (an articulation vertex of the walkable grid, portals as passages) - with
the size of the smallest pocket holding each cell. A dragon longer than a pocket + 1 that puts its head in can only
get out by a split-reversal (its neck blocks the cut cell): Slithery Fight's comb niches (3 cells) are where our
champion kept reversing (AUDIT 20-22); the top Slithery teams' champions hardly ever enter them.

Checked against the map text of a ladder replay when one is given for a map (the ladder's maps can differ).

  python add_pockets.py BOTDIR [MAP=REPLAY ...]        (then python gen_cpp_data.py BOTDIR)
"""
import os
import sys

from mapdata_build import decode, decode_text
from replay_state import events
from trap_study import pocket_sizes


def main():
    bot = sys.argv[1]
    checks = dict(a.split("=", 1) for a in sys.argv[2:])
    for f in sorted(os.listdir(os.path.join(bot, "mapdb"))):
        if not f.endswith(".txt"):
            continue
        name = f[:-4]
        m = decode(os.path.join("maps", name + ".map"))
        pk = pocket_sizes(m)
        if name in checks:
            mt, _, _, _ = events(checks[name])
            ladder = pocket_sizes(decode_text(mt))
            assert ladder == pk, f"{name}: pockets differ from the ladder map ({len(ladder)} vs {len(pk)} cells)"
            note = "matches the ladder replay"
        else:
            note = ""
        p = os.path.join(bot, "mapdb", f)
        lines = [l for l in open(p, encoding="utf-8").read().split("\n") if l and not l.startswith("Q ")]
        lines.append("Q " + " ".join(f"{c} {k}" for c, k in sorted(pk.items())))
        open(p, "w", encoding="utf-8", newline="\n").write("\n".join(lines) + "\n")
        small = sum(1 for k in pk.values() if k <= 5)
        print(f"{name:16s} pocket cells {len(pk):4d} (in pockets of <= 5 cells: {small:3d})  {note}")


if __name__ == "__main__":
    main()
