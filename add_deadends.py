"""Add a 'Y <cells>' line to every map file of a bot's map db: ALL dead-end cells (outside the 2-core of the walkable
grid), fountain branches included (the X line leaves those out on purpose). A dragon inside them can only go on to
the end; there only a split-reversal (length >= 4) saves the rear - so no voluntary split in there, and a dragon
that cannot reach length 4 by the end should not go in (AUDIT 13).

  python add_deadends.py BOTDIR          (then python gen_cpp_data.py BOTDIR)
"""
import os
import sys

from deadends import dead_ends, trap_cells
from mapdata_build import decode


def main():
    bot = sys.argv[1]
    for f in sorted(os.listdir(os.path.join(bot, "mapdb"))):
        if not f.endswith(".txt"):
            continue
        name = f[:-4]
        m = decode(os.path.join("maps", name + ".map"))
        dead = sorted(dead_ends(m))
        trap = trap_cells(m)
        assert trap <= set(dead), name
        p = os.path.join(bot, "mapdb", f)
        lines = [l for l in open(p, encoding="utf-8").read().split("\n") if l and not l.startswith("Y ")]
        x = next((l for l in lines if l.startswith("X ")), "X")
        assert set(map(int, x.split()[1:])) == trap, name + ": X line differs from trap_cells"
        lines.append("Y " + " ".join(map(str, dead)))
        open(p, "w", encoding="utf-8", newline="\n").write("\n".join(lines) + "\n")
        print(f"{name:16s} dead-end cells {len(dead):4d} (traps {len(trap):4d}, fountain branches {len(dead) - len(trap):4d})")


if __name__ == "__main__":
    main()
