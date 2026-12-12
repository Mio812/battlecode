"""ASCII view of each ladder map's fountain tiles (spawn gap (1,1): a pearl every round when free) and their walls.
  python fountains.py [map ...]
Legend: * fountain (1,1)  5/T gap (1,5)/(1,10)  , other spawn tile  . never spawns  | - kelp  p portal  D dragon start
"""
import sys

from mapdata_build import decode

LADDER = ["autarky", "devil", "dilemma", "stronghold", "trauma"]


def draw(m, x0, x1, y0, y1):
    W, H, K, P = m["W"], m["H"], m["kelp"], m["portal"]
    starts = {}
    for i, (t, segs) in enumerate(m["dragons"]):
        for k, (x, y) in enumerate(segs):
            starts[y * W + x] = "AB"[t] if k == 0 else "ab"[t]
    out = []
    for yy in range(y0, y1 + 1):
        y = yy % H
        top = "    "
        mid = f"{y:3d} "
        for xx in range(x0, x1 + 1):
            x = xx % W
            c = y * W + x
            top += "+" + ("-" if (c, 0) in K else ("p" if (c, 0) in P else " "))
            g = m["spawn"].get(c)
            ch = starts.get(c) or ("." if g is None else ("*" if g == (1, 1) else ("5" if g == (1, 5) else
                                  ("T" if g == (1, 10) else ","))))
            mid += ("|" if (c, 3) in K else ("p" if (c, 3) in P else " ")) + ch
        out += [top, mid]
    print("     " + "".join(f"{(xx % W) % 10} " for xx in range(x0, x1 + 1)))
    print("\n".join(out))


def main():
    for name in sys.argv[1:] or LADDER:
        m = decode(f"maps/{name}.map")
        W, H = m["W"], m["H"]
        print(f"===== {name} {W}x{H}")
        draw(m, 0, W - 1, 0, H - 1)


if __name__ == "__main__":
    main()
