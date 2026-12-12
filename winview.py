"""ASCII of one dragon's 7x7 window (from a rebuilt round block): walls, portals, pearls, bodies, countdowns.
  python winview.py REPLAY DID ROUND_FROM ROUND_TO
Cells: o pearl  A/B head  a/b body  (own dragon: @ head, s body)  digits: pearl countdown 0-9 on empty tiles."""
import sys

from obsfeat import parse_block
from replay_state import game_info, turns


def render(text, W, H, did):
    o = parse_block(text, W, H)
    win, occ = o["win"], o["occ"]
    lines = []
    for r in range(7):
        top, mid = "", ""
        for k in range(7):
            c = win[r * 7 + k]
            top += "+" + ("-" if c * 4 in o["wall"] else ("p" if c * 4 in o["portal"] else " "))
            v = occ.get(c)
            if v:
                ch = ("@" if v[3] else "s") if v[1] == did else (v[0] if v[3] else v[0].lower())
            elif c in o["pearls"]:
                ch = "o"
            else:
                t = o["ptime"][c]
                ch = "." if t < 0 else (str(t) if t < 10 else ",")
            mid += ("|" if c * 4 + 3 in o["wall"] else ("p" if c * 4 + 3 in o["portal"] else " ")) + ch
        c = win[r * 7 + 6]
        mid += "|" if c * 4 + 1 in o["wall"] else " "
        lines += [top, mid]
    lines.append("".join("+" + ("-" if win[42 + k] * 4 + 2 in o["wall"] else " ") for k in range(7)))
    x0, y0 = win[0] % W, win[0] // W
    return f"window from ({x0},{y0}) L{o['L']} units {o['units']}", lines


def main():
    path, did, r0, r1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    info = game_info(path)
    W, H = info["W"], info["H"]
    for t in turns(path):
        if t.did == did and r0 <= t.round <= r1:
            head, lines = render(t.text, W, H, did)
            print(f"--- round {t.round} dragon {did}{t.team} {head}  -> {t.action} {t.arg}  ({t.outcome}, ate {t.ate})")
            print("\n".join(lines))


if __name__ == "__main__":
    main()
