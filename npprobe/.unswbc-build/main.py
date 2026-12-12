import sys, os
import helper as unswbc

def main():
    ct, game = unswbc.init()
    import numpy as np
    d = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "w.npz"))
    w1, b1, w2, b2, w3, b3 = d["w1"], d["b1"], d["w2"], d["b2"], d["w3"], d["b3"]
    first = True
    while unswbc.update(ct, game):
        x = np.zeros(800, np.float32)
        tl = ct.vision._tile_lines
        for i in range(49):                       # a realistic feature fill: parse the 49 tiles
            p = tl[i].split()
            x[i] = float(p[2]); x[49 + i] = min(int(p[3]), 50) / 50.0
        h = np.maximum(x @ w1 + b1, 0)
        h = np.maximum(h @ w2 + b2, 0)
        out = h @ w3 + b3
        k = int(out[:4].argmax())
        if first:
            ct.output_log("NUMPY", np.__version__)
            first = False
        ct.make_move(unswbc.Direction.get_direction_list()[k])
        unswbc.end_turn()

if __name__ == "__main__":
    main()
