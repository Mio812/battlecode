"""Train a behaviour-cloning policy on the top teams' decisions (bc/*.npz from bc_data.py).

Small CNN sized for the judge: 20x7x7 grid -> conv3x3(32) -> conv3x3(32) -> fc(128, + 32 scalars) -> heads
  action: 6 logits (first step N/E/S/W, split, suicide/none);  sprint: 1 logit (for moves)
Validation is by whole game (never seen in training). Reports accuracy against simple baselines.

  python bc_train.py [EPOCHS]      -> bc_model.pt, bc_report.json
"""
import glob
import json
import os
import sys
import time
import zlib

import numpy as np
import torch
import torch.nn as nn

C_GRID, N_SCAL = 20, 32
SCALE = np.ones(C_GRID, np.float32)
SCALE[9] = 240.0
SCALE[17] = 4.0
SCALE[18] = 240.0


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(C_GRID, 32, 3, padding=1)
        self.c2 = nn.Conv2d(32, 32, 3, padding=1)
        self.fc = nn.Linear(32 * 49 + N_SCAL, 128)
        self.act = nn.Linear(128, 6)
        self.spr = nn.Linear(128, 1)

    def forward(self, g, s):
        h = torch.relu(self.c1(g))
        h = torch.relu(self.c2(h))
        h = torch.cat([h.flatten(1), s], 1)
        h = torch.relu(self.fc(h))
        return self.act(h), self.spr(h).squeeze(1)


def load(files):
    G, S, Y, P, M = [], [], [], [], []
    for f in files:
        d = np.load(f)
        G.append(d["grid"])
        S.append(d["scal"])
        Y.append(d["y"])
        P.append(d["sprint"])
        M.append(d["meta"])
    return (np.concatenate(G), np.concatenate(S), np.concatenate(Y).astype(np.int64),
            np.concatenate(P).astype(np.float32), np.concatenate(M))


def main():
    epochs = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    files = sorted(glob.glob(os.path.join(os.environ.get("BC_DATA", "bc"), "*.npz")))
    val_files = [f for f in files if zlib.crc32(os.path.basename(f).encode()) % 10 == 0]
    tr_files = [f for f in files if f not in val_files]
    t0 = time.time()
    Gt, St, Yt, Pt, _ = load(tr_files)
    Gv, Sv, Yv, Pv, Mv = load(val_files)
    print(f"train {len(Yt)} samples ({len(tr_files)} games), val {len(Yv)} ({len(val_files)} games), "
          f"load {time.time() - t0:.0f}s", flush=True)
    print("label mix train:", np.bincount(Yt, minlength=6) / len(Yt))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    scale = torch.tensor(SCALE, device=dev).view(1, C_GRID, 1, 1)
    model = Policy().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    ce = nn.CrossEntropyLoss()
    bce = nn.BCEWithLogitsLoss(reduction="none")
    Gt_t, St_t = torch.from_numpy(Gt), torch.from_numpy(St)
    Yt_t, Pt_t = torch.from_numpy(Yt), torch.from_numpy(Pt)
    B = 2048

    def batches(n, shuffle):
        idx = np.random.permutation(n) if shuffle else np.arange(n)
        for i in range(0, n, B):
            yield idx[i:i + B]

    def evaluate():
        model.eval()
        pred, spr = [], []
        with torch.no_grad():
            for b in batches(len(Yv), False):
                g = torch.from_numpy(Gv[b]).to(dev).float() / scale
                s = torch.from_numpy(Sv[b]).to(dev)
                a, p = model(g, s)
                pred.append(a.argmax(1).cpu().numpy())
                spr.append((p > 0).cpu().numpy())
        model.train()
        return np.concatenate(pred), np.concatenate(spr)

    for ep in range(epochs):
        tl, tn = 0.0, 0
        for b in batches(len(Yt), True):
            g = Gt_t[b].to(dev, non_blocking=True).float() / scale
            s = St_t[b].to(dev, non_blocking=True)
            y = Yt_t[b].to(dev)
            p = Pt_t[b].to(dev)
            a, sp = model(g, s)
            is_move = (y < 4).float()
            loss = ce(a, y) + (bce(sp, p) * is_move).sum() / is_move.sum().clamp(min=1)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tl += loss.item() * len(b)
            tn += len(b)
        sched.step()
        pred, _ = evaluate()
        print(f"epoch {ep + 1}: train loss {tl / tn:.4f}  val acc {np.mean(pred == Yv):.4f}  ({time.time() - t0:.0f}s)",
              flush=True)

    pred, spr = evaluate()
    rep = {"val_samples": int(len(Yv)), "acc": float(np.mean(pred == Yv))}
    # baselines: keep going straight (facing), and the most common label
    facing = Sv[:, 3:7].argmax(1)
    rep["baseline_straight"] = float(np.mean(facing == Yv))
    rep["baseline_majority"] = float(np.mean(Yv == np.bincount(Yt).argmax()))
    for k, name in enumerate(["N", "E", "S", "W", "split", "suicide"]):
        m = Yv == k
        if m.any():
            rep[f"recall_{name}"] = float(np.mean(pred[m] == k))
        m2 = pred == k
        if m2.any():
            rep[f"precision_{name}"] = float(np.mean(Yv[m2] == k))
    moves = Yv < 4
    rep["sprint_rate_true"] = float(Pv[moves].mean())
    rep["sprint_acc"] = float(np.mean(spr[moves] == (Pv[moves] > 0.5)))
    # by map
    maps = ["autarky", "big_empty", "default", "default_small", "devil", "dilemma", "portals", "queen_of_spades",
            "schooltime", "slithery_fight", "stronghold", "trauma", "trophy"]
    mi = Sv[:, 14:27].argmax(1)
    rep["acc_by_map"] = {maps[k]: float(np.mean(pred[mi == k] == Yv[mi == k])) for k in range(13) if (mi == k).any()}
    torch.save(model.state_dict(), os.environ.get("BC_MODEL", "bc_model.pt"))
    json.dump(rep, open(os.environ.get("BC_REPORT", "bc_report.json"), "w"), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
