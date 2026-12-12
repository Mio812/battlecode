"""Behaviour cloning v2 on the current top teams (bc_data2.py -> bc2/). Same net as bc_train.Policy (so the C++
bot and rl_env run it unchanged), optionally wider; decisions from games the team WON weigh more.
Validation by whole game; reports accuracy per team and per map.

  python bc_train2.py OUT.pt [EPOCHS] [WIDTH] [LOSS_WEIGHT] [INIT.pt]
"""
import collections
import glob
import json
import os
import sys
import time
import zlib

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from bc_train import C_GRID, N_SCAL, SCALE


class PolicyW(nn.Module):
    """bc_train.Policy with configurable width (width 32 / fc 128 = the deployed layout)."""

    def __init__(self, width=32, fc=128, n_scal=N_SCAL):
        super().__init__()
        self.c1 = nn.Conv2d(C_GRID, width, 3, padding=1)
        self.c2 = nn.Conv2d(width, width, 3, padding=1)
        self.fc = nn.Linear(width * 49 + n_scal, fc)
        self.act = nn.Linear(fc, 6)
        self.spr = nn.Linear(fc, 1)

    def forward(self, g, s):
        h = torch.relu(self.c2(torch.relu(self.c1(g))))
        h = torch.relu(self.fc(torch.cat([h.flatten(1), s], 1)))
        return self.act(h), self.spr(h).squeeze(1)


def load(files):
    G, S, Y, P, W, T, MP = [], [], [], [], [], [], []
    for f in files:
        d = np.load(f)
        n = len(d["y"])
        G.append(d["grid"])
        S.append(d["scal"])
        Y.append(d["y"])
        P.append(d["sprint"])
        team, sub, won, rank = d["info"]
        W.append(np.full(n, won, np.int8))
        T.append(np.full(n, team, np.int32))
        MP.append(d["scal"][:, 14:27].argmax(1).astype(np.int8))
    return (np.concatenate(G), np.concatenate(S), np.concatenate(Y).astype(np.int64),
            np.concatenate(P).astype(np.float32), np.concatenate(W), np.concatenate(T), np.concatenate(MP))


def main():
    out = sys.argv[1]
    epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    width = int(sys.argv[3]) if len(sys.argv) > 3 else 32
    loss_w = float(sys.argv[4]) if len(sys.argv) > 4 else 0.35
    init = sys.argv[5] if len(sys.argv) > 5 else None
    files = sorted(glob.glob(os.environ.get("BC_DIR", "bc2") + "/*.npz"))
    team = os.environ.get("BC_TEAM")                      # one team's clone (int team id)
    if team:
        files = [f for f in files if int(np.load(f)["info"][0]) == int(team)]
    val = [f for f in files if zlib.crc32(os.path.basename(f).split("_")[0].encode()) % 10 == 0]
    tr = [f for f in files if f not in val]
    t0 = time.time()
    Gt, St, Yt, Pt, Wt, Tt, _ = load(tr)
    Gv, Sv, Yv, Pv, Wv, Tv, Mv = load(val)
    print(f"train {len(Yt)} ({len(tr)} sides), val {len(Yv)} ({len(val)} sides), load {time.time() - t0:.0f}s",
          flush=True)
    dev = "cuda"
    scale = torch.tensor(SCALE, device=dev).view(1, C_GRID, 1, 1)
    n_scal = St.shape[1]
    model = PolicyW(width, 128 if width <= 32 else 192, n_scal).to(dev)
    if init:
        sd = torch.load(init, map_location=dev)
        w = sd["fc.weight"]
        new = torch.zeros(w.shape[0], width * 49 + n_scal, device=dev)
        new[:, :width * 49 + 28] = w[:, :width * 49 + 28]     # conv features + the 28 scalars BC was trained on;
        sd["fc.weight"] = new                                 # position (and memory) inputs start at zero
        model.load_state_dict(sd)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3 if init else 2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    sw = np.where(Wt == 1, 1.0, np.where(Wt == 0, loss_w, 0.6)).astype(np.float32)
    Gt_t, St_t, Yt_t, Pt_t = map(torch.from_numpy, (Gt, St, Yt, Pt))
    SW = torch.from_numpy(sw)
    B = 2048

    def evaluate():
        model.eval()
        pred = []
        with torch.no_grad():
            for i in range(0, len(Yv), 8192):
                g = torch.from_numpy(Gv[i:i + 8192]).to(dev).float() / scale
                a, _ = model(g, torch.from_numpy(Sv[i:i + 8192]).to(dev))
                pred.append(a.argmax(1).cpu().numpy())
        model.train()
        return np.concatenate(pred)

    for ep in range(epochs):
        perm = np.random.permutation(len(Yt))
        tl = 0.0
        for i in range(0, len(perm), B):
            b = perm[i:i + B]
            g = Gt_t[b].to(dev, non_blocking=True).float() / scale
            a, sp = model(g, St_t[b].to(dev))
            y = Yt_t[b].to(dev)
            w = SW[b].to(dev)
            mv = (y < 4).float()
            loss = (F.cross_entropy(a, y, reduction="none") * w).sum() / w.sum() + \
                (F.binary_cross_entropy_with_logits(sp, Pt_t[b].to(dev), reduction="none") * mv * w).sum() / \
                (mv * w).sum().clamp(min=1)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tl += loss.item() * len(b)
        sched.step()
        pred = evaluate()
        print(f"epoch {ep + 1}: loss {tl / len(perm):.4f}  val acc {np.mean(pred == Yv):.4f}  "
              f"(won games {np.mean(pred[Wv == 1] == Yv[Wv == 1]):.4f})  {time.time() - t0:.0f}s", flush=True)
    pred = evaluate()
    rep = {"acc": float(np.mean(pred == Yv)), "n_val": int(len(Yv)),
           "baseline_straight": float(np.mean(Sv[:, 3:7].argmax(1) == Yv))}
    rep["by_team"] = {int(t): round(float(np.mean(pred[Tv == t] == Yv[Tv == t])), 4) for t in np.unique(Tv)}
    maps = bc_data_maps()
    rep["by_map"] = {maps[int(m)]: round(float(np.mean(pred[Mv == m] == Yv[Mv == m])), 4) for m in np.unique(Mv)}
    for k, name in enumerate(["N", "E", "S", "W", "split", "suicide"]):
        m = Yv == k
        if m.any():
            rep[f"recall_{name}"] = round(float(np.mean(pred[m] == k)), 4)
        m2 = pred == k
        if m2.any():
            rep[f"precision_{name}"] = round(float(np.mean(Yv[m2] == k)), 4)
    torch.save(model.state_dict(), out)
    json.dump(rep, open(out.replace(".pt", "_report.json"), "w"), indent=1)
    print(json.dumps(rep, indent=1))


def bc_data_maps():
    import bc_data
    return bc_data.MAPS


if __name__ == "__main__":
    main()
