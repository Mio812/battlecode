"""Self-play environment: the official engine (the judge's unswbc_engine.wasm) driven in-process, every dragon's
decision made by a policy in this process - the exact ladder rules, no bot processes.

The policy sees exactly what the C++ bot computes at run time (bc_data.features, verified against the bot) plus its
position on the map (scalars 28-31, sin/cos of x and y: the top teams' opening routes are map-specific, and a 7x7
window cannot tell where it is). Moves that are certain death are masked, as the deployed bot will mask them:
kelp, any occupied tile (tails included) except an enemy head (a head-on trade), our own body behind a portal.

  python rl_env.py MAP [SEED]      -> one game BC vs BC, timing and result
"""
import collections
import math
import os
import random
import sys
import time

import numpy as np

sys.path.append(os.path.expanduser(r"~\AppData\Roaming\uv\tools\unswbc\Lib\site-packages"))
from unswbc.engine import EngineModule          # noqa: E402  (the toolkit's own engine binding)

import bc_data                                   # noqa: E402
from mapdata_build import decode_text, portal_exit   # noqa: E402
from obsfeat import nbr, parse_block             # noqa: E402

LADDER = ["autarky", "default", "devil", "dilemma", "portals", "queen_of_spades", "schooltime", "slithery_fight",
          "trauma", "trophy"]
N_ACT = 6                                        # N E S W, split (child 2), suicide (illegal SPLIT 1)
LF = "\n"
NL, CRNL = b"\n", b"\r\n"
EMPTY_REPLY = b"PROTOCOL 3\nENDTURN\n"
_MAPS = {}
_ENGINE = []


def engine():
    if not _ENGINE:                               # compiling the wasm module once per process
        _ENGINE.append(EngineModule())
    return _ENGINE[0]


def load_map(name):
    if name not in _MAPS:
        raw = open(os.path.join("maps", name + ".map"), "rb").read()
        md = decode_text(raw.decode())
        _MAPS[name] = (raw, md)
    return _MAPS[name]


# ---------------------------------------------------------------- policy (numpy forward, same net as bc_train.Policy)
class NumpyPolicy:
    """conv3x3(20->32) relu conv3x3(32->32) relu fc(1568+32->128) relu -> act(6), spr(1). Single-sample, CPU."""

    def __init__(self, sd):
        f = {k: v.detach().cpu().numpy().astype(np.float32) if hasattr(v, "detach") else np.asarray(v, np.float32)
             for k, v in sd.items()}
        self.w1 = f["c1.weight"].reshape(f["c1.weight"].shape[0], -1)
        self.b1 = f["c1.bias"][:, None]
        self.w2 = f["c2.weight"].reshape(f["c2.weight"].shape[0], -1)
        self.b2 = f["c2.bias"][:, None]
        self.wf, self.bf = f["fc.weight"], f["fc.bias"]
        self.wa, self.ba = f["act.weight"], f["act.bias"]
        self.scale = (1.0 / bc_data_scale())[:, None]
        self.c_in = self.w1.shape[1] // 9
        self.idx1 = _im2col_index(self.c_in)
        self.idx2 = _im2col_index(self.w1.shape[0])
        self.n_scal = self.wf.shape[1] - self.w2.shape[0] * 49     # 32, or 32 + N_HIST with the memory inputs

    def logits(self, grid, scal):
        x0 = grid.reshape(self.c_in, 49).astype(np.float32) * self.scale
        p = np.zeros((self.c_in, 81), np.float32)
        p.reshape(self.c_in, 9, 9)[:, 1:8, 1:8] = x0.reshape(self.c_in, 7, 7)
        h1 = np.maximum(self.w1 @ p.reshape(-1)[self.idx1] + self.b1, 0)
        p2 = np.zeros((h1.shape[0], 81), np.float32)
        p2.reshape(h1.shape[0], 9, 9)[:, 1:8, 1:8] = h1.reshape(-1, 7, 7)
        h2 = np.maximum(self.w2 @ p2.reshape(-1)[self.idx2] + self.b2, 0)
        h = np.maximum(self.wf @ np.concatenate([h2.reshape(-1), scal]) + self.bf, 0)
        return self.wa @ h + self.ba


def bc_data_scale():
    s = np.ones(bc_data.C_GRID, np.float32)
    s[9], s[17], s[18] = 240.0, 4.0, 240.0          # bc_train.SCALE
    return s


def _im2col_index(c):
    idx = np.zeros((c * 9, 49), np.int64)
    for ch in range(c):
        for ky in range(3):
            for kx in range(3):
                row = ch * 9 + ky * 3 + kx
                for y in range(7):
                    for x in range(7):
                        idx[row, y * 7 + x] = ch * 81 + (y + ky) * 9 + (x + kx)
    return idx


# ---------------------------------------------------------------- observation, mask, action text
def observe(o, did, team, mapname, hist=None):
    """hist (optional): the dragon's own memory, as a stateful expert bot has it - appended as N_HIST scalars."""
    g, s = bc_data.features(o, did, team, mapname)
    x, y = o["head"] % o["W"], o["head"] // o["W"]
    s[28] = math.sin(2 * math.pi * x / o["W"])
    s[29] = math.cos(2 * math.pi * x / o["W"])
    s[30] = math.sin(2 * math.pi * y / o["H"])
    s[31] = math.cos(2 * math.pi * y / o["H"])
    if hist is not None:
        s = np.concatenate([s, hist_features(hist, o)])
    return g, s


N_HIST = 5
HIST_SPAN = 8


class DragonHistory:
    """What a dragon remembers of itself: its last heads, when it last ate, when it was born. Updated once per own
    turn, BEFORE the turn's features are read (so the same values come out of a replay and out of live play)."""

    def __init__(self, born_round):
        self.heads = []
        self.born = born_round
        self.last_eat = born_round
        self.prev_L = None
        self.prev_split = False

    def see(self, o, split_now=False):
        """Call with this turn's observation; returns nothing. Eating is read from the length change."""
        if self.prev_L is not None and o["L"] > self.prev_L - (2 if self.prev_split else 0):
            self.last_eat = o["round"] - 1


def hist_features(h, o):
    W, H = o["W"], o["H"]
    f = np.zeros(N_HIST, np.float32)
    if h.heads:
        c0 = h.heads[max(0, len(h.heads) - HIST_SPAN)]
        dx = (o["head"] % W - c0 % W + W // 2) % W - W // 2
        dy = (o["head"] // W - c0 // W + H // 2) % H - H // 2
        f[0] = max(-1.0, min(1.0, dx / HIST_SPAN))
        f[1] = max(-1.0, min(1.0, dy / HIST_SPAN))
    f[2] = min(o["round"] - h.last_eat, 50) / 50.0
    f[3] = min(o["round"] - h.born, 500) / 500.0
    f[4] = 1.0 if h.born > 0 else 0.0
    return f


def hist_step(h, o, action):
    """After the turn's decision: remember this head, length and whether we split."""
    h.heads.append(o["head"])
    if len(h.heads) > HIST_SPAN + 1:
        h.heads.pop(0)
    h.prev_L = o["L"]
    h.prev_split = action == 4


def legal(o, did, team, md, limit):
    """Mask of the 6 actions. Moves: no kelp, no occupied landing except an enemy head. Split 2: the engine's rule
    (child >= 2, parent >= 2, below the unit limit) and the child (our tail, reversed) has a free first step."""
    W, H = o["W"], o["H"]
    head, occ = o["head"], o["occ"]
    m = np.zeros(N_ACT, bool)
    for d in range(4):
        side = head * 4 + d
        if side in o["wall"]:
            continue
        dest = portal_exit(md, head, d) if side in o["portal"] else nbr(head, d, W, H)
        if dest is None:
            m[d] = True
            continue
        v = occ.get(dest)
        if v is None or (v[3] and v[0] != team):
            m[d] = True
    if o["L"] >= 4 and o["units"] < limit:
        tail, neck = own_tail(o, did)
        if tail is None:
            m[4] = True
        else:
            for d in range(4):
                if tail * 4 + d in o["wall"] or tail * 4 + d in o["portal"]:
                    continue
                n = nbr(tail, d, W, H)
                if n != neck and n not in occ:
                    m[4] = True
                    break
    m[5] = True
    return m


def own_tail(o, did):
    """(tail, the segment before it) when our whole body is in view, else (None, None)."""
    W, H = o["W"], o["H"]
    mine = {c: v for c, v in o["occ"].items() if v[1] == did}
    if len(mine) < o["L"]:
        return None, None
    pointed = set()
    for c, v in mine.items():
        if not v[3]:
            dx, dy = ((0, -1), (1, 0), (0, 1), (-1, 0))[v[2]]
            pointed.add(((c // W + dy) % H) * W + (c % W + dx) % W)
    tails = [c for c, v in mine.items() if not v[3] and c not in pointed]
    if len(tails) != 1:
        return None, None
    t = tails[0]
    dx, dy = ((0, -1), (1, 0), (0, 1), (-1, 0))[mine[t][2]]
    return t, ((t // W + dy) % H) * W + (t % W + dx) % W


def action_text(a):
    if a < 4:
        return "MOVE " + "NESW"[a] + LF
    if a == 4:
        return "SPLIT 2" + LF
    return "SPLIT 1" + LF                            # illegal on purpose: the engine kills us here (pearls for others)


def pick(logits, mask, rng, greedy):
    z = np.where(mask, logits, -1e9)
    z = z - z.max()
    p = np.exp(z)
    p /= p.sum()
    a = int(np.argmax(p)) if greedy else int(rng.choice(N_ACT, p=p))
    return a, float(np.log(max(p[a], 1e-12)))


# ---------------------------------------------------------------- one game
class StopGame(Exception):
    """Raised from the reply callback to end a game early (economy measured up to max_round)."""


def center_cell(block, W):
    """The head: the centre tile (index 24) of the 7x7 window in a raw round block."""
    lines = block.split(NL)
    i = 5 + int(lines[4].split()[1])
    if lines[i].startswith(b"ECHOES"):
        i += 1
    x, y = lines[i + 24].split()[:2]
    return int(y) * W + int(x)


def spawn_rates(raw):
    """TILE x y min_gap max_gap -> about 2 / (min + max) spawn attempts per round."""
    rates = {}
    W = None
    for line in raw.decode().splitlines():
        p = line.split()
        if p and p[0] == "MAP":
            W = int(p[1])
        elif p and p[0] == "TILE" and len(p) >= 5 and int(p[3]) + int(p[4]) > 0:
            rates[int(p[2]) * W + int(p[1])] = 2.0 / (int(p[3]) + int(p[4]))
    return rates


def coverage(heads, raw, W, H):
    """Per team: the average share of the map's pearl production inside its dragons' combined 7x7 views."""
    rates = spawn_rates(raw)
    total = sum(rates.values()) or 1.0
    acc = {"A": [0.0, 0], "B": [0.0, 0]}
    for rnd, lst in heads.items():
        for team in "AB":
            cells = set()
            for tm, h in lst:
                if tm != team:
                    continue
                hx, hy = h % W, h // W
                for dy in range(-3, 4):
                    for dx in range(-3, 4):
                        cells.add(((hy + dy) % H) * W + (hx + dx) % W)
            acc[team][0] += sum(rates.get(c, 0.0) for c in cells) / total
            acc[team][1] += 1
    return {t: v[0] / max(1, v[1]) for t, v in acc.items()}


class ProcTeam:
    """A compiled bot playing one side the way the judge runs it: one process per dragon, the round block on stdin,
    the reply read up to ENDTURN. Used as a fixed opponent (our hand-written bots)."""

    def __init__(self, exe, cwd=None):
        self.exe, self.cwd = os.path.abspath(exe), cwd or os.path.dirname(os.path.abspath(exe))
        self.procs = {}
        self.record, self.trace, self.greedy = False, None, True

    def spawn(self, did, init):
        import subprocess
        p = subprocess.Popen([self.exe], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=subprocess.DEVNULL, cwd=self.cwd)
        p.stdin.write(init if init.endswith(NL) else init + NL)
        self.procs[did] = p

    def ask(self, did, block):
        p = self.procs.get(did)
        if p is None:
            return EMPTY_REPLY
        try:
            p.stdin.write(block)
            p.stdin.flush()
            out = []
            while True:
                line = p.stdout.readline()
                if not line:
                    break
                out.append(line)
                if line.strip() == b"ENDTURN":
                    break
            return b"".join(out).replace(CRNL, NL)
        except OSError:
            return EMPTY_REPLY

    def died(self, did):
        p = self.procs.pop(did, None)
        if p is not None:
            p.kill()

    def close(self):
        for p in self.procs.values():
            p.kill()
        self.procs.clear()


class Team:
    """A policy playing one side. record=True keeps every decision (features, mask, action, log-prob)."""

    def __init__(self, policy, greedy=False, record=False, trace=False):
        self.policy, self.greedy, self.record = policy, greedy, record
        self.trace = [] if trace else None        # (dragon id, team, raw round block, action) for parity checks


def play(mapname, team_a, team_b, seed, limit=64, keep_replay=False, max_round=None):
    raw, md = load_map(mapname)
    W, H = md["W"], md["H"]
    teams = {}
    sides = {"A": team_a, "B": team_b}
    rng = np.random.default_rng(seed)
    rec = {"A": [], "B": []}
    glob = {}                                     # round -> [M_A, M_B, N_A, N_B, Lmax_A, Lmax_B]
    hists = {}                                    # dragon id -> DragonHistory (policies with memory inputs)
    deaths = {}
    timing = [0.0, 0]

    def spawn(did, init):
        txt = init.decode()
        teams[did] = next((l.split()[1] for l in txt.splitlines() if l.startswith("TEAM")), "A")
        if isinstance(sides[teams[did]], ProcTeam):
            sides[teams[did]].spawn(did, init)

    heads = collections.defaultdict(list)          # round -> [(team, head cell)] for coverage

    def tally(team, rnd, length):
        if max_round is not None and rnd > max_round:
            raise StopGame()
        g = glob.setdefault(rnd, [0, 0, 0, 0, 0, 0])
        k = 0 if team == "A" else 1
        g[k] += length
        g[2 + k] += 1
        g[4 + k] = max(g[4 + k], length)

    def reply(did, block):
        t0 = time.perf_counter()
        team = teams.get(did, "A")
        side = sides[team]
        if isinstance(side, ProcTeam):                # the bot parses its own block: read only ROUND / LENGTH
            head = block[:80].split(NL, 3)
            rnd = int(head[0].split()[1])
            tally(team, rnd, int(head[2].split()[1]))
            if max_round is not None:
                heads[rnd].append((team, center_cell(block, W)))
            out = side.ask(did, block)
            timing[0] += time.perf_counter() - t0
            timing[1] += 1
            return out
        o = parse_block(block.decode(), W, H)
        tally(team, o["round"], o["L"])
        if max_round is not None:
            heads[o["round"]].append((team, o["head"]))
        h = None
        if getattr(side.policy, "n_scal", 32) > 32:
            h = hists.get(did)
            if h is None:
                h = hists[did] = DragonHistory(o["round"])
            h.see(o)
        grid, scal = observe(o, did, team, mapname, h)
        mask = legal(o, did, team, md, limit)
        lg = side.policy.logits(grid, scal)
        a, lp = pick(lg, mask, rng, side.greedy)
        if h is not None:
            hist_step(h, o, a)
        if side.record:
            rec[team].append((did, o["round"], o["L"], grid, scal, mask, a, lp))
        if side.trace is not None:
            side.trace.append((did, team, block.decode(), a))
        timing[0] += time.perf_counter() - t0
        timing[1] += 1
        return (action_text(a) + "PROTOCOL 3" + LF + "ENDTURN" + LF).encode()

    def died(did, rnd, reason):
        deaths[did] = (rnd, reason)
        side = sides[teams.get(did, "A")]
        if isinstance(side, ProcTeam):
            side.died(did)

    stopped = False
    try:
        res = engine().run(raw, reply, died, spawn, lambda s: None, 0, seed)
    except Exception as exc:                         # StopGame raised from our callback surfaces as a trap
        if max_round is None or "StopGame" not in repr(exc) and not isinstance(exc, StopGame):
            raise
        stopped, res = True, None
    finally:
        for side in sides.values():
            if isinstance(side, ProcTeam):
                side.close()
    if stopped:
        return {"map": mapname, "seed": seed, "W": W, "H": H, "stopped": True, "glob": glob, "deaths": deaths,
                "coverage": coverage(heads, raw, W, H), "turns": timing[1]}
    replay = engine().replay("A", "B") if keep_replay else None
    return {"replay": replay, "coverage": coverage(heads, raw, W, H) if max_round is not None else None,
            "map": mapname, "seed": seed, "W": W, "H": H, "winner": res.winner, "end": res.end_reason, "rounds": res.rounds,
            "final": (res.a_dragons, res.b_dragons, res.a_length, res.b_length), "rec": rec, "glob": glob,
            "deaths": deaths, "teams": teams, "policy_s": timing[0], "turns": timing[1]}


def bc_policy(path="bc_model.pt", zero_position=True):
    import torch
    sd = torch.load(path, map_location="cpu")
    if zero_position:                             # scalars 28-31 were always 0 in BC training: their weights are
        w = sd["fc.weight"].clone()               # still the random init - zero them so BC behaves as trained
        w[:, -4:] = 0
        sd["fc.weight"] = w
    return sd


if __name__ == "__main__":
    mp_ = sys.argv[1] if len(sys.argv) > 1 else "trophy"
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    sd = bc_policy()
    pol = NumpyPolicy(sd)
    t0 = time.perf_counter()
    r = play(mp_, Team(pol, greedy=True, record=True), Team(pol, greedy=True), seed)
    dt = time.perf_counter() - t0
    print(f"{mp_} seed {seed}: winner {r['winner']} after {r['rounds'] + 1} rounds, final dragons/length {r['final']}, "
          f"{r['turns']} dragon-turns in {dt:.1f}s ({r['policy_s']:.1f}s in our code, "
          f"{r['policy_s'] / max(1, r['turns']) * 1e6:.0f} us/turn), recorded {len(r['rec']['A'])} decisions of A")
