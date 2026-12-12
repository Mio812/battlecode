"""Rebuild the whole board from a replay and render, for every dragon turn, the round block the engine sent it.

Why: ladder replays are our only view of stronger bots. Outcome statistics do not show intent; a decision does,
but only next to what the dragon could see when it made it. So every turn becomes (exact observation, action).
Verified against the engine's own inputs by verify_replay_state.py before any use.

  from replay_state import turns
  for t in turns("ladder_replays/293052.replay"):  # t.did, t.team, t.round, t.text (round block), t.action ...
"""
import collections

import replay_decode as RD
from mapdata_build import DX, DY, decode_text, portal_exit

LET = "NESW"
ECHO_KINDS = (2, 3, 4, 5, 6)          # hitKind: 2 kelp 3 ally 4 ally head 5 enemy 6 enemy head


def _point(s):
    return (s.i32(0), s.i32(4)) if s is not None else None


def _points(st, k):
    return [(p.i32(0), p.i32(4)) for p in st.slist(k)]


def _u16_list(st, k):
    p = st.ptr(k)
    if p is None:
        return []
    lp = st.m.list_ptr(st.seg, p)
    if lp is None:
        return []
    seg, start, esize, count = lp
    raw = st.m.segs[seg]
    width = {2: 1, 3: 2, 4: 4}.get(esize)             # Cap'n Proto element sizes: 2 = byte, 3 = 2 bytes, 4 = 4 bytes
    if width is None:
        return []
    b = start * 8
    return [int.from_bytes(raw[b + width * i:b + width * (i + 1)], "little") for i in range(count)]


def events(path):
    """Replay -> (map text, bots, result struct, [event tuples]) with cells as (x, y)."""
    m, root = RD.load(path)
    out = []
    for ev in root.slist(3):
        w = ev.u16(0)
        pl = ev.child(0)
        if pl is None and w not in (0, 1):
            continue
        if w == 0:
            out.append(("round", pl.i32(0) if pl is not None else None))
        elif w == 1:
            out.append(("turn", pl.i32(0) if pl is not None else 0))
        elif w == 2:
            out.append(("countdown", _point(pl.child(0)), pl.i32(0)))
        elif w == 3:
            out.append(("tile", _point(pl.child(0)), pl.bit(0)))
        elif w == 4:
            act = pl.child(0)
            ins = pl.child(1)
            kind, arg = None, None
            if act is not None:
                k = act.u16(0)
                if k == 0:
                    kind, arg = "move", "".join(LET[d] if d < 4 else "?" for d in _u16_list(act, 0))
                elif k == 1:
                    kind, arg = "split", act.i32(4)
                elif k == 2:
                    kind = "suicide"
            count = struct_u64(ins, 0) if ins is not None else None
            out.append(("action", pl.i32(0), kind, arg, pl.bit(32), count))
        elif w == 9:
            out.append(("update", pl.i32(0), pl.u16(4), _point(pl.child(0)), _point(pl.child(1))))
        elif w == 10:
            out.append(("split", pl.i32(0), pl.i32(4), pl.u16(8), pl.u16(10), _points(pl, 0), _points(pl, 1)))
        elif w == 11:
            out.append(("death", pl.i32(0), pl.u16(4)))
        elif w == 12:
            hit = pl.i32(12) if pl.u16(6) == 1 else None
            out.append(("sonar", pl.i32(0), pl.u16(4), struct_u64(pl, 16), hit, pl.u16(24)))
    return root.text(0), (root.text(1), root.text(2)), root.child(4), out


def struct_u64(st, off):
    return int.from_bytes(st._raw(off, 8), "little")


class Turn:
    __slots__ = ("did", "team", "round", "proc_turn", "text", "action", "arg", "tle", "instr", "length",
                 "head", "outcome", "ate", "born_round", "born_len")

    def __repr__(self):
        return f"Turn(r{self.round} {self.team}{self.did} L{self.length} {self.action} {self.arg})"


def turns(path, protocol3=True, render_text=True, deaths=None, round_hook=None):
    """Yield a Turn for every dragon turn, in engine order, with the exact round block it received.
    protocol3: render ECHOES from the second turn of each process on (our bots always ask for protocol 3).
    deaths: optional list that receives every death (round, id, team, length, cause, head, id whose turn it was).
    round_hook: optional f(round, bodies, team, pearls) called as each round starts - the board as the previous round
    left it, which is what that round's pearl spawn attempts see (docs: pearls tick before any dragon moves)."""
    map_text, bots, _, evs = events(path)
    md = decode_text(map_text)
    W, H = md["W"], md["H"]
    kelp, portal = md["kelp"], md["portal"]

    def cell(p):
        return p[1] * W + p[0]

    def step(c, d):
        if (c, d) in portal:
            return portal_exit(md, c, d)
        x, y = c % W, c // W
        return ((y + DY[d]) % H) * W + (x + DX[d]) % W

    def edge_tok(c, d):
        if (c, d) in kelp:
            return "w"
        pid = portal.get((c, d))
        return "." if pid is None else str(pid)

    bodies = {}                                   # id -> [cell, ...] head first
    facing = {}
    team = {}
    born = {}                                     # id -> (round, length)
    for i, (t, segs) in enumerate(md["dragons"]):
        body = [cell(p) for p in segs]
        bodies[i] = body
        team[i] = "AB"[t]
        born[i] = (0, len(body))
        facing[i] = next((d for d in range(4) if step(body[1], d) == body[0]), 0)
    pearls = set()
    due = {}
    inbox = collections.defaultdict(list)
    echoes = {}
    proc_turns = collections.Counter()
    inherited = set()                             # split children inherit the parent's protocol (ECHOES from turn 1)
    rnd = -1
    cur = None                                    # Turn being played (to attach its action and outcome)

    def seg_dir(body, i):
        if i == 0:
            return None
        for d in range(4):
            if step(body[i], d) == body[i - 1]:
                return d
        return 0

    def render(did):
        body = bodies[did]
        head = body[0]
        hx, hy = head % W, head // W
        me = team[did]
        lines = [f"ROUND {rnd}", f"DIR {LET[facing[did]]}", f"LENGTH {len(body)}",
                 f"UNIT_COUNT {sum(1 for k in bodies if team[k] == me)}"]
        msgs = inbox.pop(did, [])
        lines.append(f"NUM_MSGS {len(msgs)}")
        lines += [str(v) for v in msgs]
        if protocol3 and (proc_turns[did] >= 1 or did in inherited):
            e = echoes.pop(did, [0, 0, 0, 0, 0])
            lines.append("ECHOES " + " ".join(map(str, e)))
        else:
            echoes.pop(did, None)
        win = []
        for oy in range(-3, 4):
            for ox in range(-3, 4):
                x, y = (hx + ox) % W, (hy + oy) % H
                c = y * W + x
                win.append(c)
                t = -1 if c not in due else due[c] - rnd
                lines.append(f"{x} {y} {1 if c in pearls else 0} {t}")
        inwin = set(win)
        parts = []
        for k in sorted(bodies):
            b = bodies[k]
            for i, c in enumerate(b):
                if c in inwin:
                    d = facing[k] if i == 0 else seg_dir(b, i)
                    parts.append(f"{team[k]} {k} {c % W} {c // W} {LET[d]} {1 if i == 0 else 0}")
        lines.append(f"DRAGON_BODIES {len(parts)}")
        lines += parts
        for r in range(8):                        # horizontal edges: north side of window row r (row 7 = south of 6)
            if r < 7:
                row = [edge_tok(win[r * 7 + k], 0) for k in range(7)]
            else:
                row = [edge_tok(win[6 * 7 + k], 2) for k in range(7)]
            lines.append(" ".join(row))
        for r in range(7):                        # vertical edges: west side of each tile, then the east of the last
            row = [edge_tok(win[r * 7 + k], 3) for k in range(7)] + [edge_tok(win[r * 7 + 6], 1)]
            lines.append(" ".join(row))
        return "\n".join(lines) + "\n"

    for ev in evs:
        kind = ev[0]
        if kind == "round":
            rnd = ev[1] if ev[1] is not None else rnd + 1
            if round_hook is not None:
                round_hook(rnd, bodies, team, pearls)
        elif kind == "countdown":
            c = cell(ev[1])
            due[c] = (max(0, ev[2] - 1)) if rnd < 0 else rnd + ev[2]
        elif kind == "tile":
            c = cell(ev[1])
            if ev[2]:
                pearls.add(c)
            else:
                pearls.discard(c)
        elif kind == "turn":
            did = ev[1]
            if did not in bodies:
                continue
            if cur is not None:
                yield cur
            t = Turn()
            t.did, t.team, t.round = did, team[did], rnd
            t.proc_turn = proc_turns[did]
            t.text = render(did) if render_text else None
            t.length = len(bodies[did])
            t.head = bodies[did][0]
            t.action = t.arg = t.tle = t.instr = None
            t.outcome = "alive"
            t.ate = 0
            t.born_round, t.born_len = born[did]
            proc_turns[did] += 1
            cur = t
        elif kind == "action":
            if cur is not None and cur.did == ev[1]:
                cur.action, cur.arg, cur.tle, cur.instr = ev[2], ev[3], ev[4], ev[5]
                if ev[4]:
                    proc_turns[ev[1]] = -1            # a timed-out bot restarts as a new process
                    inherited.discard(ev[1])
        elif kind == "update":
            did, f, hd, tl = ev[1], ev[2], cell(ev[3]), cell(ev[4])
            b = bodies.get(did)
            if b is None:
                continue
            if rnd < 0:                               # placement record before round 0: facing only
                facing[did] = f
                continue
            before = len(b)
            facing[did] = f
            b.insert(0, hd)
            while len(b) > 1 and b[-1] != tl:
                b.pop()
            if cur is not None and cur.did == did and len(b) > before:
                cur.ate += len(b) - before
        elif kind == "split":
            _, parent, child, tm, cf, pb, cb = ev
            bodies[parent] = [cell(p) for p in pb]
            bodies[child] = [cell(p) for p in cb]
            facing[child] = cf
            team[child] = "AB"[tm]
            inherited.add(child)
            born[child] = (rnd, len(cb))
        elif kind == "death":
            did = ev[1]
            if cur is not None and cur.did == did:
                cur.outcome = RD.DEATH.get(ev[2], ev[2])
            if deaths is not None and did in bodies:
                deaths.append((rnd, did, team[did], len(bodies[did]), RD.DEATH.get(ev[2], ev[2]), bodies[did][0],
                               cur.did if cur is not None else None))
            bodies.pop(did, None)
        elif kind == "sonar":
            _, sender, direction, value, hit, hk = ev
            if hit is not None:
                inbox[hit].append(value)
            if hk in ECHO_KINDS:
                e = echoes.setdefault(sender, [0, 0, 0, 0, 0])
                e[ECHO_KINDS.index(hk)] += 1
    if cur is not None:
        yield cur


def game_info(path):
    map_text, bots, res, _ = events(path)
    md = decode_text(map_text)
    name = next((l.split(None, 1)[1] for l in map_text.splitlines() if l.startswith("MAP_NAME")), "?")
    out = {"map": name, "W": md["W"], "H": md["H"], "bots": bots}
    if res is not None:
        out["end"] = RD.END.get(res.u16(2), res.u16(2))
        out["winner"] = "AB"[res.u16(6)] if res.u16(4) == 1 and res.u16(6) in (0, 1) else None
        for k, t in ((0, "A"), (1, "B")):
            st = res.child(k)
            if st is not None:
                out[t] = {"dragons": st.i32(0), "longest": st.i32(4), "total": st.i32(8)}
    return out
