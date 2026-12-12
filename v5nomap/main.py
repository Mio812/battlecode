"""UNSW Battlecode bot v1 - heuristic dragon.

Per turn, every candidate move is scored by:
  1. a hard safety filter  (kelp, any occupied tile incl. own tail -> fatal; portals -> last resort)
  2. head-on risk          (enemy heads adjacent to the destination can trade us off)
  3. time-aware flood fill (bodies free up as tails recede; reject pockets smaller than our length)
  4. food                  (BFS distance to visible pearls / tiles about to spawn, remembered pearls)
  5. exploration           (visit penalty + straight bonus, so dragons do not dither)
Splitting is gated by length, team size, round and local safety. All weights live in params.py
so the evaluation harness can A/B them.
"""
from collections import deque

import helper as unswbc

try:
    from params import P
except Exception:  # params.py missing -> defaults
    P = {}


def _cfg(key, default):
    return P.get(key, default)


# Split policy depends on the map's pearl regime (mechanism analysis, README "Mechanism findings"):
#   abundant maps: champions never split voluntarily (the round-500 decider is the single longest dragon)
#   scarce maps:   build numbers first with length-2 children (head-on attrition wipes out small teams), then grow
SPLIT_MIN_LEN = _cfg("SPLIT_MIN_LEN", 8)   # abundant: split once at least this long
SPLIT_CHILD = _cfg("SPLIT_CHILD", 3)       # abundant: child length
SPLIT_UNTIL = _cfg("SPLIT_UNTIL", 350)     # abundant: stop splitting after this round
TEAM_CAP = _cfg("TEAM_CAP", 24)            # abundant: do not split beyond this many living dragons
CHAMPIONS = _cfg("CHAMPIONS", True)        # abundant: starting / inheriting dragons do not split voluntarily
CHAMP_INHERIT = _cfg("CHAMP_INHERIT", 6)   # a child born with at least this length continues a long dragon
S_SPLIT_MIN_LEN = _cfg("S_SPLIT_MIN_LEN", 4)   # scarce regime
S_SPLIT_CHILD = _cfg("S_SPLIT_CHILD", 2)
S_SPLIT_UNTIL = _cfg("S_SPLIT_UNTIL", 400)
S_TEAM_CAP = _cfg("S_TEAM_CAP", 16)
RESERVE = _cfg("RESERVE", 6)               # last slots below the 64 limit are kept for long dragons' escapes
# regime by map size: exact for all 13 bundled maps (the ladder uses them); unknown sizes -> REGIME_DEFAULT
SIZE_REGIME = {(16, 16): "scarce", (32, 32): "scarce", (25, 35): "scarce", (25, 25): "scarce",
               (11, 11): "abundant", (54, 18): "abundant", (64, 64): "abundant", (32, 16): "abundant",
               (60, 40): "abundant", (48, 24): "abundant"}
REGIME_DEFAULT = _cfg("REGIME_DEFAULT", "abundant")
AREA_CAP = _cfg("AREA_CAP", 60)            # flood-fill cap
W_EAT = _cfg("W_EAT", 400.0)
W_PEARL = _cfg("W_PEARL", 250.0)
W_FUTURE = _cfg("W_FUTURE", 120.0)
W_MEMORY = _cfg("W_MEMORY", 30.0)
W_HEADON = _cfg("W_HEADON", 3000.0)
W_HEAD2 = _cfg("W_HEAD2", 150.0)
W_TRAP = _cfg("W_TRAP", 1500.0)
W_VISIT = _cfg("W_VISIT", 4.0)
FUTURE_MAX = _cfg("FUTURE_MAX", 4)         # only chase spawns this imminent
MEMORY_TTL = _cfg("MEMORY_TTL", 60)        # forget unseen pearls after this many rounds
ESC_BONUS = _cfg("ESC_BONUS", 12)          # partial credit for reaching never-seen tiles
MIN_ROOM = _cfg("MIN_ROOM", 0)             # (B) scoring wants at least this much reachable room (0 = off)
W_ALLY = _cfg("W_ALLY", 15.0)              # (A) penalty per ally segment within 2 of the destination (accepted)
W_ALLYHEAD = _cfg("W_ALLYHEAD", 300.0)     # (A) penalty per ally head adjacent to the destination (accepted)
FUTURE_EXACT = _cfg("FUTURE_EXACT", False)   # (A4) countdown t spawns at the start of round r+t: need depth >= t+1
VISIT_DECAY = _cfg("VISIT_DECAY", 1.0)       # (A5) per-round decay of the visit penalty (1.0 = never decays)
W_HEAD2_LONG = _cfg("W_HEAD2_LONG", None)    # (A6) distance-2 enemy-head penalty for dragons of length >= 8
USE_MAPDB = _cfg("USE_MAPDB", True)          # (B1) identify the ladder map and preload walls/portals/hot tiles
W_HOT = _cfg("W_HOT", 40.0)                  # (B2) bonus for closing in on the map's hottest spawn tiles
DEBUG = _cfg("DEBUG", False)
DIAG = _cfg("DIAG", False)                 # log one decision record per turn (for death forensics)

DX = (0, 1, 0, -1)          # N, E, S, W
DY = (-1, 0, 1, 0)
OPP = (2, 3, 0, 1)
LETTERS = "NESW"
FACING = {"N": 0, "E": 1, "S": 2, "W": 3}
INF = 10 ** 9

ct = None
game = None
W = H = 0
ME = -1
MY_TEAM = ""
REGIME = "abundant"
first_round = None  # first round this process played (0 = a starting dragon)
first_len = None    # our length on that first turn (>= CHAMP_INHERIT = we continue a long dragon)
# Edge sides are ints: cell * 4 + dir (int hashing is much cheaper than tuples in the judge's metered Python,
# and a whole map loads with one C-level set.update).
kelp = set()        # sides known to be kelp (both sides of each edge)
portals = set()     # sides known to be portals
visits = {}         # cell -> (decayed visit count, round)
mem_pearls = {}     # cell -> round last seen holding a pearl
seen_cells = set()  # every tile this dragon has ever had in view (kelp there is known)
MAP_KNOWN = False   # True once the ladder map is identified: every wall is known everywhere
path = deque(maxlen=800)  # head positions, oldest first: our body is always the last L of them


def nb(c, d):
    x = c % W
    y = c // W
    return ((y + DY[d]) % H) * W + (x + DX[d]) % W


def vis_get(c, rnd):
    """(A5) visit count of tile c, decayed by VISIT_DECAY per round since it was last updated."""
    v = visits.get(c)
    if v is None:
        return 0.0
    val, r0 = v
    return val if VISIT_DECAY >= 1.0 else val * (VISIT_DECAY ** (rnd - r0))


def tdist(a, b):
    ax, ay = a % W, a // W
    bx, by = b % W, b // W
    dx = abs(ax - bx)
    dy = abs(ay - by)
    return min(dx, W - dx) + min(dy, H - dy)


def parse(collect_obs=False):
    """Turn the helper's raw window lines into compact structures (cheaper than Tile objects).
    With collect_obs, also return what every visible edge side is ('.', 'w' or 'p') - used to identify the map."""
    obs = {} if collect_obs else None
    v = ct.vision
    tl, bl, el = v._tile_lines, v._body_lines, v._edge_lines
    win = [0] * 49
    pearls = set()
    ptime = {}
    for i in range(49):
        x, y, hp, pt = tl[i].split()
        c = int(y) * W + int(x)
        win[i] = c
        if hp == "1":
            pearls.add(c)
        ptime[c] = int(pt)
    hz = "".join(el[:8]).split()
    vt = "".join(el[8:]).split()
    for i in range(49):
        r, k = divmod(i, 7)
        c = win[i]
        edges = (hz[r * 7 + k], vt[r * 8 + k + 1], hz[(r + 1) * 7 + k], vt[r * 8 + k])  # N E S W
        for d in range(4):
            e = edges[d]
            if obs is not None:
                obs[c * 4 + d] = e if e in (".", "w") else "p"
            if e == "." or MAP_KNOWN:          # once the map is known, every wall/portal is already loaded
                continue
            if e == "w":
                kelp.add(c * 4 + d)
                kelp.add(nb(c, d) * 4 + OPP[d])
            else:
                portals.add(c * 4 + d)
                portals.add(nb(c, d) * 4 + OPP[d])
    occ = {}
    for line in bl:
        t, did, x, y, f, ih = line.split()
        occ[int(y) * W + int(x)] = (t, int(did), FACING[f], ih == "1")
    return win, set(win), pearls, ptime, occ, obs


# ---------------------------------------------------------------- map knowledge (B1)
# The ladder's 11 maps are byte-identical to the bundled files (GET /maps); the decoder was verified against
# 42M engine-observed edge sides with 0 mismatches. Unknown sizes / inconsistent views -> no preload.
MAPS_BY_SIZE = {(54, 18): ["autarky"], (64, 64): ["big_empty"], (32, 32): ["default"], (16, 16): ["default_small"],
                (32, 16): ["devil", "dilemma"], (25, 35): ["queen_of_spades"], (60, 40): ["schooltime"],
                (48, 24): ["stronghold", "trauma"], (25, 25): ["trophy"]}
map_name = None       # resolved map name, "?" if unknown/inconsistent
map_cands = None      # [(name, data)] still consistent with everything seen
HOT = []              # [(cell, rate)] the map's most frequent spawn tiles


def load_map(name):
    import os
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mapdb", name + ".txt")
    with open(path, encoding="utf-8") as fh:
        lines = fh.read().split("\n")
    kel = set(map(int, lines[0].split()[1:]))           # both sides already listed: one C-level pass
    por = set(map(int, lines[1].split()[1:][0::2]))
    toks = lines[2].split()[1:]
    hot = [(int(toks[i]), 2.0 / int(toks[i + 1])) for i in range(0, len(toks), 2)]
    return {"kelp": kel, "portal": por, "hot": hot}


def identify(obs):
    """Keep the candidate maps whose walls/portals agree with every side we can see; preload once one remains."""
    global map_name, map_cands, MAP_KNOWN
    if map_cands is None:
        try:
            map_cands = [(n, load_map(n)) for n in MAPS_BY_SIZE.get((W, H), [])]
        except OSError:
            map_cands = []
    keep = []
    for n, dat in map_cands:
        dk, dp = dat["kelp"], dat["portal"]
        if all((ch == "w") == (side in dk) and (ch == "p") == (side in dp) for side, ch in obs.items()):
            keep.append((n, dat))
    map_cands = keep
    if len(keep) == 1:
        map_name = keep[0][0]
        dat = keep[0][1]
        kelp.update(dat["kelp"])
        portals.update(dat["portal"])
        MAP_KNOWN = True                  # every wall is known now: the flood fill may walk anywhere
        HOT[:] = dat["hot"]
        if DIAG:
            ct.output_log(f"MAPID {map_name}")
    elif not keep:
        map_name = "?"
    else:                                 # still ambiguous: only walls common to all candidates (never a phantom)
        kelp.update(set.intersection(*(d["kelp"] for _, d in keep)))


def free_after(occ, win_border):
    """Earliest BFS depth at which each occupied tile may be entered (bodies shift as tails recede).
    Tiles we cannot order reliably stay blocked (absent from the dict -> INF)."""
    by_id = {}
    for c, o in occ.items():
        by_id.setdefault(o[1], []).append(c)
    fa = {}
    my_tail = None
    my_order = None
    for did, segs in by_id.items():
        segset = set(segs)
        pointed = set()
        for c in segs:
            o = occ[c]
            if not o[3]:
                pointed.add(nb(c, o[2]))
        tails = [c for c in segs if c not in pointed and not occ[c][3]]
        if len(tails) != 1:
            continue
        tail = tails[0]
        if did == ME:
            if len(segs) != ct.length:
                continue            # part of our own body is out of view
        elif tail in win_border:
            continue                # that dragon's body may continue out of view
        order = []
        c = tail
        seen = set()
        while c in segset and c not in seen:
            seen.add(c)
            order.append(c)
            if occ[c][3]:
                break
            c = nb(c, occ[c][2])
        for k, cell in enumerate(order):
            fa[cell] = k + 2
        if did == ME:
            my_tail = tail
            my_order = order
    L = ct.length
    if my_tail is None and len(path) >= L:
        # our body is exactly the last L head positions, even where we cannot see it
        order = list(path)[-L:]
        for k, cell in enumerate(order):
            if cell in occ and occ[cell][1] == ME:
                fa[cell] = k + 2
        my_tail = order[0]
        my_order = order
    return fa, my_tail, my_order


def explore(start, occ, fa, inwin, pearls, ptime):
    """BFS from `start` (depth 1 = after our move). Returns area, pearl depth, future-pearl depth."""
    q = deque([(start, 1)])
    seen = {start}
    area = 0
    escaped = False
    dp = None
    df = None
    while q:
        c, depth = q.popleft()
        area += 1
        if dp is None and c in pearls:
            dp = depth
        if df is None and c not in occ:
            t = ptime.get(c, -1)
            if 0 <= t <= FUTURE_MAX and t + (1 if FUTURE_EXACT else 0) <= depth:
                df = depth
        if area >= AREA_CAP:
            break
        for d in range(4):
            if c * 4 + d in kelp or c * 4 + d in portals:
                continue
            n = nb(c, d)
            if n in seen:
                continue
            seen.add(n)
            if n not in inwin:
                if not MAP_KNOWN and n not in seen_cells:
                    escaped = True      # never seen: unknown, only partial credit
                    continue
                q.append((n, depth + 1))  # seen before: kelp is remembered, walk on
                continue
            if n in occ and depth + 1 < fa.get(n, INF):
                continue
            q.append((n, depth + 1))
    if escaped:
        area = min(AREA_CAP, area + ESC_BONUS)
    return area, dp, df


def enemy_heads(occ):
    return [c for c, o in occ.items() if o[3] and o[0] != MY_TEAM]


def is_champion():
    """ONE starting dragon per team (ids alternate A,B,A,B in every ladder map, so id 0 / id 1 are each team's
    first dragon - the long one on autarky and dilemma), plus children that inherited a long body from an
    emergency split. v4 made EVERY starting dragon a champion, so no farmers were ever born (3 vs 63 dragons)."""
    if first_round is None:
        return False
    if first_round <= 0:
        return ME <= 1
    return (first_len or 0) >= CHAMP_INHERIT


def try_split(head, occ, my_tail, my_order, heads):
    L = ct.length
    if REGIME == "scarce":
        min_len, child, until, cap = S_SPLIT_MIN_LEN, S_SPLIT_CHILD, S_SPLIT_UNTIL, S_TEAM_CAP
    else:
        min_len, child, until, cap = SPLIT_MIN_LEN, SPLIT_CHILD, SPLIT_UNTIL, TEAM_CAP
        if CHAMPIONS and is_champion():
            return False                      # champions grow; farmers split
    if game.round_num > until or L < min_len or my_tail is None:
        return False
    if ct.unit_count >= min(game.unit_limit - RESERVE, cap):
        return False
    if not ct.can_split(child):
        return False
    for eh in heads:                      # we stand still this turn: nobody may reach us
        if tdist(eh, head) <= 3:
            return False
    neck = my_order[1] if len(my_order) > 1 else None
    for d in range(4):                    # the child (head = our tail) needs a free first step
        if my_tail * 4 + d in kelp or my_tail * 4 + d in portals:
            continue
        n = nb(my_tail, d)
        if n != neck and n not in occ:
            ct.do_split(child)
            return True
    return False


def execute_turn():
    global first_round, first_len
    if first_round is None:
        first_round, first_len = game.round_num, ct.length
    head = ct.get_position()
    head = head.y * W + head.x
    win, inwin, pearls, ptime, occ, obs = parse(collect_obs=USE_MAPDB and map_name is None)
    if obs is not None:
        identify(obs)
    if DIAG:
        _last_occ[:] = [occ]
    seen_cells.update(win)
    rnd = game.round_num

    for c in win:                          # pearl memory
        if c in pearls:
            mem_pearls[c] = rnd
        elif c in mem_pearls:
            del mem_pearls[c]
    for c in [c for c, r in mem_pearls.items() if rnd - r > MEMORY_TTL]:
        del mem_pearls[c]

    border = {win[i] for i in range(49) if i // 7 in (0, 6) or i % 7 in (0, 6)}
    if not path or path[-1] != head:       # a split turn does not move us: no duplicate entry
        path.append(head)
    fa, my_tail, my_order = free_after(occ, border)
    heads = enemy_heads(occ)
    visits[head] = (vis_get(head, game.round_num) + 1.0, game.round_num)

    L = ct.length
    if try_split(head, occ, my_tail, my_order, heads):
        diag("V", L, "-", 0, False, 0)
        return

    target = None
    if mem_pearls and not pearls:
        target = min(mem_pearls, key=lambda c: tdist(head, c))
    hot_target = None                      # (B2) no pearl in sight or memory: head for the map's hot spawn tiles
    if HOT and not pearls and target is None:
        hot_target = max(HOT, key=lambda cr: cr[1] / (1.0 + tdist(head, cr[0])))[0]

    cur = FACING[ct.get_dir().value]
    best, best_s = None, -INF
    safe_found = False                     # a move that is neither fatal, trapped nor a blind portal
    nonfatal = 0
    info = {}                              # d -> (is_portal, area, need)
    for d in range(4):
        if head * 4 + d in kelp:
            continue                       # certain death
        dest = nb(head, d)
        if head * 4 + d in portals:
            s = -5000.0                    # unknown landing: only if nothing else survives
            nonfatal += 1
            info[d] = (True, -1, 0)
        elif dest in occ:
            continue                       # body, head or our own tail: certain death
        else:
            nonfatal += 1
            area, dp, df = explore(dest, occ, fa, inwin, pearls, ptime)
            need = min(L + 1, AREA_CAP)    # the flood fill stops at AREA_CAP, so cap the demand too
            if area >= need:
                safe_found = True
            info[d] = (False, area, need)
            s = 0.0
            thr1 = 0
            for dd in range(4):
                if dest * 4 + dd in kelp:
                    continue
                o = occ.get(nb(dest, dd))
                if o and o[3] and o[0] != MY_TEAM:
                    thr1 += 1
            s -= W_HEADON * thr1
            w2 = W_HEAD2_LONG if (W_HEAD2_LONG is not None and L >= 8) else W_HEAD2
            s -= w2 * sum(1 for eh in heads if tdist(eh, dest) == 2)
            room = min(max(need, MIN_ROOM), AREA_CAP)   # (B) comfort threshold; doom threshold stays `need`
            if area < room:
                s -= 500.0 + W_TRAP * (room - area) / room
            s += min(area, AREA_CAP)
            if W_ALLY or W_ALLYHEAD:                     # (A) spread out: teammates box each other in
                dx0, dy0 = dest % W, dest // W
                near = hadj = 0
                for oy in (-2, -1, 0, 1, 2):
                    for ox in (-2, -1, 0, 1, 2):
                        o = occ.get(((dy0 + oy) % H) * W + (dx0 + ox) % W)
                        if o is None or o[0] != MY_TEAM or o[1] == ME:
                            continue
                        if o[3] and abs(ox) + abs(oy) == 1:
                            hadj += 1
                        else:
                            near += 1
                s -= W_ALLY * near + W_ALLYHEAD * hadj
            if dest in pearls:
                s += W_EAT
            elif dp:
                s += W_PEARL / dp
            if df:
                s += W_FUTURE / df
            if target is not None and tdist(dest, target) < tdist(head, target):
                s += W_MEMORY
            if hot_target is not None and tdist(dest, hot_target) < tdist(head, hot_target):
                s += W_HOT
            s -= W_VISIT * vis_get(dest, game.round_num)
            if d == cur:
                s += 2.0
        if s > best_s:
            best, best_s = d, s

    # Emergency split: if nothing survives comfortably (fatal / pocket smaller than us / blind portal),
    # shed everything but 2 segments. The child spawns at our tail, facing away, and can back out;
    # a length-2 parent also fits in far smaller pockets.
    best_area = max((a for _, a, _ in info.values()), default=-1)
    if best is None or not safe_found:
        # short dragons may not take the last RESERVE slots: they are kept for long dragons' escapes
        room_left = ct.unit_count < (game.unit_limit if L >= 8 else game.unit_limit - RESERVE)
        if L >= 4 and room_left and ct.can_split(L - 2):
            ct.do_split(L - 2)
            diag("E", L, "-", nonfatal, safe_found, best_area)
            if DEBUG:
                ct.set_indicator_string(f"ESCAPE-SPLIT {L - 2}")
            return

    if best is None:                       # certain death: at least take an enemy with us
        best = last_resort(head, occ, cur)
        act = "L"
    else:
        is_portal, area, need = info[best]
        act = "P" if is_portal else ("T" if area < need else "M")
    ct.make_move(unswbc.Direction.get_direction_list()[best])
    diag(act, L, LETTERS[best], nonfatal, safe_found, info.get(best, (False, -1, 0))[1])
    if DEBUG:
        ct.set_indicator_string(f"{LETTERS[best]} {best_s:.0f} L{L}")


def diag(act, L, d, nonfatal, safe, area):
    """One decision record per turn: what we did and what we believed about it (death forensics).
    The last field says what sits on each side N,E,S,W: . free  k kelp  p portal  s our own body
    a/A ally body/head  e/E enemy body/head."""
    if DIAG:
        ct.output_log(f"DIAG {game.round_num} {act} L{L} d{d} nf{nonfatal} sf{int(bool(safe))} a{area}"
                      f" b{_blockers()}")


def _blockers():
    here = ct.get_position()
    head = here.y * W + here.x
    occ = _last_occ[0] if _last_occ else {}
    out = []
    for d in range(4):
        if head * 4 + d in kelp:
            out.append("k")
            continue
        if head * 4 + d in portals:
            out.append("p")
            continue
        o = occ.get(nb(head, d))
        if o is None:
            out.append(".")
        elif o[1] == ME:
            out.append("s")
        elif o[0] == MY_TEAM:
            out.append("A" if o[3] else "a")
        else:
            out.append("E" if o[3] else "e")
    return "".join(out)


_last_occ = []


def last_resort(head, occ, cur):
    """Every move kills us. Prefer ramming an enemy head (a trade); never ram an ally's head."""
    ranked = []
    for d in range(4):
        o = None if head * 4 + d in kelp else occ.get(nb(head, d))
        if o and o[3] and o[0] != MY_TEAM:
            rank = 0                        # enemy head: both die
        elif o and o[3]:
            rank = 3                        # ally head: would kill a teammate too
        else:
            rank = 1 if d == cur else 2     # wall / body: only we die
        ranked.append((rank, d))
    return min(ranked)[1]


def main():
    global ct, game, W, H, ME, MY_TEAM, REGIME
    ct, game = unswbc.init()
    W, H = game.width, game.height
    ME = ct.get_id()
    MY_TEAM = ct.get_team().value
    REGIME = SIZE_REGIME.get((W, H), REGIME_DEFAULT)
    try:
        while unswbc.update(ct, game):
            try:
                execute_turn()
            except Exception as exc:       # never die of a bug: fall back to any open move
                fallback(exc)
            unswbc.end_turn()
    except EOFError:
        return


def fallback(exc):
    here = ct.get_position()
    tile = ct.get_tile(here)
    for d in unswbc.Direction.get_direction_list():
        edge = tile.get_edge(d) if tile else None
        if edge is not None and edge.get_edge_type() == unswbc.EdgeType.KELP:
            continue
        ahead = ct.get_tile(here.add_dir(d))
        if ahead is None or ahead.get_dragon() is None:
            ct.make_move(d)
            break
    else:
        ct.make_move(unswbc.Direction.NORTH)
    diag("X", ct.length, "?", -1, False, -1)
    if DEBUG or DIAG:
        ct.output_log("fallback", repr(exc)[:160])


if __name__ == "__main__":
    main()
