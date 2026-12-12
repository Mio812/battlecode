"""UNSW Battlecode bot v6 - heuristic dragon, rebuilt around what the ladder's top teams actually do.

Per turn, every candidate move is scored by:
  1. a hard safety filter  (kelp, any occupied tile incl. own tail -> fatal; portals -> last resort)
  2. head-on               (short dragons trade themselves for enemy heads; long dragons keep away from them)
  3. time-aware flood fill (bodies free up as tails recede; reject pockets smaller than our length)
  4. food                  (BFS distance to visible pearls / tiles about to spawn, remembered pearls, hot tiles)
  5. exploration           (visit penalty + straight bonus, so dragons do not dither)
Splitting follows the top teams (319 replays of the ladder's top 25): split at length 4 into 2 + 2 from the
first rounds, up to the unit limit. The map decides the game (MODE): on "war" maps top games end by
elimination (numbers + head-on trades win); on "growth" maps they go to round 500 and the longest dragon wins,
so one champion per team never splits and keeps away from enemy heads.
All weights live in params.py so the evaluation harness can A/B them.
"""
from collections import deque

import helper as unswbc

try:
    from params import P
except Exception:  # params.py missing -> defaults
    P = {}


def _cfg(key, default):
    return P.get(key, default)


# Game mode by map (top-25 ladder games, endgame_scan/combat_scan): "war" maps end by elimination in 58-97% of
# games, "growth" maps go to round 500 in 93-100% (Autarky 62%). Map size alone decides it on the ladder's 11 maps.
MODE_BY_SIZE = {(16, 16): "war", (32, 16): "war", (25, 35): "war", (25, 25): "war", (32, 32): "war",
                (11, 11): "war", (64, 64): "growth", (60, 40): "growth", (48, 24): "growth", (54, 18): "growth",
                (63, 27): "growth"}
MODE_DEFAULT = _cfg("MODE_DEFAULT", "war")
# Size is ambiguous for 32x16 (devil and dilemma are war maps, portals a growth map): once the map is identified its
# name decides. Portals: 53/56 top games went to round 500; Slithery Fight: 65/66 (newmap_scan, 2026-09-27).
MODE_BY_MAP = {"portals": "growth", "slithery_fight": "growth", "devil": "war", "dilemma": "war"}
# Maps whose long starting dragon sits at a fountain corridor: keep it whole (it farms the fountain; splitting it
# into 2s lost Autarky 0-4 to v6.1, which kept it).
CHAMPION_MAPS = {"autarky"}
# Splitting: winners split at length 4 (83% war / 72% growth) into 2 + 2, from round 0-4, up to the unit limit.
SPLIT_MIN_LEN = _cfg("SPLIT_MIN_LEN", 4)
SPLIT_CHILD = _cfg("SPLIT_CHILD", 2)
SPLIT_UNTIL = _cfg("SPLIT_UNTIL", 440)     # war: then grow, in case the game reaches round 500 (longest wins)
G_SPLIT_UNTIL = _cfg("G_SPLIT_UNTIL", 350) # growth: then grow; the longest becomes the fed champion
TEAM_CAP = _cfg("TEAM_CAP", 58)
CHAMPIONS = _cfg("CHAMPIONS", False)       # growth: keep one starting dragon unsplit (off: top teams' champions
                                           # are born late - median round 233-478 - and are 2-5 long at round 200;
                                           # scrims: our early champion held the team's mass, then died)
CHAMP_INHERIT = _cfg("CHAMP_INHERIT", 6)   # a child born with at least this length continues a long dragon
SPLIT_SAFE_DIST = _cfg("SPLIT_SAFE_DIST", 2)   # no split with an enemy head this close (we stand still)
RESERVE = _cfg("RESERVE", 6)               # last slots below the 64 limit are kept for long dragons' escapes
# Head-on: a move into an enemy head kills both, whatever their lengths. Top teams' short dragons trade freely
# (winners attack 14-37 times a game on war maps; 3-long attackers snipe 9+ long dragons on growth maps).
ATTACK_MAX_L = _cfg("ATTACK_MAX_L", 3)     # dragons this short move into adjacent enemy heads
W_ATTACK = _cfg("W_ATTACK", 1000.0)
W_ATTACK_LEN = _cfg("W_ATTACK_LEN", 150.0) # per visible enemy segment beyond our own length
W_HEADON_SMALL = _cfg("W_HEADON_SMALL", 0.0)   # short dragons do not fear enemy heads (a trade at worst)
W_HUNT = _cfg("W_HUNT", 30.0)              # short dragons close in on visible enemy heads
W_HUNT_BIG = _cfg("W_HUNT_BIG", 120.0)     # ... much more so on a long enemy's head
HUNT_BIG_LEN = _cfg("HUNT_BIG_LEN", 6)     # visible segments that make an enemy "long"
# Sprint attack: n steps in one turn cost n - 1 segments (a 3-long dragon can pay for 2). An enemy head two steps
# away cannot dodge a sprint - it is exactly where we see it while we move. Ladder opponents sprint 1-60 times a
# game; we never did. War maps: any enemy head; growth maps: only long enemies (sniping champions).
SPRINT_ATTACK = _cfg("SPRINT_ATTACK", True)
W_SPRINT_COST = _cfg("W_SPRINT_COST", 100.0)
# Trades need numbers: a 1-for-1 swap only wins a war of attrition for the side with more dragons. On Queen of
# Spades (2 dragons each at the start) v6.2 traded both of its dragons away and was wiped out by round 25-48.
ATTACK_MIN_UNITS = _cfg("ATTACK_MIN_UNITS", 4)   # trade freely only with this many dragons alive
ATTACK_MIN_UNITS_BIG = _cfg("ATTACK_MIN_UNITS_BIG", 2)   # a long enemy (HUNT_BIG_LEN) is worth it from here
HEAD2_LONG_FROM = _cfg("HEAD2_LONG_FROM", 5)   # W_HEAD2_LONG applies from this length (sprints reach 2 tiles)
# Endgame feeding (growth maps). Top teams' round-500 winners are fed: the champion is born late (median round
# 233-478) and grows 15-44 in the last 150 rounds while teammates die next to it (death drops every second
# segment as pearls). The longest dragon advertises itself by sonar; everyone relays; farmers stop splitting,
# walk to it and die (an illegal SPLIT 1) next to its head.
FEED = _cfg("FEED", True)
FEED_STOP_SPLIT = _cfg("FEED_STOP_SPLIT", 400)
FEED_FROM = _cfg("FEED_FROM", 420)
FEED_DIST = _cfg("FEED_DIST", 2)           # die when the champion's head is this close
FEED_GATHER = _cfg("FEED_GATHER", 360)     # the champion walks to our rendezvous (mapdb RA/RB) from this round
FEED_RADIUS = _cfg("FEED_RADIUS", 4)       # ... and keeps within this walking distance of it
FEED_RING = _cfg("FEED_RING", 3)           # feeders die on arrival within FEED_RADIUS + this of the rendezvous
FEED_KEEP = _cfg("FEED_KEEP", 10)          # never feed below this many living dragons: on Portals 30 suicides in 50
                                           # rounds left 5 dragons and the enemy wiped us out at round 453 / 480
W_RDV = _cfg("W_RDV", 300.0)               # bonus for a step down the rendezvous distance field
BEACON_MIN_L = _cfg("BEACON_MIN_L", 8)     # only a dragon this long advertises itself
BEACON_TTL = _cfg("BEACON_TTL", 25)        # rounds a beacon stays trusted
MAGIC = 0xB6C5E                            # 20-bit tag on our messages (the enemy's are ignored)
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
FUTURE_EXACT = _cfg("FUTURE_EXACT", True)    # (A4) countdown t spawns at the start of round r+t: need depth >= t+1
VISIT_DECAY = _cfg("VISIT_DECAY", 0.97)      # (A5) per-round decay of the visit penalty (1.0 = never decays)
W_HEAD2_LONG = _cfg("W_HEAD2_LONG", 800.0)   # (A6) distance-2 enemy-head penalty for long dragons
USE_MAPDB = _cfg("USE_MAPDB", True)          # (B1) identify the ladder map and preload walls/portals/hot tiles
W_HOT = _cfg("W_HOT", 40.0)                  # (B2) bonus for closing in on the map's hottest spawn tiles
W_PORTAL_BLIND = _cfg("W_PORTAL_BLIND", 40.0)   # (B3) a known portal whose landing tile is out of sight
W_FOOD = _cfg("W_FOOD", 80.0)                # no pearl in sight: a step down the map's food field (mapdb F)
# Spawn schedule: every tile in view shows its exact countdown, so each tile we have seen has a known next spawn
# round. On scarce maps (Default, Queen) we ate 0.028-0.038 pearls per dragon-turn against 0.061-0.096 for real
# opponents; heading for tiles about to spawn is information we already had and ignored.
SCHED = _cfg("SCHED", True)
SCHED_MAPS = {"default", "queen_of_spades", "trophy"}   # scarce maps only (1.6-2.4 pearls/round): on Autarky the
                                             # fountains are always "about to spawn" and the schedule jammed their
                                             # corridors (local 0-4); Default doubled pearls eaten (156 -> 334/game)
SCHED_HORIZON = _cfg("SCHED_HORIZON", 16)    # rounds / distance we plan ahead
W_SCHED = _cfg("W_SCHED", 70.0)
W_DEADEND_SMALL = _cfg("W_DEADEND_SMALL", 1500.0)  # entering a dead end (mapdb X) when too short to split-reverse
W_DEADEND = _cfg("W_DEADEND", 150.0)         # ... when long enough: a split-reversal costs 2 segments + a dragon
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
MODE = "war"
first_round = None  # first round this process played (0 = a starting dragon)
first_len = None    # our length on that first turn (>= CHAMP_INHERIT = we continue a long dragon)
# Edge sides are ints: cell * 4 + dir (int hashing is much cheaper than tuples in the judge's metered Python,
# and a whole map loads with one C-level set.update).
kelp = set()        # sides known to be kelp (both sides of each edge)
portals = set()     # sides known to be portals
visits = {}         # cell -> (decayed visit count, round)
mem_pearls = {}     # cell -> round last seen holding a pearl
sched = {}          # round -> {cells whose countdown reaches 0 then} (from what we saw)
sched_at = {}       # cell -> the spawn round recorded for it
seen_cells = set()  # every tile this dragon has ever had in view (kelp there is known)
MAP_KNOWN = False   # True once the ladder map is identified: every wall is known everywhere
champ_info = None   # (cell, round, length): the freshest / longest champion beacon heard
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
    With collect_obs, also return what every visible edge side is ('.', 'w' or 'p') - used to identify the map.
    Once the map is known, a visible wall or portal it does not have means we identified it wrongly (the ladder
    added maps on 2026-09-26, one the size of two others): forget the map rather than walk into real kelp."""
    global MAP_KNOWN, map_name, rdv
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
            if e == ".":
                continue
            if MAP_KNOWN:                      # every wall/portal is already loaded - unless the map is wrong
                if c * 4 + d in (kelp if e == "w" else portals):
                    continue
                MAP_KNOWN = False
                map_name = "?"
                rdv = False
                pexit.clear()
                HOT[:] = []
                FOOD[:] = []
                FOOD_RAW[:] = []
                DEAD.clear()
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
                (32, 16): ["devil", "dilemma", "portals"], (25, 35): ["queen_of_spades"], (60, 40): ["schooltime"],
                (48, 24): ["stronghold", "trauma"], (25, 25): ["trophy"], (63, 27): ["slithery_fight"]}
map_name = None       # resolved map name, "?" if unknown/inconsistent
map_cands = None      # [(name, data)] still consistent with everything seen
HOT = []              # [(cell, rate)] the map's most frequent spawn tiles
pexit = {}            # (B3) portal side -> landing tile, once the map is known (partner edge, same direction)
FOOD = []             # walking distance of every tile to the nearest rich spawn tile (offline BFS, mapdb F)
FOOD_RAW = []         # its unparsed line, until our second turn
DEAD = set()          # dead-end tiles (outside the 2-core): a dragon inside can never turn round


def load_map(name):
    import os
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mapdb", name + ".txt")
    with open(path, encoding="utf-8") as fh:
        lines = fh.read().split("\n")
    kel = set(map(int, lines[0].split()[1:]))           # both sides already listed: one C-level pass
    ptoks = lines[1].split()[1:]
    por = set(map(int, ptoks[0::2]))
    toks = lines[2].split()[1:]
    hot = [(int(toks[i]), 2.0 / int(toks[i + 1])) for i in range(0, len(toks), 2)]
    food = next((l for l in lines[4:] if l.startswith("F ")), "")
    dead = next((l for l in lines[4:] if l.startswith("X ")), "")
    return {"kelp": kel, "portal": por, "hot": hot, "ptoks": ptoks, "food": food, "dead": dead}


def portal_exits(ptoks):
    """A step through a portal leaves by its partner (same id, same orientation) in the same direction
    (docs, Execution order); the replay rebuilder uses the same rule and matched the engine exactly."""
    by = {}
    for i in range(0, len(ptoks), 2):
        c, d = divmod(int(ptoks[i]), 4)
        by.setdefault((ptoks[i + 1], d), []).append(c)
    out = {}
    for (pid, d), cells in by.items():
        if len(cells) == 2:
            a, b = cells
            out[a * 4 + d] = nb(b, d)
            out[b * 4 + d] = nb(a, d)
    return out


def identify(obs):
    """Keep the candidate maps whose walls/portals agree with every side we can see; preload once one remains."""
    global map_name, map_cands, MAP_KNOWN, MODE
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
        pexit.update(portal_exits(dat["ptoks"]))
        MAP_KNOWN = True                  # every wall is known now: the flood fill may walk anywhere
        MODE = MODE_BY_MAP.get(map_name, MODE)
        HOT[:] = dat["hot"]
        FOOD_RAW[:] = [dat["food"]]      # parsed on our second turn: a newborn's first turn is the costly one
        if len(dat["dead"]) > 2:
            DEAD.update(map(int, dat["dead"][2:].split()))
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


def explore(start, occ, fa, inwin, pearls, ptime, ghost=()):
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
            s = c * 4 + d
            if s in kelp:
                continue
            if s in portals:
                n = pexit.get(s)               # (B3) known partner: the walk continues on the far side
                if n is None:
                    continue
            else:
                n = nb(c, d)
            if n in seen:
                continue
            seen.add(n)
            if n not in inwin:
                if n in ghost and depth + 1 < fa.get(n, INF):
                    continue                    # our own body beyond the window (e.g. through a portal)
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
    """Growth maps only: ONE starting dragon per team (ids alternate A,B,A,B in every ladder map, so id 0 / id 1
    are each team's first dragon - the long one on autarky and dilemma), plus children that inherited a long
    body from an emergency split. On war maps nobody is spared: numbers win."""
    if MODE != "growth" or not (CHAMPIONS or map_name in CHAMPION_MAPS) or first_round is None:
        return False
    if first_round <= 0:
        return ME <= 1
    # (Tried: also crowning heirs born in round 0 - Autarky's 14-long starter splits on its first turn. Worse:
    # 0-4 by elimination against v6.1; those heirs are better used as farmers.)
    return (first_len or 0) >= CHAMP_INHERIT


def beacon_key(info):
    return (info[2] // 4, info[1])        # longer first (in steps of 4), then fresher


def hear_beacons(rnd):
    """Keep the best of our own team's champion beacons (MAGIC-tagged); drop stale ones."""
    global champ_info
    if champ_info is not None and rnd - champ_info[1] > BEACON_TTL:
        champ_info = None
    for v in ct.get_sonar_messages():
        if v >> 44 != MAGIC:
            continue
        x, y, r, l = (v >> 36) & 0xFF, (v >> 28) & 0xFF, (v >> 16) & 0xFFF, v & 0xFFFF
        if x >= W or y >= H or rnd - r > BEACON_TTL:
            continue
        cand = (y * W + x, r, l)
        if champ_info is None or beacon_key(cand) > beacon_key(champ_info):
            champ_info = cand


def send_beacon(info):
    cell, r, l = info
    v = (MAGIC << 44) | ((cell % W) << 36) | ((cell // W) << 28) | ((r & 0xFFF) << 16) | min(l, 0xFFFF)
    for d in unswbc.Direction.get_direction_list():
        ct.send_sonar(d, v)


rdv = None          # (cell, walking distance of every tile to it): our feeding rendezvous; False = unavailable


def load_rdv():
    """Our team's rendezvous and its distance field, precomputed offline (gen_mapdb): a Python BFS here would
    cost ~20M judge points per 32x32 map, the lookup costs nothing. Loaded once, when feeding is near."""
    global rdv
    rdv = False
    if not map_name or map_name == "?":
        return
    import os
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mapdb", map_name + ".txt")
    r, dl = -1, None
    try:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("R" + MY_TEAM + " "):
                    r = int(line[3:])
                elif line.startswith("D" + MY_TEAM + " "):
                    dl = list(map(int, line[3:].split()))
    except OSError:
        return
    if r >= 0 and dl is not None and len(dl) == W * H and kelp:
        rdv = (r, dl)                      # open maps (no kelp: Big Empty) need no rendezvous - the champion roams


def try_split(head, occ, my_tail, my_order, heads):
    L = ct.length
    until = SPLIT_UNTIL if MODE == "war" else (min(G_SPLIT_UNTIL, FEED_STOP_SPLIT) if FEED else G_SPLIT_UNTIL)
    if is_champion():
        return False                          # the champion grows; everyone else multiplies
    if game.round_num > until or L < SPLIT_MIN_LEN or my_tail is None:
        return False
    if ct.unit_count >= min(game.unit_limit - RESERVE, TEAM_CAP):
        return False
    child = SPLIT_CHILD
    if not ct.can_split(child):
        return False
    for eh in heads:                      # we stand still this turn: nobody may reach us
        if tdist(eh, head) <= SPLIT_SAFE_DIST:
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
    global first_round, first_len, champ_info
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
    if SCHED and map_name in SCHED_MAPS:
        for c in win:                      # exact next-spawn round of every tile in view
            t = ptime[c]
            if t > 0:
                r = rnd + t
                if sched_at.get(c) != r:
                    sched_at[c] = r
                    sched.setdefault(r, set()).add(c)
        for r in [r for r in sched if r < rnd]:
            del sched[r]

    border = {win[i] for i in range(49) if i // 7 in (0, 6) or i % 7 in (0, 6)}
    if not path or path[-1] != head:       # a split turn does not move us: no duplicate entry
        path.append(head)
    fa, my_tail, my_order = free_after(occ, border)
    heads = enemy_heads(occ)
    visits[head] = (vis_get(head, game.round_num) + 1.0, game.round_num)

    if FOOD_RAW and not FOOD and rnd > first_round and len(FOOD_RAW[0]) > 2:
        FOOD[:] = map(int, FOOD_RAW[0][2:].split())
    L = ct.length
    # Our body is exactly the last L head positions. Parts of it can be out of view - since dragons walk through
    # portals (B3), the tail may trail on the far side. Those cells are occupied: 110 "believed safe" self-hits
    # on Portals before this.
    ghost = set()
    if len(path) >= L:
        for k, cell in enumerate(list(path)[-L:]):
            if cell not in inwin:
                ghost.add(cell)
                if cell not in fa:
                    fa[cell] = k + 2
    go_rdv = None                          # distance field to walk down (champion from FEED_GATHER, feeders later)
    chase = None                           # open maps: a feeder walks straight at the champion's beacon
    if FEED and MODE == "growth":
        hear_beacons(rnd)
        me_champ = L >= BEACON_MIN_L and (champ_info is None or L >= champ_info[2]
                                          or tdist(champ_info[0], head) <= 2)
        if me_champ:
            champ_info = (head, rnd, L)
        if champ_info is not None:
            send_beacon(champ_info)            # the champion announces itself; everyone relays
        if rnd >= FEED_GATHER and rdv is None and rnd > first_round:   # not on a newborn's first turn
            load_rdv()
        feeder = rnd >= FEED_FROM and not me_champ and champ_info is not None and champ_info[2] > L and             ct.unit_count > FEED_KEEP
        if feeder:
            die = False
            for c, o in occ.items():           # the champion's head is close: die here, as pearls for it
                if o[3] and o[0] == MY_TEAM and o[1] != ME and tdist(c, head) <= FEED_DIST:
                    if tdist(c, champ_info[0]) <= 3 or sum(1 for v in occ.values() if v[1] == o[1]) >= 6:
                        die = True
                        break
            # arrived at the rendezvous ring while the champion waits there: die on the ring, do not crowd it
            # (50 feeders pushing into its radius boxed it in: 55-100 body crashes, champion forced to split)
            if not die and rdv and 0 <= rdv[1][champ_info[0]] <= FEED_RADIUS + 3 and \
                    0 <= rdv[1][head] <= FEED_RADIUS + FEED_RING:
                die = True
            if die:
                ct.do_split(1)                 # illegal on purpose: the engine kills us where we stand
                diag("F", L, "-", 0, False, 0)
                return
        if rdv and (feeder or (rnd >= FEED_GATHER and (me_champ or is_champion()))):
            go_rdv = rdv[1]
        elif feeder:
            chase = champ_info[0]              # no rendezvous (open map): walk straight at its last beacon
    if try_split(head, occ, my_tail, my_order, heads):
        diag("V", L, "-", 0, False, 0)
        return

    target = None
    if mem_pearls and not pearls:
        target = min(mem_pearls, key=lambda c: tdist(head, c))
    sched_target = None                    # no pearl in sight or memory: a known tile about to spawn
    if SCHED and map_name in SCHED_MAPS and not pearls and target is None:
        best_v = 0.0
        for r in range(rnd + 1, rnd + SCHED_HORIZON + 1):
            for c in sched.get(r, ()):
                if c in inwin or sched_at.get(c) != r:
                    continue
                dd = tdist(head, c)
                if dd > SCHED_HORIZON:
                    continue
                v = 1.0 / (1 + (dd if dd > r - rnd else r - rnd))
                if v > best_v:
                    sched_target, best_v = c, v
    food_walk = bool(FOOD) and not pearls and target is None and sched_target is None
    hot_target = None                      # (B2) unknown map only: head straight for the hot spawn tiles
    if HOT and not FOOD and not pearls and target is None:
        hot_target = max(HOT, key=lambda cr: cr[1] / (1.0 + tdist(head, cr[0])))[0]

    cur = FACING[ct.get_dir().value]
    best, best_s = None, -INF
    safe_found = False                     # a move that is neither fatal, trapped nor a blind portal
    nonfatal = 0
    info = {}                              # d -> (kind: False move / True portal / "A" attack, area, need)
    small = L <= ATTACK_MAX_L              # expendable: trades itself for an enemy head ...
    units = ct.unit_count
    fearless = small and units >= ATTACK_MIN_UNITS          # ... when we have dragons to spare
    big_ok = small and units >= ATTACK_MIN_UNITS_BIG        # ... or the enemy is long
    enemy_len = {}                         # enemy dragon id -> segments we can see (a lower bound on its length)
    for o in occ.values():
        if o[0] != MY_TEAM:
            enemy_len[o[1]] = enemy_len.get(o[1], 0) + 1
    hunt = []                              # (enemy head, bonus) a short dragon closes in on
    if big_ok:
        for eh in heads:
            if tdist(head, eh) <= 4:
                big = enemy_len.get(occ[eh][1], 1) >= HUNT_BIG_LEN
                if big or fearless:
                    hunt.append((eh, W_HUNT_BIG if big else W_HUNT))
    for d in range(4):
        side = head * 4 + d
        if side in kelp:
            continue                       # certain death
        blind = False
        if side in portals:
            dest = pexit.get(side)
            if dest is not None:           # (B3) known partner: an ordinary step onto its far side
                blind = dest not in inwin  # vision does not reach through a portal: the landing may be occupied
        else:
            dest = nb(head, d)
        if dest is None:
            s = -5000.0                    # unknown landing: only if nothing else survives
            nonfatal += 1
            info[d] = (True, -1, 0)
        elif dest in ghost:
            continue                       # our own body on the far side of a portal: certain death
        elif dest in occ:
            o = occ[dest]
            if not (o[3] and o[0] != MY_TEAM and
                    (fearless or (big_ok and enemy_len.get(o[1], 1) >= HUNT_BIG_LEN))):
                continue                   # body, head or our own tail: certain death
            # head-on: both die whatever the lengths - a short dragon's best trade, better still on a long enemy
            s = W_ATTACK + W_ATTACK_LEN * max(0, enemy_len.get(o[1], 1) - L)
            info[d] = ("A", -2, 0)
        else:
            nonfatal += 1
            area, dp, df = explore(dest, occ, fa, inwin, pearls, ptime, ghost)
            need = min(L + 1, AREA_CAP)    # the flood fill stops at AREA_CAP, so cap the demand too
            if area >= need and not blind:
                safe_found = True
            info[d] = (False, area, need)
            s = -W_PORTAL_BLIND if blind else 0.0
            thr1 = 0
            for dd in range(4):
                if dest * 4 + dd in kelp:
                    continue
                o = occ.get(nb(dest, dd))
                if o and o[3] and o[0] != MY_TEAM:
                    thr1 += 1
            if fearless or (big_ok and hunt):
                s -= W_HEADON_SMALL * thr1
                hb = 0.0
                for eh, bonus in hunt:
                    if tdist(dest, eh) < tdist(head, eh) and bonus > hb:
                        hb = bonus
                s += hb
            else:
                s -= W_HEADON * thr1
                w2 = W_HEAD2_LONG if (W_HEAD2_LONG is not None and L >= HEAD2_LONG_FROM) else W_HEAD2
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
            if dest in DEAD and head not in DEAD:   # walking into a dead end: no way back out
                s -= W_DEADEND_SMALL if L < SPLIT_MIN_LEN else W_DEADEND
            if sched_target is not None and tdist(dest, sched_target) < tdist(head, sched_target):
                s += W_SCHED
            if food_walk:
                fh, fd = FOOD[head], FOOD[dest]
                if 0 <= fd < fh:
                    s += W_FOOD
            if hot_target is not None and tdist(dest, hot_target) < tdist(head, hot_target):
                s += W_HOT
            if go_rdv is not None:             # walk to the rendezvous, then stay near it
                dh, dd = go_rdv[head], go_rdv[dest]
                if dh > FEED_RADIUS:
                    if 0 <= dd < dh:
                        s += W_RDV
                elif dd < 0 or dd > FEED_RADIUS:
                    s -= 0.5 * W_RDV
            elif chase is not None and tdist(dest, chase) < tdist(head, chase):
                s += W_RDV
            s -= W_VISIT * vis_get(dest, game.round_num)
            if d == cur:
                s += 2.0
        if s > best_s:
            best, best_s = d, s

    if SPRINT_ATTACK and big_ok and L >= 3 and heads:
        sp = sprint_attack(head, occ, ghost, heads, enemy_len, L, fearless)
        if sp is not None and sp[0] > best_s:
            dl = unswbc.Direction.get_direction_list()
            ct.make_moves([dl[sp[1]], dl[sp[2]]])
            diag("S", L, LETTERS[sp[1]] + LETTERS[sp[2]], nonfatal, safe_found, -2)
            return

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
        kind, area, need = info[best]
        act = "A" if kind == "A" else ("P" if kind else ("T" if area < need else "M"))
    ct.make_move(unswbc.Direction.get_direction_list()[best])
    diag(act, L, LETTERS[best], nonfatal, safe_found, info.get(best, (False, -1, 0))[1])
    if DEBUG:
        ct.set_indicator_string(f"{LETTERS[best]} {best_s:.0f} L{L}")


def sprint_attack(head, occ, ghost, heads, enemy_len, L, fearless):
    """(score, d1, d2) of the best two-step sprint ending in an enemy head, or None. Step 1 must land on a free,
    ordinary tile (no kelp, no portal, nobody - not even our own body); step 2 goes into the head."""
    best = None
    for eh in heads:
        if tdist(eh, head) != 2:
            continue
        el = enemy_len.get(occ[eh][1], 1)
        if el < HUNT_BIG_LEN and (MODE != "war" or not fearless):
            continue
        for d1 in range(4):
            s1 = head * 4 + d1
            if s1 in kelp or s1 in portals:
                continue
            mid = nb(head, d1)
            if mid in occ or mid in ghost:
                continue
            for d2 in range(4):
                s2 = mid * 4 + d2
                if s2 in kelp or s2 in portals or nb(mid, d2) != eh:
                    continue
                sc = W_ATTACK + W_ATTACK_LEN * max(0, el - L) - W_SPRINT_COST
                if best is None or sc > best[0]:
                    best = (sc, d1, d2)
    return best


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
    global ct, game, W, H, ME, MY_TEAM, MODE
    ct, game = unswbc.init()
    W, H = game.width, game.height
    ME = ct.get_id()
    MY_TEAM = ct.get_team().value
    MODE = MODE_BY_SIZE.get((W, H), MODE_DEFAULT)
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
