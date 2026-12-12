"""Decode UNSW Battlecode .replay files (packed Cap'n Proto) and summarise the mechanics of a game.

Schema recovered from the official replay viewer (capnp-ts generated code in the VS Code extension):
  Replay{ptr0 map:Text, ptr1 botA, ptr2 botB, ptr3 events:List(Event), ptr4 result:GameResult; u32@0 formatVersion}
  Event{u16@0 which; ptr0 payload}: 0 roundStart{i32 round} 1 turnStart{i32 id} 2 pearlCountdown 3 tileChange
      4 dragonAction{i32 id; ptr0 action; ptr1 instructions; bit32 tle} 5 engineLog 6 dragonLog 7 indicator
      8 debugDraw 9 dragonUpdate{i32 id; u16@4 facing; ptr0 head; ptr1 tail}
      10 dragonSplit{i32 parent; i32@4 child; u16@8 team; u16@10 facing; ptr0 parentBody; ptr1 childBody}
      11 dragonDeath{i32 id; u16@4 reason}
  PlayerAction{u16@0 which: 0 move(ptr0 list) 1 split(i32@4) 2 suicide}
  GameResult{bit0 terminated; u16@2 endReason; u16@4 hasWinner; u16@6 winner; ptr0 teamA; ptr1 teamB}
  TeamStanding{i32@0 dragonCount; i32@4 longestDragon; i32@8 totalLength}
Enums: team A=0 B=1 · death 0 wall 1 self 2 other body 3 head-on 4 no valid action · end 0 eliminated 1 round limit
"""
import collections
import struct
import sys

DEATH = {0: "wall", 1: "self", 2: "other body", 3: "head-on", 4: "no valid action"}
END = {0: "eliminated", 1: "round limit"}


def unpack(data):
    out = bytearray()
    i, n = 0, len(data)
    while i < n:
        tag = data[i]
        i += 1
        word = bytearray(8)
        for b in range(8):
            if tag & (1 << b):
                word[b] = data[i]
                i += 1
        out += word
        if tag == 0x00:
            cnt = data[i]
            i += 1
            out += bytes(8 * cnt)
        elif tag == 0xFF:
            cnt = data[i]
            i += 1
            out += data[i:i + 8 * cnt]
            i += 8 * cnt
    return bytes(out)


class Msg:
    def __init__(self, raw):
        nseg = struct.unpack_from("<I", raw, 0)[0] + 1
        sizes = struct.unpack_from("<%dI" % nseg, raw, 4)
        off = 4 + 4 * nseg
        off += (8 - off % 8) % 8
        self.segs = []
        for s in sizes:
            self.segs.append(raw[off:off + 8 * s])
            off += 8 * s

    def word(self, seg, idx):
        return struct.unpack_from("<Q", self.segs[seg], idx * 8)[0]

    def resolve(self, seg, idx):
        """Follow (possibly far) pointer at word idx; return (seg, target_word_idx, pointer_word) or None."""
        p = self.word(seg, idx)
        if p == 0:
            return None
        kind = p & 3
        if kind == 2:                                 # far pointer
            double = (p >> 2) & 1
            pad = (p >> 3) & 0x1FFFFFFF
            tseg = p >> 32
            if not double:
                return self.resolve(tseg, pad)
            land = self.word(tseg, pad)
            tag = self.word(tseg, pad + 1)
            return (land >> 32, (land >> 3) & 0x1FFFFFFF, tag)
        offset = ((p >> 2) & 0x3FFFFFFF)
        if offset & 0x20000000:
            offset -= 0x40000000
        return (seg, idx + 1 + offset, p)

    def struct(self, seg, idx):
        r = self.resolve(seg, idx)
        if r is None:
            return None
        seg2, start, p = r
        dsize = (p >> 32) & 0xFFFF
        psize = (p >> 48) & 0xFFFF
        return Struct(self, seg2, start, dsize, psize)

    def list_ptr(self, seg, idx):
        r = self.resolve(seg, idx)
        if r is None:
            return None
        seg2, start, p = r
        esize = (p >> 32) & 7
        count = (p >> 35) & 0x1FFFFFFF
        return seg2, start, esize, count

    def text(self, seg, idx):
        lp = self.list_ptr(seg, idx)
        if lp is None:
            return ""
        seg2, start, _, count = lp
        return self.segs[seg2][start * 8:start * 8 + count].rstrip(b"\0").decode("utf-8", "replace")

    def struct_list(self, seg, idx):
        lp = self.list_ptr(seg, idx)
        if lp is None:
            return []
        seg2, start, esize, count = lp
        if esize != 7:
            return []
        tag = self.word(seg2, start)
        n = (tag >> 2) & 0x3FFFFFFF
        dsize = (tag >> 32) & 0xFFFF
        psize = (tag >> 48) & 0xFFFF
        step = dsize + psize
        return [Struct(self, seg2, start + 1 + k * step, dsize, psize) for k in range(n)]


class Struct:
    __slots__ = ("m", "seg", "start", "dsize", "psize")

    def __init__(self, m, seg, start, dsize, psize):
        self.m, self.seg, self.start, self.dsize, self.psize = m, seg, start, dsize, psize

    def _raw(self, off, n):
        if off + n > self.dsize * 8:
            return bytes(n)
        b = self.start * 8 + off
        return self.m.segs[self.seg][b:b + n]

    def u16(self, off):
        return struct.unpack("<H", self._raw(off, 2))[0]

    def i32(self, off):
        return struct.unpack("<i", self._raw(off, 4))[0]

    def u32(self, off):
        return struct.unpack("<I", self._raw(off, 4))[0]

    def bit(self, n):
        return bool(self._raw(n // 8, 1)[0] >> (n % 8) & 1)

    def ptr(self, k):
        return self.start + self.dsize + k if k < self.psize else None

    def child(self, k):
        p = self.ptr(k)
        return None if p is None else self.m.struct(self.seg, p)

    def text(self, k):
        p = self.ptr(k)
        return "" if p is None else self.m.text(self.seg, p)

    def slist(self, k):
        p = self.ptr(k)
        return [] if p is None else self.m.struct_list(self.seg, p)


def load(path):
    raw = open(path, "rb").read()
    if raw[:2] == b"\x1f\x8b":                      # ladder replays are served gzipped
        import gzip
        raw = gzip.decompress(raw)
    m = Msg(unpack(raw))
    root = m.struct(0, 0)
    return m, root


def summarise(path):
    m, root = load(path)
    map_text = root.text(0)
    events = root.slist(3)
    res = root.child(4)
    team = {}
    did = 0
    for line in map_text.splitlines():             # initial dragons: ids in file order
        p = line.split()
        if p and p[0] == "DRAGON":
            team[did] = "AB"[int(p[1])]
            did += 1
    rnd = 0
    alive_by_round = collections.defaultdict(lambda: collections.Counter())
    splits = collections.defaultdict(list)          # team -> [(round, parent_len_after, child_len)]
    deaths = collections.defaultdict(collections.Counter)
    death_rounds = collections.defaultdict(list)
    sprints = collections.Counter()
    tles = collections.Counter()
    actions = collections.Counter()
    for ev in events:
        which = ev.u16(0)
        pl = ev.child(0)
        if which == 0 and pl is not None:
            rnd = pl.i32(0)
        elif which == 1 and pl is not None:
            alive_by_round[rnd][team.get(pl.i32(0), "?")] += 1
        elif which == 10 and pl is not None:
            t = "AB"[pl.u16(8)] if pl.u16(8) in (0, 1) else "?"
            team[pl.i32(4)] = t
            pb = pl.slist(0)
            cb = pl.slist(1)
            splits[t].append((rnd, len(pb), len(cb)))
        elif which == 11 and pl is not None:
            t = team.get(pl.i32(0), "?")
            deaths[t][DEATH.get(pl.u16(4), pl.u16(4))] += 1
            death_rounds[t].append(rnd)
        elif which == 4 and pl is not None:
            t = team.get(pl.i32(0), "?")
            act = pl.child(0)
            if pl.bit(32):
                tles[t] += 1
            if act is not None:
                w = act.u16(0)
                actions[(t, {0: "move", 1: "split", 2: "suicide"}.get(w, w))] += 1
                if w == 0:
                    lp = act.m.list_ptr(act.seg, act.ptr(0)) if act.ptr(0) is not None else None
                    if lp and lp[3] > 1:
                        sprints[t] += 1
    out = {"rounds": rnd, "end": END.get(res.u16(2), res.u16(2)) if res else None,
           "winner": ("AB"[res.u16(6)] if res and res.u16(4) == 1 and res.u16(6) in (0, 1) else None),
           "bots": (root.text(1), root.text(2))}
    for k, t in ((0, "A"), (1, "B")):
        st = res.child(k) if res else None
        out[t] = {"final_dragons": st.i32(0) if st else None, "final_longest": st.i32(4) if st else None,
                  "final_total": st.i32(8) if st else None,
                  "peak_dragons": max((v[t] for v in alive_by_round.values()), default=0),
                  "splits": len(splits[t]), "split_child_sizes": collections.Counter(c for _, _, c in splits[t]).most_common(4),
                  "first_split_round": min((r for r, _, _ in splits[t]), default=None),
                  "deaths": dict(deaths[t]), "sprints": sprints[t], "timeouts": tles[t],
                  "dragons_at": {r: alive_by_round[r][t] for r in (50, 100, 200, 300, 400, 499) if r in alive_by_round}}
    return out


if __name__ == "__main__":
    import json
    for f in sys.argv[1:]:
        print(f)
        print(json.dumps(summarise(f), indent=1, default=str))
