"""Mechanism probe: run a local match through the real engine and record per-round state for BOTH teams.

It wraps the callbacks the toolkit hands to the wasm engine (non-invasive: bots and engine untouched):
  * bot_spawn  -> each dragon's init block (ID, TEAM)
  * bot_reply  -> the exact round block each dragon receives (ROUND, LENGTH, ...) - recorded, then passed through
  * on_death   -> deaths with reasons
From that it derives, per team and round: living dragons, total length, longest dragon, pearls eaten,
length spent on sprints, splits. Output: a JSON summary (+ optional per-round series).

Run with the toolkit's interpreter:
  ~/AppData/Roaming/uv/tools/unswbc/Scripts/python.exe probe.py MAP BOT_A BOT_B [--seed S] [--series out.json]
"""
import argparse
import collections
import json
import os
import sys

import unswbc.engine as E
from unswbc import cli

REC = {}


class Recorder:
    def __init__(self):
        self.team = {}                       # dragon id -> "A"/"B"
        self.last_len = {}                   # dragon id -> length at its previous turn
        self.last_round = {}
        self.rounds = collections.defaultdict(lambda: {"A": [], "B": []})   # round -> team -> [lengths]
        self.eaten = collections.Counter()   # team -> pearls eaten (length +1 steps between turns)
        self.shed = collections.Counter()    # team -> length lost by living dragons (sprints/splits)
        self.splits = collections.Counter()
        self.deaths = collections.defaultdict(collections.Counter)
        self.death_len = collections.Counter()   # team -> total length that died
        self.pending_split = {}              # parent id -> child length (from its SPLIT reply)
        self.diag = collections.defaultdict(list)   # dragon id -> recent DIAG records (bot built with DIAG)
        self.acts = collections.defaultdict(collections.Counter)   # team -> act code -> turns
        self.cause = collections.defaultdict(collections.Counter)  # team -> forensic death class
        self.cause_len = collections.defaultdict(collections.Counter)
        self.headon = collections.defaultdict(list)  # round -> [(team, id)] of head-on deaths
        self.exceptions = collections.Counter()
        self.trigger = collections.defaultdict(collections.Counter)  # team -> "act Lbucket nfK areabucket"
        self.block = collections.defaultdict(collections.Counter)    # team -> what blocks cornered dragons
        # --- lifecycle (per dragon) ---
        self.origin = {}          # id -> "start" / "child-V" / "child-E" / "child-?"
        self.birth = {}           # id -> first round it took a turn
        self.last_turn = {}       # id -> last round it took a turn
        self.maxlen = {}          # id -> longest it ever was
        self.eat_d = collections.Counter()
        self.dinfo = {}           # id -> (round, cause, length at death)
        self.pending_child = None # (parent id, split kind) set when a parent replies SPLIT
        self.eat_len = collections.defaultdict(collections.Counter)    # team -> length bucket -> pearls
        self.turn_len = collections.defaultdict(collections.Counter)   # team -> length bucket -> dragon-turns
        self.restarts = collections.Counter()

    def spawn(self, did, init):
        for line in init.decode(errors="replace").splitlines():
            if line.startswith("TEAM"):
                self.team[did] = line.split()[1]
        if did in self.origin:                       # same id again = the process was restarted
            self.restarts[self.team.get(did, "?")] += 1
        elif self.pending_child is not None:
            self.origin[did] = "child-" + self.pending_child[1]
            self.pending_child = None
        else:
            self.origin[did] = "start"

    def turn(self, did, inp):
        rnd = length = None
        for line in inp.decode(errors="replace").splitlines()[:4]:
            if line.startswith("ROUND"):
                rnd = int(line.split()[1])
            elif line.startswith("LENGTH"):
                length = int(line.split()[1])
        t = self.team.get(did, "?")
        if rnd is None or length is None or t == "?":
            return
        self.rounds[rnd][t].append(length)
        self.birth.setdefault(did, rnd)
        self.last_turn[did] = rnd
        self.maxlen[did] = max(self.maxlen.get(did, 0), length)
        lb = "2-3" if length <= 3 else "4-7" if length <= 7 else "8-15" if length <= 15 else "16-31" if length <= 31 else "32+"
        self.turn_len[t][lb] += 1
        prev = self.last_len.get(did)
        if prev is not None:
            delta = length - prev
            child = self.pending_split.pop(did, 0)
            delta += child                     # a split moves length to the child, it is not lost
            if delta > 0:
                self.eaten[t] += delta
                self.eat_d[did] += delta
                self.eat_len[t][lb] += delta
            elif delta < 0:
                self.shed[t] += -delta
        self.last_len[did] = length
        self.last_round[did] = rnd

    def reply(self, did, out):
        lines = out.decode(errors="replace").splitlines()
        # the bot prints SPLIT before this turn's DIAG record: read the records first, then the actions
        lines = [l for l in lines if l.startswith("LOG DIAG ")] + [l for l in lines if not l.startswith("LOG DIAG ")]
        for line in lines:
            if line.startswith("LOG DIAG "):
                p = line.split()
                try:
                    rec = {"round": int(p[2]), "act": p[3], "L": int(p[4][1:]), "d": p[5][1:],
                           "nf": int(p[6][2:]), "sf": int(p[7][2:]), "a": int(p[8][1:])}
                except (IndexError, ValueError):
                    continue
                hist = self.diag[did]
                hist.append(rec)
                if len(hist) > 3:
                    del hist[0]
                t0 = self.team.get(did, "?")
                self.acts[t0][rec["act"]] += 1
                if rec["act"] in ("E", "L") and len(p) > 9 and p[9].startswith("b"):
                    for ch in p[9][1:]:
                        self.block[t0][ch] += 1
                if rec["act"] in ("E", "L"):
                    lb = "L<=3" if rec["L"] <= 3 else "L4-6" if rec["L"] <= 6 else "L7-12" if rec["L"] <= 12 else "L13+"
                    ab = ("a-" if rec["a"] < 0 else "a0-3" if rec["a"] <= 3 else "a4-8" if rec["a"] <= 8
                          else "a9-20" if rec["a"] <= 20 else "a21+")
                    self.trigger[t0][f"{rec['act']} {lb} nf{rec['nf']} {ab}"] += 1
                continue
            if line.startswith("LOG fallback"):
                self.exceptions[line[13:90]] += 1
                continue
            if line.startswith("SPLIT"):
                try:
                    self.pending_split[did] = int(line.split()[1])
                    self.splits[self.team.get(did, "?")] += 1
                    hist = self.diag.get(did) or []
                    kind = hist[-1]["act"] if hist and hist[-1]["act"] in ("E", "V") else "?"
                    self.pending_child = (did, kind)
                except (IndexError, ValueError):
                    pass

    def death(self, did, rnd, reason):
        t = self.team.get(did, "?")
        L = self.last_len.get(did, 0)
        self.deaths[t][reason] += 1
        self.death_len[t] += L
        hist = self.diag.get(did) or []
        last = hist[-1] if hist else None
        prev = hist[-2] if len(hist) > 1 else None
        if reason == "H":
            self.headon[rnd].append((t, did))
            if last and last["round"] == rnd and last["act"] == "L":
                cls = "headon: we rammed (last resort)"
            else:
                cls = "headon: rammed by another dragon"
        elif reason in ("W", "S", "O"):
            if last is None or last["round"] != rnd:
                cls = f"{reason}: no decision record this turn"
            elif last["act"] == "L":
                if prev and prev["act"] == "E":
                    cls = "cornered: emergency-split parent left behind"
                elif last["L"] < 4:
                    cls = "cornered: too short to split"
                else:
                    cls = "cornered: could not split"
            elif last["act"] == "P":
                cls = "portal gamble"
            elif last["act"] in ("M", "T"):
                cls = f"BUG: move believed safe ({last['act']}) -> {reason}"
            elif last["act"] == "X":
                cls = "exception fallback"
            else:
                cls = f"{reason}: act {last['act']}"
        else:
            cls = f"other reason {reason}"
        self.cause[t][cls] += 1
        self.cause_len[t][cls] += L
        self.dinfo[did] = (rnd, cls, L)

    def summary(self, result):
        last = max(self.rounds) if self.rounds else 0
        out = {"rounds": result.rounds, "winner": result.winner, "end_reason": result.end_reason,
               "engine_final": {"a_dragons": result.a_dragons, "b_dragons": result.b_dragons,
                                "a_length": result.a_length, "b_length": result.b_length}}
        for t in ("A", "B"):
            fin = self.rounds[last][t] if last else []
            peak_n = max((len(v[t]) for v in self.rounds.values()), default=0)
            peak_max = max((max(v[t]) for v in self.rounds.values() if v[t]), default=0)
            out[t] = {"final_dragons": len(fin), "final_total": sum(fin), "final_max": max(fin, default=0),
                      "peak_dragons": peak_n, "peak_longest": peak_max, "eaten": self.eaten[t],
                      "shed": self.shed[t], "splits": self.splits[t], "died_length": self.death_len[t],
                      "deaths": dict(self.deaths[t]), "acts": dict(self.acts[t]),
                      "cause": dict(self.cause[t]), "cause_len": dict(self.cause_len[t]),
                      "trigger": dict(self.trigger[t]), "block": dict(self.block[t])}
        for t in ("A", "B"):
            recs = []
            for did, tt in self.team.items():
                if tt != t or did not in self.birth:
                    continue
                d = self.dinfo.get(did)
                end = d[0] if d else self.last_turn.get(did, last)
                recs.append({"id": did, "origin": self.origin.get(did, "?"), "birth": self.birth[did],
                             "life": end - self.birth[did], "max": self.maxlen.get(did, 0),
                             "eaten": self.eat_d.get(did, 0), "death": d[1] if d else "survived",
                             "len_at_death": d[2] if d else None})
            out[t]["dragons"] = recs
            out[t]["eat_by_len"] = dict(self.eat_len[t])
            out[t]["turns_by_len"] = dict(self.turn_len[t])
            out[t]["restarts"] = self.restarts[t]
        friendly = sum(1 for v in self.headon.values() for tt in ("A", "B")
                       if sum(1 for x in v if x[0] == tt) >= 2)
        out["friendly_headon_rounds"] = friendly
        out["exceptions"] = dict(self.exceptions.most_common(5))
        return out

    def series(self):
        return {r: {t: [len(v[t]), sum(v[t]), max(v[t], default=0)] for t in ("A", "B")}
                for r, v in sorted(self.rounds.items())}


def install():
    orig = E.EngineModule.run

    def run(self, map_bytes, bot_reply, on_death=None, bot_spawn=None, on_notice=None,
            debug=E.DEBUG_ALL, seed=0):
        rec = REC["rec"] = Recorder()

        def br(did, inp):
            rec.turn(did, inp)
            out = bot_reply(did, inp)
            rec.reply(did, out)
            return out

        def bs(did, init):
            rec.spawn(did, init)
            if bot_spawn:
                bot_spawn(did, init)

        def od(did, rnd, reason):
            rec.death(did, rnd, reason)
            if on_death:
                on_death(did, rnd, reason)

        res = orig(self, map_bytes, br, od, bs, lambda line: None, debug, seed)
        REC["result"] = res
        return res

    E.EngineModule.run = run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("map")
    ap.add_argument("bot_a")
    ap.add_argument("bot_b")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--series", default=None)
    args = ap.parse_args()
    install()
    import io
    buf = io.StringIO()
    old_out, old_err = sys.stdout, sys.stderr
    sys.stdout = sys.stderr = buf
    code = None
    try:
        code = cli.main(["run", args.map, args.bot_a, args.bot_b, "--seed", str(args.seed), "--no-replay"])
    except BaseException as exc:          # surface the CLI's own failure instead of hiding it
        buf.write(f"\nEXC {exc!r}")
    finally:
        sys.stdout, sys.stderr = old_out, old_err
    rec, res = REC.get("rec"), REC.get("result")
    if rec is None or res is None:
        print(json.dumps({"error": f"no match recorded (cli code {code}): {buf.getvalue()[-400:]}"}))
        return
    print(json.dumps(rec.summary(res)))
    if args.series:
        with open(args.series, "w", encoding="utf-8") as fh:
            json.dump(rec.series(), fh)


if __name__ == "__main__":
    main()
