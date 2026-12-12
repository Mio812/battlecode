"""Put our bot in a stronger team's shoes: feed it, turn by turn, the exact round blocks a ladder dragon received
(rebuilt by replay_state, verified 0 differences against the engine) and record what we would have done next to
what they did, with the situation (obsfeat). Where the two differ, grouped by situation, is their intent.

  python shadow.py BOT_DIR "TEAM NAME" [MAX_GAMES]   -> shadow/<bot>__<team>.jsonl  (one line per game)
Self-test: shadowing v4b on v4b's own games reproduces all 4,143 of its decisions.
"""
import io
import json
import multiprocessing as mp
import os
import re
import sys

from obsfeat import features, parse_block
from replay_state import game_info, turns


class Shadow:
    """Runs one copy of the bot per dragon, in-process: a fresh module namespace fed that dragon's input stream."""

    def __init__(self, bot_dir):
        self.dir = os.path.abspath(bot_dir)
        path = os.path.join(self.dir, "main.py")
        with open(path, encoding="utf-8") as fh:
            self.code = compile(fh.read(), path, "exec")
        for mod in ("helper", "params"):
            sys.modules.pop(mod, None)
        sys.path.insert(0, self.dir)

    def run(self, did, team, W, H, blocks):
        """Feed one dragon's whole life; return our output for every turn (list of raw text)."""
        stream = f"ID {did}\nTEAM {team}\nMAP {W} {H}\nUNIT_LIMIT 64\n" + "\n".join(blocks) + "\n"
        ns = {"__name__": "shadowbot", "__file__": os.path.join(self.dir, "main.py")}
        old_in, old_out = sys.stdin, sys.stdout
        sys.stdin, sys.stdout = io.StringIO(stream), io.StringIO()
        try:
            exec(self.code, ns)
            ns["main"]()
            out = sys.stdout.getvalue()
        finally:
            sys.stdin, sys.stdout = old_in, old_out
        return out.split("ENDTURN\n")[:len(blocks)]


def action_of(text):
    """Last MOVE/SPLIT wins (docs: each overwrites the previous action)."""
    act = None
    for line in text.splitlines():
        p = line.split()
        if not p:
            continue
        if p[0] == "MOVE" and len(p) > 1:
            act = ["move", p[1]]
        elif p[0] == "SPLIT" and len(p) > 1:
            act = ["split", int(p[1])]
    return act


def compact(f):
    d = f["dirs"]
    return {"r": f["round"], "L": f["L"], "u": f["units"], "fc": f["facing"], "pd": f["pearl_d"],
            "np": f["n_pearls"], "neh": f["n_eh"], "deh": f["d_eh"], "nah": f["n_ah"], "evl": f["enemy_vis_len"],
            "nas": f["n_ally_seg"], "nes": f["n_enemy_seg"],
            "w": "".join(x["what"] for x in d), "pe": [int(x["pearl"]) for x in d],
            "tp": [int(x["to_pearl"]) for x in d], "ar": [x["area"] for x in d],
            "ea": [x["eh_adj"] for x in d], "aa": [x["ah_adj"] for x in d], "de": [x["d_eh"] for x in d]}


def shadow_game(sh, path, side):
    info = game_info(path)
    W, H = info["W"], info["H"]
    by_dragon = {}
    for t in turns(path):
        if t.team == side:
            by_dragon.setdefault(t.did, []).append(t)
    recs = []
    for did, ts in by_dragon.items():
        ours = sh.run(did, side, W, H, [t.text for t in ts])
        for t, o in zip(ts, ours):
            f = features(parse_block(t.text, W, H), did, side)
            recs.append({"did": did, "their": [t.action, t.arg], "ours": action_of(o), "out": t.outcome,
                         "ate": t.ate, "born": [t.born_round, t.born_len], "tle": t.tle, "f": compact(f)})
    return info, recs


_SH = None


def _work(job):
    global _SH
    bot, path, side, gid, meta = job
    if _SH is None:
        _SH = Shadow(bot)
    try:
        info, recs = shadow_game(_SH, path, side)
    except Exception as exc:                          # a broken replay must not stop the batch
        return {"game": gid, "error": repr(exc)[:300]}
    return {"game": gid, "side": side, "meta": meta, "info": info, "turns": recs}


def main():
    bot, team = sys.argv[1], sys.argv[2]
    max_games = int(sys.argv[3]) if len(sys.argv) > 3 else 10 ** 6
    idx = json.load(open("top_replays/index.json", encoding="utf-8"))
    jobs = []
    for gid, r in sorted(idx.items()):
        for side in "AB":
            if r["team" + side] == team:
                jobs.append((bot, os.path.join("top_replays", gid + ".replay"), side, gid, r))
    jobs = jobs[:max_games]
    os.makedirs("shadow", exist_ok=True)
    safe = re.sub(r"[^A-Za-z0-9_-]+", "_", team) or "team"
    out_path = os.path.join("shadow", f"{os.path.basename(bot.rstrip('/'))}__{safe}.jsonl")
    done = set()
    if os.path.exists(out_path):
        for line in open(out_path, encoding="utf-8"):
            done.add(json.loads(line)["game"])
    jobs = [j for j in jobs if j[3] not in done]
    print(f"{team}: {len(jobs)} games to shadow -> {out_path}", flush=True)
    with mp.Pool(int(os.environ.get("SHADOW_JOBS", "12"))) as pool, open(out_path, "a", encoding="utf-8") as out:
        for res in pool.imap_unordered(_work, jobs):
            out.write(json.dumps(res, ensure_ascii=False) + "\n")
            out.flush()
            print(res["game"], res.get("info", {}).get("map"), len(res.get("turns", [])), res.get("error", ""),
                  flush=True)


if __name__ == "__main__":
    main()
