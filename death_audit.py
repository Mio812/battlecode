"""Audit of every death in real games, ours next to the opponents' in the same games: per map and phase, deaths and
length lost by cause, split into
  deliberate   'no valid action' (our feeding suicide) or the engine's suicide action
  trapped      no free neighbour at that moment (the mistake, if any, was earlier)
  avoidable    a free neighbour existed (not kelp, not a body) - the dragon chose a fatal move: a bug or a gamble
               (head-on deaths with a free neighbour are listed apart: they may be deliberate trades)
plus newborns (died on their first turn) and the side's longest dragon.

  python death_audit.py [--team=Z-A] [--maps=Devil,Portals] DIR [DIR ...]
"""
import collections
import multiprocessing as mp
import sys

from mapdata_build import DX, DY, decode_text, portal_exit
from replay_state import events, turns
from top_econ import jobs_for

PH = ((0, 99, "0-99"), (100, 299, "100-299"), (300, 499, "300+"))


def one(job):
    path, meta, want = job
    us = next((s for s in "AB" if meta.get("team" + s) == want or
               (want == "Z-A" and meta.get("team" + s + "Id") == 939)), None)
    if us is None:
        return None
    try:
        mt, _, _, _ = events(path)
        md = decode_text(mt)
        W, H = md["W"], md["H"]
        out = {"us": collections.Counter(), "them": collections.Counter()}
        length, team = {}, {}
        for t in turns(path, render_text=True):
            team[t.did] = t.team
            length[t.did] = t.length
            if t.outcome == "alive":
                continue
            who = "us" if t.team == us else "them"
            ph = next(p for a, b, p in PH if a <= t.round <= b)
            cause = t.outcome
            if cause in ("no valid action",) or t.action == "suicide":
                kind = "deliberate"
            else:
                lines = t.text.split("\n")
                i = next(k for k, l in enumerate(lines) if l.startswith("DRAGON_BODIES"))
                n = int(lines[i].split()[1])
                occ = set()
                for b in lines[i + 1:i + 1 + n]:
                    tm, did, x, y, dd, h = b.split()
                    occ.add(int(y) * W + int(x))
                free = 0
                for k in range(4):
                    if (t.head, k) in md["kelp"]:
                        continue
                    if (t.head, k) in md["portal"]:
                        nx = portal_exit(md, t.head, k)
                    else:
                        x, y = t.head % W, t.head // W
                        nx = ((y + DY[k]) % H) * W + (x + DX[k]) % W
                    if nx is not None and nx not in occ:
                        free += 1
                kind = "trapped" if free == 0 else ("head-on w/ free" if cause == "head-on" else "avoidable")
            longest = t.length >= max((L for d, L in length.items() if team[d] == t.team and d != t.did), default=0)
            out[who][(ph, kind, cause)] += 1
            out[who][(ph, kind, cause, "len")] += t.length
            if t.proc_turn == 0 and t.born_round > 0:
                out[who][(ph, "newborn")] += 1
                out[who][(ph, "newborn", "len")] += t.length
            if longest and t.length >= 8:
                out[who][(ph, "longest>=8", kind)] += 1
                out[who][(ph, "longest>=8", kind, "len")] += t.length
        return meta.get("map"), out
    except Exception:
        return None


def main():
    args = sys.argv[1:]
    want = next((a[7:] for a in args if a.startswith("--team=")), "Z-A")
    maps = next((a[7:].split(",") for a in args if a.startswith("--maps=")), None)
    dirs = [a for a in args if not a.startswith("--")]
    jobs = [(p, m, want) for d in dirs for p, m in jobs_for(d) if maps is None or m.get("map") in maps]
    with mp.Pool(14) as pool:
        res = [r for r in pool.map(one, jobs, chunksize=2) if r]
    agg = collections.defaultdict(lambda: {"us": collections.Counter(), "them": collections.Counter()})
    n = collections.Counter()
    for m, out in res:
        n[m] += 1
        n["ALL"] += 1
        for w in out:
            agg[m][w].update(out[w])
            agg["ALL"][w].update(out[w])
    for m in sorted(agg, key=lambda k: (k != "ALL", k)):
        k = n[m]
        print(f"\n{m} ({k} games): per game, us | them  (count / length lost)")
        for a, b, ph in PH:
            rows = []
            for kind in ("deliberate", "trapped", "avoidable", "head-on w/ free"):
                cu = sum(v for kk, v in agg[m]["us"].items() if len(kk) == 3 and kk[0] == ph and kk[1] == kind)
                lu = sum(v for kk, v in agg[m]["us"].items() if len(kk) == 4 and kk[0] == ph and kk[1] == kind)
                ct = sum(v for kk, v in agg[m]["them"].items() if len(kk) == 3 and kk[0] == ph and kk[1] == kind)
                lt = sum(v for kk, v in agg[m]["them"].items() if len(kk) == 4 and kk[0] == ph and kk[1] == kind)
                rows.append(f"{kind} {cu / k:5.1f}/{lu / k:5.1f} | {ct / k:5.1f}/{lt / k:5.1f}")
            print(f"  {ph:8s} " + "   ".join(rows))
            av = collections.Counter({kk[2]: v for kk, v in agg[m]["us"].items()
                                      if len(kk) == 4 and kk[0] == ph and kk[1] == "avoidable"})
            avt = collections.Counter({kk[2]: v for kk, v in agg[m]["them"].items()
                                       if len(kk) == 4 and kk[0] == ph and kk[1] == "avoidable"})
            if av or avt:
                print(f"           avoidable length by cause, us: " + ", ".join(f"{c} {v / k:.1f}" for c, v in av.most_common())
                      + "  | them: " + ", ".join(f"{c} {v / k:.1f}" for c, v in avt.most_common()))
            nb_u = agg[m]["us"][(ph, "newborn")] / k
            nb_t = agg[m]["them"][(ph, "newborn")] / k
            lg = {w: ", ".join(f"{kind} {agg[m][w][(ph, 'longest>=8', kind)] / k:.2f}x/{agg[m][w][(ph, 'longest>=8', kind, 'len')] / k:.1f}"
                               for kind in ("deliberate", "trapped", "avoidable", "head-on w/ free")
                               if agg[m][w][(ph, 'longest>=8', kind)]) for w in ("us", "them")}
            print(f"           newborn deaths {nb_u:.1f} | {nb_t:.1f};  longest (>=8) died: us {lg['us'] or '-'}  | them {lg['them'] or '-'}")


if __name__ == "__main__":
    main()
