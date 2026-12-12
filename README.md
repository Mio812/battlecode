# UNSW Battlecode 2026 — solo entry

Snake-like dragons on a wrap-around grid; each dragon is its own process (no shared memory, sonar only),
7×7 vision, 100M CPU points per dragon per turn (judge). Win by elimination, else longest dragon at round 500.
Docs: https://game.battlecode.au/docs · Key dates: Sprint 1 Oct · register by 9 Oct · Qualifier 10 Oct · Grand Final 17 Oct (UNSW).

## Layout
- `starter/` — toolkit's random-walk starter (baseline opponent)
- `v1/` — heuristic bot: safety filter, head-on avoidance, time-aware flood fill, pearl BFS + memory, gated splits
- `v2/` — v1 + **emergency split** (shed all but 2 segments when every move is fatal/trapped; the tail-end child backs out),
  **body tracking from the head's own path**, last-resort ramming of enemy heads, length-cap fix
- `harness.py` — paired-seed A/B: every map × both sides × fixed seeds; W/D/L, how games ended, own death causes
- `submit/v2.zip` — upload-ready v2
- `maps/` — 13 bundled maps (11×11 … 64×64, 1–6 dragons/team, several kelp mazes with sparse pearl tiles)

## Commands
```
unswbc run maps/arena.map v2 starter --seed 1           # one local match (+ replay in replays/)
unswbc run maps/default_small.map v2 v1 --sandbox -v     # judge-metered CPU points per turn
python harness.py v2 v1 --seeds 1 2 --jobs 12            # paired A/B across all maps
unswbc submit v2 -n v2 -d "emergency split + path body"  # needs: unswbc auth set bc_...
```

## Results so far (local, paired seeds)
| match | result |
|---|---|
| v1 vs starter | 44W 0D 8L (lost dilemma 0–4: long spawn in a dead-end corridor) |
| v2 vs starter | 52W 0D 0L, and 26–0 on a fresh seed |
| v2 vs v1 | 46W 0D 6L (score 0.885); weakest map: trauma 1–3 (all losses on length) |
| v2 CPU (sandbox) | p50 21.5M · p99 31.3M · max 40.3M points/turn of 100M · 21.6 MB of 48 MB |

## Mechanism findings (2026-09-26, from the game itself — no opponent replays)
Tools: `probe.py` hooks the engine's own callbacks (per-round lengths / dragon counts / pearls eaten / deaths for
both teams); `forensics.py` classifies every death of a DIAG build (`P={"DIAG": True}`) against the dragon's own
last decision record; `ladder.py` reads our team/battles via the toolkit's stored key.
1. **Economy** (map tile gaps): pearl supply per team per round is either abundant (devil 9.8, stronghold 7.0,
   trauma 6.7, dilemma 6.1, big_empty 5.5, autarky 5.2, schooltime 3.8, arena 2.9) or scarce (default 0.79,
   default_small 0.78, queen 1.04, trophy 1.21, Colosseum 1.61). A dragon eats ≤1 pearl/turn and an uneaten pearl
   blocks its tile → abundant maps are mouth-limited (more dragons = more length), scarce maps are contested.
2. **Win condition**: survivors at round 500 are ranked by the **single longest dragon** (probe: 39 dragons /
   total 137 lost to 11 dragons / total 44 because longest was 9 vs 11). Total length is only the 2nd tiebreak.
3. **Own-agent health (v2 logic)**: 0 believed-safe deaths, 0 exceptions (no logic bugs). ~90% of deaths =
   "cornered" (all moves fatal), mostly short dragons; blocked by own body/kelp and **our own teammates (24–29%
   of blocked sides) — enemies only 0.5–5%** → self-congestion. Emergency splits fire ~11× more than voluntary ones
   but are true traps (0–1 exits, area 0–3), i.e. a symptom, not the cause.
4. **Accepted fix A — spread out from teammates** (`W_ALLY 15`, `W_ALLYHEAD 300`, candidate `v3c`):
   head-to-head vs baseline **56W 0D 22L (0.718, ≈4.3 SE)**; mirror forensics: deaths −6%…−46% (seed-dependent),
   length kept +15…+26%. Rejected: B minimum room (≈ no effect). Refuted hypothesis: "long dragons are falsely
   trapped near unexplored space" (fix changed nothing).
5. **Open**: longest dragon stays ≈15–19 in every variant → set by the split rule (strategy stage, next).

## Next ideas (ranked)
1. **Map knowledge**: identify the bundled map from size + first views and preload its kelp/portals/spawn tiles;
   otherwise infer unseen kelp from the map's symmetry (x / y / xy). Kills most "walked into a dead end" deaths.
2. **Reduce churn**: own-dragon deaths are in the thousands per sweep — tune split thresholds / team cap with the harness.
3. **Length tiebreak**: a designated champion that stops splitting late; v2 loses only on length.
4. **Aggression**: short dragons trade head-on with long enemy dragons (both die, they drop ⌈L/2⌉ pearls).
5. Portals (currently avoided unless forced) and sonar coordination.
