# Model v2 segment review: where it under- and over-projects

Walk-forward 2020–2026 (292 games, 91.5k player-stat predictions; each game projected only from data
before it). Part 1 = `research/segments.py` (position, prior tier, career games, PLL path, star career
stages; log `results/segments.log`). Part 2 = `research/segments2.py` (team, opponent, team-level games,
home/away, playoffs, season, week, career points, team changes, form, game script, projection-size
calibration, line calibration, persistent player misses; log `results/segments2.log`, tables `results/seg2_*.csv (regenerate with segments2.py)`).
Bias = projected − actual (negative = under-projected).

## Correction after a follow-up check (2026-12-08)
- **#1 debut bias is a bug, not calibration.** `_player_means` treats any player with no history as a
  midfielder, so debut D/LSM/SSDM/FO/G were projected ~1.1 pts (actual 0.0–0.2), while debut attackers were
  under (1.17 vs 1.73). Fix = use the player's real roster position; no new prior needed.
- **#2/#3 star bias is mostly selection.** "Stars" was defined with hindsight (final career ppg), which picks
  players who outperformed. Split by PRE-GAME points per game, A/M with 5+ games are calibrated:
  3.5+ ppg 3.42 actual vs 3.42 proj, 2.75–3.5 2.89 vs 2.81, 2–2.75 2.14 vs 2.15. Early-career players who
  looked like stars before the game: −4.7%. Changing the shrinkage would over-correct.
- Decomposition (2023–26, A/M points): roster-to-team scaling multiplies everyone by ~0.95, stars 0.94 —
  roughly uniform, not a star penalty.

## Real weaknesses (large, consistent, worth fixing) — original list, see correction above
| # | Segment | Bias | Cause |
|---|---|---|---|
| 1 | **Debut players (0 career games / 0 career pts), A/M** | points +55%, goals +47%, shots +45% | position prior (mean of all A/M) is far above what a first-game player produces; most debuts are depth call-ups |
| 2 | **Stars early in career** (first 10 / 11–25 games) | points −21% / −11%; P(3+ pts) 52% vs 66% actual | EB prior k pulls elite players toward the position mean; k is one value for everyone |
| 3 | **Elite stars, persistently** (Teat, Sowers, Dhane Smith, Nolting, Kavanaghs) | −11 to −30% points | same shrinkage; top-end players stay under even with 50+ games (Teat −0.68 later) |
| 4 | **FO wins, specialists** | P(≥8/10/12) under by 8–11 pts; 29% of FO men have \|t\|>2 (noise ≈5%) | win% shrinks toward 50% with 40-draw prior; elite FO men (Baptiste, Nardella, Stathakis, Withers) under every week; bigger miss when their team is favoured |
| 5 | **Saves** | +2.8% overall, **+5.8% away goalies (home ≈0)**, +8.9% in 2026, high lines (16+, 18+) over by 3 pts | SOG-faced term has no home/away split; 2026 save-rate drop not tracked |
| 6 | **Veterans 60+ career games** | points +10%, goals +10%; 250+ career pts +58% (n=13) | no aging decline |
| 7 | **Defensive GB** | +3% overall, +8–10% for players who changed teams, lowest-projected under / mid over | regression to mean slightly too weak at the extremes; GB role resets on a new team |
| 8 | **Playoffs** | A/M points +8%, saves +6% | lower-scoring playoff games not reflected |

## Mild / within noise (no fix needed or watch only)
- **By team**: A/M points bias within ±5% for every team; team × season cells swing ±0.3–0.5 with no team
  persistently off. OUT goals +8.5% and CHA +4% (over), CAN/ARC −4% (under) — small.
- **By opponent**: vs ARC +8% (ARC defence under-rated, 2023 especially), vs RED −6.5%.
- **Team game level**: ARC conceded 1.06 fewer than projected per game, OUT scored 0.77 fewer. Team-seasons
  that missed expected win% by 20+ pts (e.g. OUT 2023, ARC 2023, WAT 2024, ATL 2025, WAT 2026) are mostly
  parity / roster-turnover years — the shot-share model is slow to catch a mid-season jump.
- **Win-probability calibration**: good (55–60% picks won 57%, 60–65% won 67%; slightly under-confident at the top).
- **Home/away** for skaters: no bias. **Game script** (fav/dog) for skater points: no bias.
- **Week of season**: no trend for points; GB over-projection grows late season (+5.6% week 8+).
- **Recent form**: hot shooters under on shots (−11%), cold ones over (+12–20%, n≈80) — the hl-10 EWM
  is a bit slow for shot volume; points form effect small.
- **Team change**: A/M games 6–15 on a new team under by 8% (role grows after the move), games 1–5 fine.
- **Persistent misses** for points/goals/GB: share with \|t\|>2 is 3–4%, at the noise level — apart from
  stars (under) and Guterding / Goodrich-type role changes (over), individual misses are mostly luck.
- **Line calibration** for points/goals/assists/GB/CT/2pt: within ±1.6 pts at every line. Shots and SOG
  mid lines under by 2–3 pts (distribution a little too narrow/low in the middle).

## Proposed fixes (in order of value)
1. Debut prior: separate prior for 0-game players (call-up level ≈ 0.7 pts A/M), and a faster blend once they play.
2. Volume-aware shrinkage: prior = position × prior-volume tier (or k scaled down for players far above the
   prior with consistent output), so stars keep separation — matches the "sample-size shrinkage only" rule.
3. FO: shrink win% toward the specialist pool mean (≈55%) with a smaller prior; tie draws share to game script.
4. Saves: home/away SOG split + faster save-rate level.
5. Aging term for 60+ games / 30+ age (bio DOB is in the warehouse).
6. Playoff scoring level multiplier; GB new-team reset.
Each would be kept only if the walk-forward backtest improves.
