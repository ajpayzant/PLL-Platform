# PAR review, December 2026

Why faceoff specialists topped the PAR board, and the fix. Scripts in this folder rerun every number.

## Finding: faceoff wins were credited at their one-faceoff value, not their game value

| Check | Script | Result |
|---|---|---|
| Net points to the winner before the next faceoff | `values.py`, `faceoff_value.py` | 0.11-0.12 per faceoff (0.124 with team-season fixed effects): matches the old credit of 0.126 |
| Same thing rolled up to a game | `faceoff_value.py` | margin per net faceoff win 0.015 (se 0.03) |
| Team level: game and season | session checks | 0.009-0.027 per net win per game; 0.041 per net win at the season level |
| Pre-game PAR by position group vs margin | `predict.py` | FO coefficient 0.45x the average: faceoff PAR predicted results at under half face value |
| Weight sweep, out of sample | `fo_sweep.py` | game corr 0.176 (0.5) -> 0.204 (0.25) -> 0.205 (0.15); 2nd-half corr 0.212 -> 0.262 -> 0.274 |
| Bootstrap, 2,000 resamples | `fo_robust.py` | 0.35 / 0.25 / 0.15 / 0.10 beat 0.5 in 94 / 89 / 80 / 75% of resamples; no clear winner among them |
| Season by season | `fo_robust.py` | lower weight wins big in 2023, ties 2021, 2022, 2024, 2026, loses 2025 |
| Main faceoff man absent (65 games) | `fo_robust.py` | -6.6 net faceoff wins/game and -1.0 goal/game margin (90%: -2.2 to +0.2); 0.5 predicts -0.82, 0.25 -0.41, 0.15 -0.25 |

The single-faceoff value is real, but the opponent gets the ball back soon, so a faceoff edge is worth far less
over a game. The absence test argues against going very low (it also includes the backup playing worse in other
ways, so it overstates pure faceoff value). **Decision: FO_W 0.25** (about 0.063 points per net win). It is the
least certain constant in PAR.

2026 board effect: McMeekin #1 -> #4, Ierlan #2 -> #7, Sisselberger #4 -> #28, Stathakis #5 -> #30;
faceoff men in the top 25 drop from 5 to 2.

## Checked and kept

- **Replacement level** (20th percentile of regulars, every position): measured fill-ins are too few (26 FO games,
  45 goalie games) and too volatile to replace it (`replacement.py`).
- **Ground balls, caused turnovers, assists, shot value**: in line with the possession-value measurements.

## Position by position (`events.py`, `candidates2.py`, `absences.py`, `team_defense*.py`, `ssdm_*.py`)

| Position | Verdict |
|---|---|
| A | fair; repeats best; 2-pt shot pricing changes nothing |
| M | fair but noisiest (year to year 0.13) |
| SSDM | under-rated: a missing regular costs ~1.36 goals of margin (like an attackman) every season, PAR ~1/3 of A |
| LSM, D | roughly fair (within noise) |
| G | fair to slightly under (absence ~0.7 goals); save rate barely repeats |

Changed: **SSDM offence shrinkage** from split-half reliability (k shoot 15.4, assist 8.3; was 15.8 / 24.2).
SSDM points repeat at r 0.49 within a season and 0.48 year to year; the variance-based k treated two-way SSDMs'
offence as noise. Neutral out of sample (game corr 0.204 -> 0.202, second-half 0.262 -> 0.261, SSDM split-half
reliability 0.50 -> 0.51); 2026 Currier #11 -> #3, Tevlin #34 -> #25. Applying split-half k to EVERY cell broke
the second-half test (0.262 -> 0.063), so only these two cells changed.

Tested, not adopted (neutral or worse out of sample): halving caused-turnover credit, transition premium 0.04 ->
0.007, pace adjustment, 2-pt shot pricing, goalie GB after own save, measured-absence replacement levels
(too noisy), a team shot-prevention share for SSDM/LSM/D (+0.012 game corr, better in 75% of resamples, loses
two of six seasons; revisit with 2027 data). Ground balls right after a turnover are the losing team recovering
its own loose ball 98% of the time, not a double count.

What would fix pure defensive SSDMs: on-field / substitution data per possession, which the PLL feed lacks.

## Still open

- Goalies: about 19% of goalie ground balls come right after their own save (a possible double count;
  removing them moves the board very little).
- Box scores can't see on-ball defence; D / LSM are judged on GB, CT and penalties only.
- Midfield PAR repeats least (year-to-year 0.13, split-half 0.18).

## December 11: PAR split in two (`performance.py`, `midfield_variants.py`)

**Predictive PAR** (Projections app only: `pll/season.player_value` -> roster changes, off-season moves). Final set:
FO_W 0.25, SSDM split-half offence k, finishing trusted by position (FINISH_K A 126, M 282, others 380), shot
value by shot type. Out of sample: game corr 0.202 (same), second half 0.264 (was 0.262). Career values move
by a median of 0.00; proven attack finishers gain (Kirst +0.20, Law +0.18). Note: the 0.329 2-pt figure came from
play-by-play, which misses ~350 two-point attempts; by the box score 2-pt and 1-pt attempts return about the
same per shot, so shot-type pricing (computed from the box score) is close to neutral.

**Performance PAR** (Analytics app: `ratings(..., performance=True)`, `game_values`). A record, not a forecast:
no shrinkage, actual finishing. Counting a goal against both the shooter (finishing) and the goalie (goal
allowed) booked it twice (team PAR summed to 2x the margin; goalies topped the board). The result of a shot on
goal is now split 50/50 (shooter keeps all credit for accuracy). Team PAR difference vs game margin 2021-26:

| Shooter share | slope | corr | G slope |
|---|---|---|---|
| no split (both full) | 0.50 | 0.92 | 0.28 |
| 0.50 | 0.90 | 0.93 | 1.03 |
| 0.25 | 0.88 | 0.92 | 0.97 |

FO_W 0.25 also passes this test (FO slope 0.87; at 0.125 it is 1.24, under-credited). Splitting caused turnovers
with the player who lost the ball changed nothing. Poles/SSDM show up at 0.66-0.72 per point (box scores record
their work unevenly).

## December 11: goalie / faceoff replacement level and goalie rebounds (`replacement_gfo.py`)

| Option | G level | season-to-season swing | goalies in top 25 (avg 2021-26) |
|---|---|---|---|
| this season's 20th pct (was) | -0.23 | 0.21 (sampling noise 0.19) | 4.7 (3-7) |
| 3-season 20th pct (**adopted**, all positions) | -0.17 | 0.05 | 4.5 (3-6) |
| 2021-26 pooled 20th pct | -0.20 | 0 | 5.0 |
| season average (PAR above average) | +0.23 | - | 3.7 |

Benchmarks: fill-ins (players with <4 games for the team, who play when a regular is out) produce G -0.25 (90%:
-0.44 to -0.06), FO -0.40 (-0.51 to -0.29), at the 11th-16th percentile of regulars, matching the 20th-pct rule.
League average is not a replacement level: it would put G/FO on a different footing from the other positions
and contradicts the fill-in data. FO levels were already steady (swing 0.07). Rebounds: 10% of rebounds after a
save are picked up by the goalie (67% by the defence), worth 0.03/game on average (max 0.12) at the ordinary GB
credit; kept.

## December 11: goalie / defence save split and caused-turnover split (`save_split.py`, `save_split2.py`)

Save split: a goalie (career) + defence (team-season) + shooter logistic model of 12,983 shots on goal gives the
goalie 15% of goalie+defence variation; simulations with known truth show the method reads 0.15 at a true 0 and
0.73 at a true 1, so the real goalie share is roughly 0-35%. Two goalies behind one defence: the gap between them
elsewhere carries over at slope 0.10. Shots on goal allowed per possession is the most repeatable team stat
measured (split-half 0.95). **Adopted SAVE_DEF_SHARE 0.25** (user choice after seeing 0.25 vs 0.50 boards: at 0.50
Byrne #12, Dobson #23). The moved credit is shared equally among the game's D/LSM/SSDM; team totals unchanged.

Caused turnovers: credited to the defender AND charged in full to the player who lost the ball, so ~52% of
turnovers were booked twice. The earlier "splitting changes nothing" check compared split variants with each
other and missed this: the shipped version scored corr 0.894 / slope 0.808, not the 0.93 / 0.90 the page quoted.
**Adopted CT_SHARE 0.5** (each player's turnovers discounted by the team's caused share that game, since the box
score doesn't flag which were caused): corr 0.933, slope 0.899; per position A .85 M .86 FO .88 SSDM .70 LSM .75
D .63 G 1.15.
