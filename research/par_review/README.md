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
