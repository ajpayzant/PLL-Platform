# Model v2 calibration pass (2026-12-08)

Follows research/SEGMENTS.md. Rule for every change: a mechanism-based reason, size fitted on training data
only, one change at a time on the full 2020–2026 walk-forward (292 games, ~91k player-stat predictions,
research/backtest.py), kept only if the paired bootstrap by game (research/compare.py) shows a gain and no
target group gets worse. Groups without a clear problem were left alone.

## Changes kept
| # | Change | Evidence (walk-forward) |
|---|---|---|
| 1 | Players with no PLL games priced at their **roster position** with a fitted debut prior (was: everyone "M") | points MAE .763→.753, shots 1.172→1.141, goals .546→.540; log score better on 9/11 stats, all CIs exclude 0. Debut A/M bias +55%→−5% |
| — | Roster-sum weight in game total 0.5→0.25 | after fix 1 the roster sum adds no accuracy (top-down alone 3.973); kept at 0.25 for lineup sensitivity |
| 2 | **FO draws** = a + b·total scores (fitted ≈ 5.1 + 0.88·total, resid sd 1.3), draws follow each sim's score; specialist p/share stored per player (home specialist had been using the away specialist's p) | FO log score +.056 [.020,.088]; distribution sd 4.45 vs 4.43 actual (was 4.88) |
| 5 | **Age**: log-linear decline past 30, slope fitted per stat (≈ −4%/yr goals/points) | age 33+ goals bias +15%→+1%, points +11%→+5%; MAE 33+ goals .902→.875. Under-25 term rejected (fitted sign contradicted residuals) |
| 6 | **Playoffs**: total × (past playoff/regular scoring ratio, shrunk to 1 with 40-game prior; ≈0.98) | small: removing it cost points log score −.0013 (CI excl. 0) and total MAE +.006 |
| 7 | **Shot momentum**: shots/SOG × ((EWM hl3+.5)/(EWM hl10+.5))^m, m fitted (0.5 shots, 0.25 SOG) | shots MAE 1.1395→1.1324, CI excl. 0; hot/cold shooter bias ±12%→±8.5% |
| 8 | **FO log5 centred on the specialist pool rate** (≈0.53–0.54) instead of 0.5 — main specialists mostly face each other | FO wins bias −6.1%→−0.7%; line misses at 8/10/12/14/16+ from −6..−10 pts to within ±3.5; line Brier .2444→.2428 |

## Investigated, not changed
- **Star shrinkage**: the "stars under-projected" finding was hindsight selection; by pre-game ppg the model is calibrated (3.5+ ppg: 3.42 vs 3.42).
- **Saves**: +0.36 bias is entirely 23 pulled/partial-goalie games (+6.95 there, +0.08 elsewhere); home/away gap flips sign by season; league save% stable at .54.
- **FO prior strength / fitted log5 slopes**: no out-of-sample gain (fitted slopes overfit 2021–23).
- **Defensive GB +3%**: tracks league GB level, which swings ±10% by season.
- **Team / opponent / home-away / game script effects**: within noise before and after.

## Final model vs original v2 (2020–26, paired by game)
| Stat | MAE before → after | Log score Δ (95% CI) |
|---|---|---|
| points | .7632 → .7526 | +.0100 [+.0068,+.0133] |
| goals | .5463 → .5394 | +.0078 [+.0052,+.0104] |
| assists | .3849 → .3825 | +.0037 [+.0019,+.0058] |
| shots | 1.1723 → 1.1324 | +.0283 [+.0219,+.0353] |
| SOG | .8854 → .8658 | +.0178 [+.0138,+.0219] |
| ground balls | 1.1279 → 1.1237 | +.0097 [+.0057,+.0142] |
| caused TO | .4674 → .4664 | +.0051 [+.0026,+.0077] |
| turnovers | .6954 → .6916 | +.0044 [+.0026,+.0064] |
| 2pt goals | .0784 → .0772 | +.0010 [+.0001,+.0019] |
| FO wins | 3.320 → 3.350 (bias −.37 → +.21) | +.0520 [+.0182,+.0851]; line Brier .2464 → .2428 |
| saves | 3.023 → 3.024 | +.0019 [−.0067,+.0103] (unchanged by design) |

Game level: win Brier .2391 → .2391 (unchanged; fixes are player-level); margin MAE 3.522 → 3.522;
total MAE 3.945 → 3.967 (Δ +.022, CI [−.034,+.081], within noise — the old blend's edge partly came from
debut-inflated rosters offsetting the top-down total). Total distribution still calibrated (PIT sd .293, ideal .289).

## Remaining known limits
- Playoff A/M points still ~+8% (only ~33 playoff games; the shrunk multiplier is deliberately cautious).
- FO: weak specialists on big underdogs run ~+9% (n≈71) — log5 spread, small sample.
- Win probability is capped by league parity (2024–25 Brier ~.259).

Switches (env, default on): PLL_AGE, PLL_PLAYOFF, PLL_MOM, PLL_FOPOOL. Segment logs:
results/segments2_final_cal.log, results/seg2_final_cal_*.csv (regenerate with SEG_TAG=final_cal). Backtest summary: research/results/backtest_final_summary.csv.
