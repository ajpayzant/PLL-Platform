# PLL model rebuild: research results (2026-12-07)

All tests are walk-forward: each weekend is projected from a model fitted only on earlier games, with the
players who actually dressed. Test window 2023–2026 (189 games, ~13,000 player-games) unless noted.
Scripts are in `research/`; the production model is `model/pll_model.py`, its backtest `model/backtest_v2.py`,
its invariant checks `model/check_v2.py`.

## 1. How predictable is a PLL game?
- True team-quality spread is ~1–1.5 goals per game; game-to-game noise is ~4.7 goals (margin sd).
- Split-half correlation of team margin within a season ranges from −0.5 (2019) to +0.67 (2023);
  2024 and 2025 were near zero (parity years).
- A perfect-knowledge model would pick ~60–64% of winners (Brier ~.22–.235). Realistic target: 55–60%.

## 2. Game models tried (research/game_models.py, game_v2*.py, totals.py, screen.py)
| Approach | Result |
|---|---|
| League average + home edge | Brier .250, the bar |
| Elo-style off/def goal ratings | worse than the bar out of sample (.268); best tuned settings did not carry across eras |
| Poisson attack/defence regression (time-decayed) | .265 |
| Ridge on ~20 team box-stat EWMs | .257 (overfits) |
| Ridge on dressed-player production | .256 |
| Blends of the above | .253–.265 |
| **Shot share** (shots / (shots + opp shots), EWM hl 4) | **only signal that predicted margin in every season 2021–26** (r .04–.42) |
| Goal differential, FO%, save%, GB share, man-up, roster strength | unstable sign across seasons; did not add to shot share |
| Fixed home edge 0.4 goals | better than estimating it each week (the estimate is too noisy) |

Totals: almost no signal exists. Rolling league level (last 120 games) + team offence/defence EWMs gives
MAE 4.16 vs 4.17 for a constant; blending in the dressed rosters' summed scoring (bias-corrected) lowers it
to 4.09 and was better in 3 of 4 seasons. Pace (shots per game) did not help.

## 3. Player models tried (research/player_models.py, player_v2.py)
Methods: season average, raw EWM (hl 4/8/16), empirical-Bayes shrinkage, top-down share x team total,
ridge, gradient boosting (Poisson loss), blends.
- **Empirical Bayes wins**: player EWM (hl 10, all teams and seasons) shrunk to his position mean with a
  strength k fit per stat x position. Best or tied-best on goals, assists, points, shots, SOG, GB, TO, CT.
- Opponent-allowed-to-position adds a little (exponent ~0.1–0.25; 0.5 for GB, 0.75 for FO).
- Game context (team projected total) adds a little for goals/assists/GB/TO.
- Gradient boosting and ridge did not beat EB alone (too little data); blends only helped saves/FO.
- Distribution: negative binomial with size fitted per stat x position by maximum likelihood; calibrated
  within ~1 percentage point at every line for goals, assists, points, shots, SOG, GB.

Specialists (research/specialists*.py)
- Saves: E[opponent SOG] x shrunk save% blended 50/50 with EB saves; dispersion fitted on STARTERS only
  (fitting on all goalies made the distribution far too wide: main-line Brier .265 -> .245).
- FO wins: E[draws] x log5(own FO%, opponent specialist FO%); per-game win rate varies (beta-binomial).
  Corr with actual .64 vs .50 for a plain average.

## 4. Final model vs baselines (model/backtest_v2.py, 2023–26, 189 games)
| Game | v2 model | Baseline |
|---|---|---|
| Win Brier | **.2427** | .2500 (coin flip) |
| Win log loss | **.678** | .693 |
| Picks correct | 55.6% (61% when model ≥ 55% confident, n=100) | 57.1% always-home (hindsight) |
| Total MAE | **4.09** | 4.17 |
| Margin MAE | **3.65** | 3.76 |
| Total distribution PIT sd | .295 | .289 ideal |

By season, Brier: 2023 .225, 2024 .258, 2025 .259, 2026 .230 (2024–25 were parity seasons where no
team signal held). 95% bootstrap CI for the Brier gain vs a coin flip: [−.017, +.002] (93% probability the
model is better); the sample is small.

Head-to-head with the old engine on the same 88 games of 2025–26:
| | Old engine | v2 |
|---|---|---|
| Win Brier | .2501 | **.2402** |
| Win accuracy | 53.4% | **59.1%** |
| Margin MAE | 3.85 | **3.70** |
| Total MAE | **3.86** | 3.97 |
| Player MAE: goals / points / shots / SOG / GB / saves | .562/.767/1.195/.915/1.159/3.63 | **.543/.734/1.115/.864/1.105/3.30** |

Player props, all dressed players (main-line Brier, model vs each player's own EWM):
goals .162 vs .198, assists .139 vs .163, points .184 vs .210, shots .219 vs .239, SOG .203 vs .228,
GB .238 vs .244, 2pt .040 vs .043, saves .245 vs .247, FO wins .245 vs .249. Every stat beats the
baseline; means are unbiased (|bias| < .02 for goals/points/shots/SOG/assists).

## 5. Known limits
- Win probability will stay near 50–65%; the league's parity caps it. Treat a 52% pick as a coin flip.
- Totals have little predictable signal beyond the league scoring level.
- Saves mean runs +0.47 high (starter identification uses who actually faced the most shots); FO wins
  mean runs −0.35 low. Both are within the noise of their props but worth watching.
- Rookies get position priors only until they play.
