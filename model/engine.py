"""
PLL Projection Engine v3
========================
Complete rewrite addressing all known issues from v2.

Key changes from v2:
- No hardcoded home advantage (not statistically significant, t=1.62)
- No forced regression to league mean (let ratings speak)
- FO% treated as possession driver, not direct goal driver
- Possession chain model: FO -> TOP/OSP -> shots -> goals
- Team goals: truncated Normal (var/mean=0.854, underdispersed)
- Player goals/assists: zero-inflated NegBin (61-78% zero rate)
- Player shots: NegBin (var/mean=3.0, overdispersed)
- Rich rating system per stat: mean, median, EWM, std, IQR (all leakage-safe)
- EWM half-lives tuned to autocorrelation per stat
- SSDM/LSM mapped to their own correct position profiles
- Goalie save% uses saves/(saves+goals_against) as denominator
- Points sim includes 2pt scoring premium
- Calibrator trained on raw game predictions (not binned)
- Starter designation for goalies
- Team offensive/defensive multiplier overrides
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import unicodedata
import warnings
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

try:
    import duckdb
except ImportError as exc:
    raise ImportError("duckdb is required: pip install duckdb") from exc

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("pll.v3")

# ---------------------------------------------------------------------------
# Season segments
# ---------------------------------------------------------------------------
# The warehouse tags every game with competition_type, the API's seasonSegment.
# The pipeline ingests "regular" and "post" only (see scripts/build_warehouse.py);
# champseries and allstar are excluded there and never reach these tables.
#
# Training scope is context-dependent: a regular-season projection trains on
# regular-season games only, so its numbers are identical to what they were before
# the playoff bracket was ingested. A playoff projection trains on both.
POSTSEASON_COMPETITION_TYPES: Tuple[str, ...] = ("post",)
POSTSEASON_SQL_LIST: str = ", ".join(f"'{s}'" for s in POSTSEASON_COMPETITION_TYPES)


def is_postseason_type(value) -> bool:
    """True for a competition_type / seasonSegment naming the playoff bracket.
    Missing values are treated as regular season (pre-postseason warehouses left
    the column off entirely)."""
    if value is None:
        return False
    try:
        if isinstance(value, float) and math.isnan(value):
            return False
    except Exception:
        pass
    return str(value).strip().lower() in POSTSEASON_COMPETITION_TYPES


def _sched_str(value) -> str:
    """Schedule cell -> str, with pandas nulls collapsed to "". Load-bearing for
    playoff rows: they arrive with homeTeam/awayTeam null until the bracket is
    seeded, and a bare str(pd.NA) would yield the literal "<NA>"."""
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    text = str(value).strip()
    return "" if text.lower() in {"nan", "none", "<na>", "nat"} else text


def schedule_rows_to_games(schedule: pd.DataFrame) -> List[Dict]:
    """Normalize clean.game_schedule_all rows into the game dicts the UI passes
    around. Module-level (not a ProjectionEngine method) so the app can build a
    game selector straight off the schedule without first fitting an engine —
    which matters once the only remaining games are playoff games, where fitting
    the regular-season-only engine would be wasted work.

    teams_tbd flags a game that cannot be projected as-scheduled; the caller has to
    supply the matchup.
    """
    if schedule is None or len(schedule) == 0:
        return []

    games: List[Dict] = []
    for _, r in schedule.iterrows():
        comp = _sched_str(r.get("competition_type")) or "regular"
        home_id, away_id = _sched_str(r.get("home_team_id")), _sched_str(r.get("away_team_id"))
        official_week = pd.to_numeric(r.get("official_week"), errors="coerce")
        games.append({
            "home_team_id": home_id,
            "away_team_id": away_id,
            "home_team_name": _sched_str(r.get("home_team_name")),
            "away_team_name": _sched_str(r.get("away_team_name")),
            "game_date": _sched_str(r.get("game_date_guess")),
            "game_number": _sched_str(r.get("game_number")),
            "competition_type": comp,
            "is_postseason": is_postseason_type(comp),
            # Round label ("Quarterfinal", "Championship", ...) is the only
            # human-readable identity a not-yet-seeded playoff game has.
            "round_label": _sched_str(r.get("round_label")),
            "venue": _sched_str(r.get("venue")),
            "location": _sched_str(r.get("location")),
            "official_week": None if pd.isna(official_week) else int(official_week),
            "teams_tbd": not (home_id and away_id),
        })
    return games


# ---------------------------------------------------------------------------
# League-level constants (used as priors, not hard overrides)
# ---------------------------------------------------------------------------
LG_GOALS: float = 11.25
LG_SHOTS: float = 41.0
LG_SOG: float = 26.0
LG_SOG_RATE: float = 0.633          # SOG / shots
LG_SHOT_PCT: float = 0.274          # goals / shots
LG_SAVES: float = 13.1
LG_SHOTS_FACED: float = 24.5        # saves + goals_against per team per game
LG_SAVE_PCT: float = 0.537          # saves / shots_faced
# Save% Bayesian prior (Fix 3). The old prior (a=3,b=3 ≈ 6 pseudo-shots, centered
# 0.5) was far too weak: empirical true-skill save SD ≈ 0.026 implies an optimal
# prior strength of ~150 pseudo-shots centered on the league rate. This shrinks
# small-sample goalie save% toward league avg far more, curbing early over-fit.
SAVE_PRIOR_STRENGTH: float = 150.0
SAVE_PRIOR_A: float = LG_SAVE_PCT * SAVE_PRIOR_STRENGTH          # ≈ 80.6
SAVE_PRIOR_B: float = (1.0 - LG_SAVE_PCT) * SAVE_PRIOR_STRENGTH  # ≈ 69.4
# Opponent offensive SOG (proj_sog) overstates the shots a goalie is credited
# with facing. Two distinct conversion factors, both measured 2023-2025:
#   TEAM total shots_faced (saves+GA) / opp offensive SOG = 24.5/26 = 0.942.
#     This is the purely definitional gap between "shots on goal" (offensive
#     stat) and the goalie save denominator.
#   STARTER shots_faced / opp offensive SOG = 0.915 (per-game mean 0.918).
#     A starter loses the definitional gap AND the backup-goalie share.
# Offensive proj_sog itself is unchanged (it correctly feeds goal projections);
# these factors only convert it into shots-faced for the save projection.
LG_TEAM_SF_PER_OPP_SOG: float = 0.942
LG_STARTER_SF_PER_OPP_SOG: float = 0.915
# Goalie playing time. The 0.915/0.942 = 0.971 ratio above is the AVERAGE share of
# team shots the starter faces, so proj_saves is already a mixture mean: it blends
# full games with the occasional short outing. Simulating every start at that mean
# makes a 2-save night impossible, which is wrong in the one direction that costs
# real money — a saves MS longshot. Measured over 336 team-games (2022-26) where a
# pre-game starter was predictable from prior shots faced:
#   P(starter faced <99% of team shots) = 0.086 (per season: .014 .101 .099 .029 .105)
#   share | partial, method-of-moments Beta fit = Beta(1.59, 0.77), mean 0.674
#   E[share] = 0.914*1 + 0.086*0.674 = 0.972  -- matches 0.971 above, so drawing the
#   share leaves the projected mean untouched; it only moves mass into the low tail.
# Validated at 400k draws: P(saves<=2) goes 0.05% -> 0.78% against an actual 1.19%,
# while the mean holds at 12.57 and the 25th-75th percentiles do not move.
P_GOALIE_PARTIAL_GAME: float = 0.086
GOALIE_PARTIAL_SHARE_BETA: Tuple[float, float] = (1.59, 0.77)
LG_FO_PCT: float = 0.500
LG_FOS_PER_GAME: int = 26
# How many days after a game date the engine still treats it as a "current"
# game for roster purposes (uses gameday/current rosters, not historical maps).
# Covers the Fri–Sun PLL game weekend plus a buffer so just-played games keep
# using the gameday roster the scraper produced for that weekend.
CURRENT_ROSTER_LOOKBACK_DAYS: int = 7
# Weight on the log5 opponent-matchup rate vs the specialist's own rate when
# projecting a FO specialist's win %. Faceoffs are head-to-head; a pure own-rate
# projection ignores the opponent and is biased +0.02. Backtest of the primary
# specialist's next-game FO% (base = fo_pct_ewm): own-only corr 0.31 MAE 0.110;
# 0.5 log5 blend corr 0.42 MAE 0.104 bias 0.00 (optimum). Full log5 (1.0) over-
# corrects mid-tier specialists, so 0.5 is used.
FO_MATCHUP_LOG5_WEIGHT: float = 0.50

# Model switches (set from the environment only for backtest comparisons).
HOME_GOALS_EDGE: float = float(os.environ.get("PLL_HOME_EDGE", "0.0"))   # goals added to home, removed from away
FO_BINOMIAL: bool = os.environ.get("PLL_FO_BINOMIAL", "1") == "1"         # FO wins ~ Binomial(4 + game goals, p)
WINPROB_BLEND: str = os.environ.get("PLL_WINPROB", "legacy")                # "sim" | "legacy" (quality-model blend)
# A primary FO specialist personally contests ~24 of a game's ~26 faceoffs
# (the rest go to backups / positional rotation). Measured 2022-2025: primary
# specialist denom = 24.0/game. Used as the pool for the player-driven faceoff
# win projection (see _assign_faceoff_from_specialist).
LG_SPECIALIST_FOS_PER_GAME: float = 24.0
LG_TO: float = 17.5
LG_GB: float = 31.8
LG_TEAM_TOUCHES: float = 263.0     # team touches per game (LG_TOUCHES below is per position)
LG_PASSES: float = 205.0
LG_TOP_SEC: float = 1344.0          # time in possession seconds
LG_OSP: float = 61.8                # offensive sequence proxy
LG_2PT_RATE: float = 0.074          # two_point_goals / goals (team prior; refreshed by TeamModel.fit)
LG_2PT_CONV: float = 0.143          # two_point_goals / two_point_shots, 2023-26 regular season
LG_1PT_CONV: float = 0.288          # one_point_goals / one_point_shots, 2023-26 regular season

# EWM half-lives tuned to autocorrelation per stat
# (from audit: fo_pct=0.33, shots=0.124, to=0.135, goals=0.079, TOP=0.068)
HL_FO: int = 8       # most persistent
HL_TO: int = 5
HL_SHOTS: int = 5
HL_GOALS: int = int(os.environ.get("PLL_HL_GOALS", "4"))    # least persistent
HL_POSS: int = 4

# Per-touch league averages by position (measured from clean.player_game_stats, touches > 3)
# Used as positional priors for shots_per_touch_ewm and assist_conv_ewm nudges.
LG_SHOTS_PER_TOUCH: Dict[str, float] = {
    "A": 0.207, "M": 0.207, "FO": 0.142,
    "SSDM": 0.084, "LSM": 0.117, "D": 0.042, "G": 0.008,
}
# Average touches per game by position (from clean.player_game_stats). Used as
# the fill/prior for the touches_ewm volume rating (usage proxy).
LG_TOUCHES: Dict[str, float] = {
    "A": 28.9, "M": 19.4, "FO": 8.1,
    "SSDM": 7.3, "LSM": 5.4, "D": 6.6, "G": 13.8,
}
LG_ASSIST_CONV: Dict[str, float] = {
    "A": 0.309, "M": 0.254, "FO": 0.210,
    "SSDM": 0.241, "LSM": 0.303, "D": 0.234, "G": 0.185,
}

# Assist-opportunity volume per game by position (Fix 2 anchor).
# Measured from clean.player_game_stats assist_opportunities by position.
LG_ASSIST_OPPS: Dict[str, float] = {
    "A": 3.34, "M": 1.71, "FO": 0.43,
    "SSDM": 0.43, "LSM": 0.28, "D": 0.17, "G": 0.16,
}

# 2PT shot rate: fraction of shots that are attempted as 2-pointers (intent, not outcome)
# Measured from clean.player_game_stats two_point_shots/shots by position
LG_2PT_SHOT_RATE: Dict[str, float] = {
    "A": 0.042, "M": 0.125, "FO": 0.125,
    "SSDM": 0.194, "LSM": 0.627, "D": 0.671, "G": 0.978,
}

# Pass per touch: how pass-oriented a player is (stable archetype signal, CV ~0.10-0.16)
LG_PASS_PER_TOUCH: Dict[str, float] = {
    "A": 0.731, "M": 0.737, "FO": 0.754,
    "SSDM": 0.870, "LSM": 0.815, "D": 0.909, "G": 0.963,
}

# Clean save rate: clean_saves / saves — goalie consistency signal
LG_CLEAN_SAVE_RATE: float = 0.344

SEASON_HALFLIFE: float = 1.5
N_SIMS: int = 20_000

# Minimum sims that must clear a line (on BOTH sides) before it can be priced.
# Below this the tail probability is sampling noise: at N_SIMS=20,000 the smallest
# resolvable probability is 1/20,000, and a market built on a handful of draws
# turns that noise into a four-figure payout.
MIN_SIM_SUPPORT: int = 50

# Floor/ceiling on any priced prop probability, before hold. 0.02 caps the price
# near +4900 — well beyond any prop we intend to book, while blocking the
# +8,000-to-+99,900 range where every 2026 prop priced there was wrong by orders
# of magnitude. _am() alone clamps at 0.001, i.e. +99,900, which is no cap at all.
MIN_PRICE_PROB: float = 0.02

# Team goal std dev (measured: ~3.1/game per team)
TEAM_GOAL_SIGMA_BASE: float = 3.1

# How far above the Poisson-implied floor exp(-mu) a zero rate may sit before it
# is treated as inconsistent with the projection.
#
# Fitted on 1,149 player-seasons with >=6 games (2022-26), comparing each
# player-season's observed scoreless rate to exp(-mu) at its own mean:
#
#   population              n     mean excess   median
#   front-line (mu>=0.5)   487      -0.018      -0.018
#   sparse     (mu<0.25)   662      -0.004       0.000
#
# The mean excess is NEGATIVE in every mean bucket for both goals and assists:
# these players are Poisson or very slightly LESS zero-heavy than Poisson. The
# wide per-season scatter (p90 ~ +0.10) is sampling noise -- at 10 games the
# standard error on a zero rate is ~0.15 -- not evidence of real excess zeros, so
# calibrating the slack to that spread would be fitting the noise.
#
# 0.03 therefore still sits ABOVE anything the data supports, leaving room for
# genuine overdispersion, while being tight enough to bind: at 0.10 the cap never
# engaged and the Poisson-floor regression test failed on four of six cells.
# Residual effect on assists is ~3 points of zero mass more than observed, which
# errs toward underpricing the over -- the direction that lost money -- and is
# left to the hold rather than tuned away on a single season.
ZERO_RATE_POISSON_SLACK: float = 0.03

# Player zero-inflation rates — empirically measured from all seasons.
# These are the PRIOR defaults; the engine also computes per-player
# zero_rate_goals from career history via expanding mean (overrides these
# for players with sufficient data). Audit verified actual rates:
#   A=0.202, M=0.388, FO=0.781, SSDM=0.840, D=0.948, LSM~0.87
# Assists have higher zero rates than goals across all positions.
ZERO_RATE: Dict[str, float] = {
    # Calibrated from backtest: actual A_goals=32%, M_goals=39% zero rates.
    # Set priors slightly above empirical so cap pulls them down for established
    # players, while sparse players stay conservatively estimated.
    # NOTE: these are POOLED across each position, so they overstate the zero rate
    # for the front-line players props are actually offered on. _cap_zero_rate
    # bounds them by the projected mean rather than lowering them here, which keeps
    # them correct for the sparse/low-usage players they were measured on.
    "A_goals":    0.22, "M_goals":    0.40, "FO_goals":   0.78,
    "SSDM_goals": 0.84, "LSM_goals":  0.87, "D_goals":    0.95,
    "A_assists":  0.55, "M_assists":  0.70, "FO_assists":  0.94,
    "SSDM_assists": 0.90, "LSM_assists": 0.90, "D_assists": 0.96,
}

# NegBin phi for player stats.
# phi maps to n = round(phi) in the draw, so var/mean = 1 + mu/n.
# Measured empirically from all seasons (2022+):
#   goals:   var/mean ~ 1.02 (A), 1.07 (M) — near-Poisson. phi=40 gives var/mean~1.05 at mu=2.
#   assists: var/mean ~ 1.4 (A), 1.3 (M) — mildly overdispersed.
#   shots:   var/mean ~ 1.35 (A), 1.28 (M).
#   2pt:     var/mean ~ 1.01 — essentially Poisson.
#   gb:      var/mean ~ 1.2 (A), 1.7 (M), 3.5 (FO) — use moderate value.
#   saves:   goalies are very consistent (phi=20 keeps var/mean near 1.1).
#   fo_wins: FO specialists are consistent (phi=20).
# Note: int(round(phi)) is used in the draw, so phi=40 -> n=40.
# At phi=40 and typical player mu=1.0, var/mean = 1 + 1.0/40 = 1.025 (Poisson-like).
PHI_PLAYER: Dict[str, float] = {
    "goals":   40.0,   # var/mean ~ 1.02-1.07 empirically — near-Poisson
    "assists": 20.0,   # was 4.0 (var/mean ~1.4). That 1.4 is the POOLED figure
                       # across a whole position; it is a mixture artefact, since
                       # combining low- and high-usage players inflates variance
                       # even when each player is individually Poisson. Measured
                       # on the 2026 offered book, front-line assists are
                       # var/mean 0.99 (A, n=116) and 0.83 (M, n=102) — i.e.
                       # Poisson or slightly UNDERdispersed. phi=20 gives ~1.04
                       # at mu=0.8. phi=4 put too much mass at zero and was the
                       # second cause (with ZINB stacking) of assists overs
                       # pricing 35% against a realized 52%.
    "shots":   15.0,   # was 5.0, whose comment claimed "var/mean ~ 1.3
                       # empirically" but which actually delivers 2.04 at the
                       # mu=5.2 of a prop-worthy shooter -- the constant and its
                       # own stated target disagreed. Re-measured WITHIN
                       # player-season (446 player-seasons, >=6 games) shots are
                       # var/mean 0.929, i.e. slightly UNDERdispersed, and the
                       # figure is flat across cuts (0.928 for mu>1.5, 0.926 for
                       # A/M only). At the matched population mean (mu=5.211 over
                       # 2,179 full-workload player-games) the shape check is:
                       #        sd     var/mean  P(<=1)   P(>=8)
                       #    5  3.256    2.038    0.1001   0.2134
                       #   15  2.645    1.342    0.0552   0.1844
                       #   40  2.429    1.132    0.0424   0.1691
                       #  act  2.512    1.211    0.0500   0.1840
                       # 15 is closest on every column, and lands P(<=1) and
                       # P(>=8) within 0.005 and 0.0004 of actual. This matters
                       # beyond shots props: SOG is now THINNED out of the shots
                       # draw (see _draw_thinned), so it inherits the parent's
                       # width, and phi=5 was pushing SOG to var/mean 1.66
                       # against an actual 1.10.
    "sog":      6.0,   # Retained only for the ``ge_probability_ladder`` path in
                       # boss_export.py, which has no shots draw to thin from.
                       # The simulator no longer uses it: SOG is drawn as a
                       # binomial thinning of shots, so its dispersion follows
                       # PHI_PLAYER["shots"] and the per-shot rate instead. At
                       # phi_shots=15 that reproduces actual SOG closely --
                       # sd 2.008 vs 1.907, var/mean 1.213 vs 1.095, P(<=1)
                       # 0.1836 vs 0.1703, P(>=5) 0.2532 vs 0.2542 at the matched
                       # mean.
    "2pt":     30.0,   # var/mean ~ 1.01 — Poisson-like
    "gb":       4.0,   # var/mean ~ 1.2-1.7
    "saves":  120.0,   # actual saves are near-Poisson: empirical var/mean~1.0
                       # over 2024-26 backtest. At mu~13.3, phi=120 -> var/mean
                       # ~1.11. Old phi=20 (var/mean~1.66) made sim tails ~60%
                       # too wide, mispricing over/unders at the extremes.
    "fo_wins": 20.0,   # was 30 (var/mean 1.42, from a 2024-26 backtest at mu~12.5).
                       # Re-measured over 2022-26 on the pre-game FO specialist
                       # (311 team-games), WITHIN player-season so between-player
                       # skill differences -- which a per-player projection already
                       # captures -- are excluded: var/mean 1.689, implied phi 20.3.
                       # Pooling across players instead gives 2.04 (phi 12.9), but
                       # that is the same mixture artefact that made assists phi=4
                       # wrong, so it is the within-player figure that belongs here.
                       # The same method run on saves as a control returns 0.87 for
                       # full appearances against phi=120's 1.11, i.e. it correctly
                       # says saves must NOT widen -- so it is not simply biased
                       # toward wider tails.
                       # Faceoff volume is genuinely lumpy: a specialist's win rate
                       # has sd 0.169 across games, driven by matchup and by how
                       # many faceoffs the game produces at all.
                       #
                       # Checked at the matched population mean (mu=13.693, the
                       # pre-game specialist over 283 full-workload team-games) so
                       # no projection error is mixed in:
                       #        sd     P(<=8)   P(<=6)
                       #   30  4.461   0.1138   0.0377
                       #   20  4.788   0.1331   0.0489
                       #   act 5.146   0.1590   0.0424
                       # 20 is closer on sd and on P(<=8), and both are still short
                       # of actual -- the real distribution is skewed (+0.74 vs a
                       # NegBin's +0.50) in a way no phi reproduces. At the very
                       # deep P(<=6) tail 20 overshoots and 30 happens to sit
                       # closer; that is one crossing point on a shape that is too
                       # narrow at every other point, not a reason to go back.
                       # Erring wide is also the safe side for an MS longshot.
                       #
                       # Do NOT read the FO tail off scripts/run_backtest_saves_faceoffs.py
                       # as a verdict on this constant. There the model shows
                       # P(<=6)=0.095 against an observed 0.038, but the model is
                       # internally consistent there (0.0947 predicted vs 0.0948 if
                       # its own draws were the truth). The gap is projection
                       # OVER-SPREAD, not dispersion: by projected bucket, sub-10
                       # projections under-predict by 1.35 wins while 16+ ones
                       # over-predict by 1.16. Shrinking projected spread 20-35%
                       # toward the mean improves both that tail and MAE. That is a
                       # PlayerModel finding, tracked separately -- widening or
                       # narrowing phi cannot fix a mean that is spread too wide.
    "default":  5.0,
}

# Position profiles: defaults when player has sparse data
# Keys: goals_share, assists_share, shots_share, gb_pg, cto_pg, to_pg, touches_pg
POS_DEFAULTS: Dict[str, Dict[str, float]] = {
    "A":    {"goals_share": 0.200, "assists_share": 0.240, "shots_share": 0.180,
             "gb_pg": 1.34, "cto_pg": 0.16, "to_pg": 1.61, "touches_pg": 28.1},
    "M":    {"goals_share": 0.130, "assists_share": 0.150, "shots_share": 0.140,
             "gb_pg": 1.00, "cto_pg": 0.13, "to_pg": 1.03, "touches_pg": 18.8},
    "SSDM": {"goals_share": 0.020, "assists_share": 0.025, "shots_share": 0.025,
             "gb_pg": 1.27, "cto_pg": 0.43, "to_pg": 0.35, "touches_pg": 7.3},
    "LSM":  {"goals_share": 0.015, "assists_share": 0.020, "shots_share": 0.020,
             "gb_pg": 2.40, "cto_pg": 0.74, "to_pg": 0.37, "touches_pg": 5.7},
    "D":    {"goals_share": 0.005, "assists_share": 0.008, "shots_share": 0.008,
             "gb_pg": 1.67, "cto_pg": 0.87, "to_pg": 0.30, "touches_pg": 6.6},
    "FO":   {"goals_share": 0.030, "assists_share": 0.030, "shots_share": 0.030,
             "gb_pg": 7.03, "cto_pg": 0.18, "to_pg": 0.75, "touches_pg": 7.7},
    "G":    {"goals_share": 0.000, "assists_share": 0.000, "shots_share": 0.002,
             "gb_pg": 1.85, "cto_pg": 0.25, "to_pg": 0.39, "touches_pg": 14.1},
}

# Position caps — set above observed 99th percentile to block physically
# impossible projections (e.g. a goalie projected at 4 goals) without
# cutting legitimate tail events. Observed maxima from audit:
#   G: goals=1, shots=2 | FO: goals=3 | D: goals=2, shots=4
#   SSDM: goals=3, shots=5 | LSM: goals=2, shots=4
# Assists caps added to prevent D/SSDM/LSM from drawing too much team
# assist volume after _reconcile proportional rescaling.
POS_CAPS: Dict[str, Dict[str, float]] = {
    "G":    {"goals": 0.10, "assists": 0.20, "shots": 2.5},
    "FO":   {"goals": 3.5,  "assists": 1.5},
    "D":    {"goals": 2.0,  "assists": 1.0, "shots": 4.0},
    "SSDM": {"goals": 2.5,  "assists": 1.2, "shots": 5.0},
    "LSM":  {"goals": 2.0,  "assists": 1.0, "shots": 4.0},
}


# ---------------------------------------------------------------------------
# Position normalisation
# ---------------------------------------------------------------------------

def _norm_pos(raw: str) -> str:
    """Normalise raw position string to one of: A M SSDM LSM D FO G."""
    if not raw:
        return "M"
    r = str(raw).strip().upper()
    if r in ("A", "ATT", "ATTACK"):
        return "A"
    if r in ("M", "MID", "MIDFIELD"):
        return "M"
    if r in ("SSDM", "SS", "SSD"):
        return "SSDM"
    if r in ("LSM", "LS", "LSM1"):
        return "LSM"
    if r in ("D", "DEF", "DEFENSE", "DEF/LSM"):
        return "D"
    if r in ("FO", "FACEOFF", "FOG", "FO/MF"):
        return "FO"
    if r in ("G", "GK", "GOAL", "GOALIE", "GOALKEEPER"):
        return "G"
    return "M"



# ---------------------------------------------------------------------------
# Current official roster filtering
# ---------------------------------------------------------------------------

PUBLIC_TEAM_TO_ENGINE_TEAM: Dict[str, str] = {
    "BOS": "CAN",   # Boston Cannons
    "CAL": "RED",   # California Redwoods
    "CAR": "CHA",   # Carolina Chaos
    "DEN": "OUT",   # Denver Outlaws
    "MD":  "WHP",   # Maryland Whipsnakes
    "NY":  "ATL",   # New York Atlas
    "PHI": "WAT",   # Philadelphia Waterdogs
    "UTA": "ARC",   # Utah Archers
    # locationCode variants seen in gameday API responses
    "NYA": "ATL",   # New York Atlas alternate code
    "MDW": "WHP",   # Maryland Whipsnakes alternate code
}

ENGINE_TEAM_IDS = {"CAN", "RED", "CHA", "OUT", "WHP", "ATL", "WAT", "ARC"}


def _norm_person_name(value: str) -> str:
    """Normalize player names for safe matching between roster cache and stat rows."""
    if value is None:
        return ""
    text = str(value).strip().lower()
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    # Ignore common suffixes and punctuation differences.
    text = re.sub(r"\b(jr|sr|ii|iii|iv|v)\b", "", text)
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _find_current_rosters_csv(db_path: Optional[Path] = None) -> Optional[Path]:
    """Find current_rosters.csv in repo/Streamlit/GitHub Action layouts."""
    candidates: List[Path] = []

    env_path = os.environ.get("PLL_CURRENT_ROSTERS_PATH", "").strip()
    if env_path:
        candidates.append(Path(env_path))

    here = Path(__file__).resolve().parents[1]
    cwd = Path.cwd().resolve()

    # Common app/repo layouts.
    candidates.extend([
        here / "data" / "reference_tables" / "current_rosters.csv",
        here.parent / "data" / "reference_tables" / "current_rosters.csv",
        cwd / "data" / "reference_tables" / "current_rosters.csv",
        cwd.parent / "data" / "reference_tables" / "current_rosters.csv",
    ])

    if db_path is not None:
        dbp = Path(db_path).resolve()
        # DB usually lives at data/analytics_database/pll_warehouse.duckdb.
        candidates.append(dbp.parent.parent / "reference_tables" / "current_rosters.csv")
        candidates.append(dbp.parent.parent / "curated_data" / "all_requested_seasons" / "current_rosters.csv")

    seen = set()
    for c in candidates:
        try:
            c = c.resolve()
        except Exception:
            pass
        if str(c) in seen:
            continue
        seen.add(str(c))
        if c.exists():
            return c
    return None


def load_current_rosters_cache(db_path: Optional[Path] = None) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Load the official current roster cache created by pll_current_roster_cache.py."""
    path = _find_current_rosters_csv(db_path)
    if path is None:
        return pd.DataFrame(), {
            "available": False,
            "source": "missing_csv",
            "path": "",
            "reason": "current_rosters.csv was not found in data/reference_tables/ or PLL_CURRENT_ROSTERS_PATH.",
        }

    try:
        df = pd.read_csv(path)
    except Exception as exc:
        return pd.DataFrame(), {
            "available": False,
            "source": "read_error",
            "path": str(path),
            "reason": f"Could not read current_rosters.csv: {exc}",
        }

    return df, {
        "available": not df.empty,
        "source": "current_rosters_csv",
        "path": str(path),
        "rows": int(len(df)),
        "reason": "loaded" if not df.empty else "current_rosters.csv is empty.",
    }


class CurrentRosterFilter:
    """
    Applies official current PLL roster cache to projection depth charts.

    The roster cache may contain both:
      - Team_Code: public codes from PLL roster pages (BOS, NY, UTA, etc.)
      - Team_ID: warehouse/model codes (CAN, ATL, ARC, etc.)

    Team_ID is preferred when present because it already matches the projection
    warehouse. Team_Code is mapped as a fallback.
    """

    def __init__(self, roster_df: Optional[pd.DataFrame] = None):
        self.raw = roster_df.copy() if roster_df is not None and not roster_df.empty else pd.DataFrame()
        self.df = pd.DataFrame()
        self.available = False
        self.status: Dict[str, object] = {
            "available": False,
            "reason": "No roster dataframe supplied.",
            "total_players": 0,
            "teams": {},
        }
        self._name_keys_by_team: Dict[str, set] = {}
        self._info_by_team_key: Dict[str, Dict[str, Dict[str, object]]] = {}
        self._prepare()

    def _prepare(self) -> None:
        if self.raw.empty:
            return

        df = self.raw.copy()
        if "Player" not in df.columns:
            self.status["reason"] = "Roster cache is missing Player column."
            return

        # Prefer Team_ID because your generated CSV already has engine IDs.
        if "Team_ID" in df.columns:
            df["engine_team_id"] = df["Team_ID"].astype(str).str.strip().str.upper()
        elif "team_id" in df.columns:
            df["engine_team_id"] = df["team_id"].astype(str).str.strip().str.upper()
        elif "Team_Code" in df.columns:
            df["engine_team_id"] = (
                df["Team_Code"].astype(str).str.strip().str.upper().map(PUBLIC_TEAM_TO_ENGINE_TEAM)
            )
        else:
            self.status["reason"] = "Roster cache is missing Team_ID/team_id/Team_Code."
            return

        # Fill any unresolved Team_ID rows using public Team_Code mapping.
        if "Team_Code" in df.columns:
            mapped = df["Team_Code"].astype(str).str.strip().str.upper().map(PUBLIC_TEAM_TO_ENGINE_TEAM)
            df["engine_team_id"] = df["engine_team_id"].where(
                df["engine_team_id"].isin(ENGINE_TEAM_IDS),
                mapped,
            )

        df["name_key"] = df["Player"].map(_norm_person_name)
        df = df[(df["engine_team_id"].isin(ENGINE_TEAM_IDS)) & (df["name_key"] != "")].copy()

        counts = df.groupby("engine_team_id")["name_key"].nunique().to_dict() if not df.empty else {}
        self._name_keys_by_team = {
            str(tid): set(g["name_key"].dropna().astype(str))
            for tid, g in df.groupby("engine_team_id")
        }
        # Official player ids (= stats player_id) where the cache carries them;
        # matching on id avoids name collisions and spelling drift.
        if "Official_ID" in df.columns:
            df["official_id"] = df["Official_ID"].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
            df.loc[df["official_id"].isin(["", "nan", "None"]), "official_id"] = ""
            df["official_id"] = df["official_id"].map(lambda x: x.zfill(6) if x.isdigit() else x)
        else:
            df["official_id"] = ""
        self._id_to_key_by_team = {
            str(tid): {r.official_id: r.name_key for r in g.itertuples() if r.official_id}
            for tid, g in df.groupby("engine_team_id")
        }

        # Official row lookup by team + normalized player name.
        # This is used to make the current roster cache authoritative for
        # position/team identity in upcoming-game depth charts. Without this,
        # matched players keep their historical stat-row position (for example,
        # a player listed as SSDM in current_rosters.csv can still display as M
        # if his latest historical game row used M).
        self._info_by_team_key: Dict[str, Dict[str, Dict[str, object]]] = {}
        for tid, g in df.groupby("engine_team_id"):
            team_map: Dict[str, Dict[str, object]] = {}
            for _, rr in g.iterrows():
                nk = str(rr.get("name_key", ""))
                if not nk:
                    continue
                official_pos = _norm_pos(str(rr.get("Position", "M")))
                team_map[nk] = {
                    "official_player_name": str(rr.get("Player", "")).strip(),
                    "official_first_name": str(rr.get("First_Name", "")).strip(),
                    "official_last_name": str(rr.get("Last_Name", "")).strip(),
                    "official_position": official_pos,
                    "official_team_id": str(rr.get("engine_team_id", tid)).strip().upper(),
                    "official_team_name": str(rr.get("Team", "")).strip(),
                    "official_team_code": str(rr.get("Team_Code", "")).strip().upper(),
                    "official_position_group": str(rr.get("Position_Group", "")).strip(),
                    "official_jersey": rr.get("Jersey", ""),
                    "official_image_slug": str(rr.get("Image_Slug", "")).strip(),
                    "official_image_url": str(rr.get("Image_URL", "")).strip(),
                    "official_roster_source_url": str(rr.get("Page_URL", "")).strip(),
                }
            self._info_by_team_key[str(tid)] = team_map

        self.df = df
        self.available = bool(len(df) >= 100 and len(self._name_keys_by_team) >= 8)
        self.status = {
            "available": self.available,
            "reason": "loaded" if self.available else "Roster cache loaded but failed minimum validation.",
            "total_players": int(len(df)),
            "teams": {k: int(v) for k, v in counts.items()},
        }

    def team_name_keys(self, team_id: str) -> set:
        return self._name_keys_by_team.get(str(team_id).upper(), set())

    def team_info_map(self, team_id: str) -> Dict[str, Dict[str, object]]:
        """Return {normalized_player_name: official roster metadata} for one team."""
        return self._info_by_team_key.get(str(team_id).upper(), {})

    def team_roster_frame(self, team_id: str) -> pd.DataFrame:
        """Return official current roster rows for one engine team id."""
        if self.df.empty:
            return pd.DataFrame()
        team_id = str(team_id).upper()
        return self.df[self.df["engine_team_id"].astype(str).str.upper() == team_id].copy()

    def build_placeholder_rows(self, team_id: str, existing_rows: pd.DataFrame) -> pd.DataFrame:
        """
        Build low-usage placeholder projection rows for official-roster players
        who do not yet have historical PLL stat rows in the warehouse.

        This keeps the depth chart aligned to the current official roster while
        avoiding aggressive projections for rookies/new additions with no PLL
        sample. Users can manually raise usage/rating sliders when news implies
        a real role.
        """
        official = self.team_roster_frame(team_id)
        if official.empty:
            return pd.DataFrame()

        existing_keys = set()
        if existing_rows is not None and not existing_rows.empty and "full_name" in existing_rows.columns:
            existing_keys = set(existing_rows["full_name"].map(_norm_person_name).dropna().astype(str))

        rows: List[Dict[str, object]] = []
        for _, r in official.iterrows():
            player_name = str(r.get("Player", "")).strip()
            name_key = _norm_person_name(player_name)
            if not player_name or not name_key or name_key in existing_keys:
                continue

            pos = _norm_pos(str(r.get("Position", "M")))
            pos_defaults = POS_DEFAULTS.get(pos, POS_DEFAULTS["M"])
            safe_key = re.sub(r"[^a-z0-9]+", "_", name_key).strip("_")

            # Low default usage prevents unknown/new current-roster players from
            # stealing too much projection volume before the user sets a role.
            default_usage = 0.30 if pos in {"A", "M", "FO", "G"} else 0.20

            rows.append({
                "player_id": f"current_{team_id}_{safe_key}",
                "full_name": player_name,
                "first_name": str(r.get("First_Name", "")),
                "last_name": str(r.get("Last_Name", "")),
                "team_id": str(team_id).upper(),
                "team_name": str(r.get("Team", "")),
                "position": pos,
                "position_norm": pos,
                "pos_norm": pos,
                "games_played": 0,
                "season": date.today().year,
                "game_number": 0,
                "game_date_utc": pd.Timestamp.now(tz="UTC"),
                "usage_multiplier": default_usage,
                "synthetic_current_roster": 1,
                "share_goals_ewm": pos_defaults.get("goals_share", 0.03) * 0.35,
                "share_assists_ewm": pos_defaults.get("assists_share", 0.03) * 0.35,
                "share_shots_ewm": pos_defaults.get("shots_share", 0.03) * 0.35,
                "career_goals_pg": 0.0,
                "career_assists_pg": 0.0,
                "career_shots_pg": 0.0,
                "sog_rate_ewm": LG_SOG_RATE,
                "shot_pct_ewm": LG_SHOT_PCT,
                "two_pt_rate_ewm": LG_2PT_RATE,
                "ground_balls_ewm": pos_defaults.get("gb_pg", 1.0),
                "turnovers_ewm": pos_defaults.get("to_pg", 0.5),
                "caused_turnovers_ewm": pos_defaults.get("cto_pg", 0.2),
                "zero_rate_goals": ZERO_RATE.get(f"{pos}_goals", 0.75),
                "zero_rate_assists": ZERO_RATE.get(f"{pos}_assists", 0.80),
                "bayes_fo_pct": LG_FO_PCT,
                "bayes_save_pct": LG_SAVE_PCT,
                "saves_ewm": LG_SAVES if pos == "G" else 0.0,
                "fo_wins_ewm": LG_FOS_PER_GAME * 0.5 if pos == "FO" else 0.0,
            })

        return pd.DataFrame(rows)

    def filter_player_rows(self, team_id: str, roster_latest: pd.DataFrame) -> Tuple[Optional[pd.DataFrame], Dict[str, object]]:
        team_id = str(team_id).upper()
        official_keys = self.team_name_keys(team_id)
        detail: Dict[str, object] = {
            "team_id": team_id,
            "official_filter_available": self.available,
            "official_roster_count": int(len(official_keys)),
            "historical_candidate_count": int(len(roster_latest)),
            "matched_count": 0,
            "applied": False,
            "reason": "not_attempted",
        }

        if not self.available:
            detail["reason"] = self.status.get("reason", "official roster filter unavailable")
            return None, detail

        if not official_keys:
            detail["reason"] = "No official roster rows for this engine team_id."
            return None, detail

        if roster_latest.empty or "full_name" not in roster_latest.columns:
            detail["reason"] = "No historical projection candidates or missing full_name column."
            return None, detail

        tmp = roster_latest.copy()
        tmp["_name_key"] = tmp["full_name"].map(_norm_person_name)
        id_map = getattr(self, "_id_to_key_by_team", {}).get(team_id, {})
        pid = tmp["player_id"].astype(str) if "player_id" in tmp.columns else pd.Series("", index=tmp.index)
        by_id = pid.isin(set(id_map))
        # Name match only for players whose id is not on ANY team's official list
        # (so a same-named player elsewhere can't be pulled in) and only when the
        # official row for that name has no id.
        all_ids = set().union(*[set(m) for m in getattr(self, "_id_to_key_by_team", {}).values()])             if getattr(self, "_id_to_key_by_team", None) else set()
        keys_with_id = set(id_map.values())
        by_name = (~pid.isin(all_ids)) & tmp["_name_key"].isin(official_keys - keys_with_id)
        tmp.loc[by_id, "_name_key"] = pid[by_id].map(id_map)
        matched = tmp[by_id | by_name].copy()
        matched = matched.drop_duplicates("_name_key", keep="last")

        # Critical: after filtering by official roster membership, also overwrite
        # position/team display fields with the official current roster values.
        # Historical PLL stat rows can carry broad or stale positions (M vs SSDM,
        # SSDM vs M, etc.). Depth charts for current/future games should reflect
        # current_rosters.csv, not the last historical stat-row label.
        info_map = self.team_info_map(team_id)
        corrected_positions = 0
        corrected_names = 0
        for idx, rr in matched.iterrows():
            nk = str(rr.get("_name_key", ""))
            info = info_map.get(nk, {})
            if not info:
                continue

            official_pos = _norm_pos(str(info.get("official_position", "M")))
            old_pos = _norm_pos(str(rr.get("pos_norm", rr.get("position_norm", rr.get("position", "M")))))
            if official_pos != old_pos:
                corrected_positions += 1

            # Set every position field because _project_player() checks pos_norm
            # first, then position_norm, then position.
            matched.at[idx, "position"] = official_pos
            matched.at[idx, "position_norm"] = official_pos
            matched.at[idx, "pos_norm"] = official_pos
            matched.at[idx, "official_position"] = official_pos
            matched.at[idx, "official_position_group"] = info.get("official_position_group", "")

            # Also make team/display metadata current-roster authoritative.
            matched.at[idx, "team_id"] = str(team_id).upper()
            if info.get("official_team_name"):
                matched.at[idx, "team_name"] = info.get("official_team_name")
            if info.get("official_player_name"):
                corrected_names += int(str(rr.get("full_name", "")).strip() != str(info.get("official_player_name", "")).strip())
                matched.at[idx, "full_name"] = info.get("official_player_name")
            if info.get("official_first_name"):
                matched.at[idx, "first_name"] = info.get("official_first_name")
            if info.get("official_last_name"):
                matched.at[idx, "last_name"] = info.get("official_last_name")

            matched.at[idx, "official_team_code"] = info.get("official_team_code", "")
            matched.at[idx, "official_jersey"] = info.get("official_jersey", "")
            matched.at[idx, "official_image_slug"] = info.get("official_image_slug", "")
            matched.at[idx, "official_roster_source_url"] = info.get("official_roster_source_url", "")
            matched.at[idx, "official_roster_match"] = 1

        matched = matched.drop(columns=["_name_key"], errors="ignore").copy()

        detail["matched_count"] = int(len(matched))
        detail["official_position_corrections"] = int(corrected_positions)
        detail["official_name_corrections"] = int(corrected_names)
        # Use a deliberately low threshold because rookies/new adds may not have historical PLL stats yet.
        min_needed = min(8, max(4, int(len(official_keys) * 0.25)))
        if len(matched) >= min_needed:
            detail["applied"] = True
            detail["reason"] = "official_current_roster_csv"
            return matched, detail

        detail["reason"] = f"Only matched {len(matched)} current roster players; minimum needed is {min_needed}."
        return None, detail


# ---------------------------------------------------------------------------
# GamedayRosterFilter
# ---------------------------------------------------------------------------

def _gameday_roster_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "data" / "reference_tables" / "gameday_rosters"


# PLL's OFFICIAL week numbering (used by the gameday-rosters API and the cached
# gameday_{year}_week{NN}.csv filenames) INCLUDES the All-Star week, but the
# All-Star Game is not in the regular-season schedule parquet. So clustering the
# schedule into weekends undercounts by one for every week after All-Star. The
# value is the 1-based schedule-weekend index from/at which to add +1 to reach
# the official week. Kept in sync with pll_gameday_roster_cache.ALLSTAR_AFTER_WEEKEND.
_ALLSTAR_AFTER_WEEKEND: Dict[int, int] = {2026: 7}


def _build_schedule_week_map(year: int = 2026) -> Dict[int, Dict]:
    """
    Build {pll_week: {first_date, last_date}} from the schedule parquet.
    Groups games into weekends (gap > 4 days = new weekend) then ranks them,
    shifting past the phantom All-Star week so the keys match the OFFICIAL PLL
    week numbers used in the gameday CSV filenames.
    Used by _pll_week_from_date to map a game date to its correct PLL week.
    Cached at module level after first call to avoid repeated parquet reads.
    """
    parquet = Path(__file__).resolve().parents[1] / "data" / "curated_data" / "all_requested_seasons" / "game_schedule_all.parquet"
    if not parquet.exists():
        return {}
    try:
        df = pd.read_parquet(str(parquet))
        df = df[df["season"] == year].copy()
        if df.empty:
            return {}
        df["_date"] = pd.to_datetime(df["game_date_guess"], utc=True, errors="coerce").dt.date
        df = df.dropna(subset=["_date"]).sort_values("_date").reset_index(drop=True)
        dates = df["_date"].tolist()
        wid, ids = 0, [0]
        for i in range(1, len(dates)):
            if (dates[i] - dates[i - 1]).days > 4:
                wid += 1
            ids.append(wid)
        df["_wid"] = ids
        shift_from = _ALLSTAR_AFTER_WEEKEND.get(year)
        result: Dict[int, Dict] = {}
        for wid, grp in df.groupby("_wid"):
            weekend_index = int(wid) + 1  # 1-based weekend index
            official_week = (weekend_index + 1
                             if shift_from is not None and weekend_index >= shift_from
                             else weekend_index)
            gdates = sorted(grp["_date"].unique().tolist())
            result[official_week] = {"first_date": gdates[0], "last_date": gdates[-1]}
        return result
    except Exception:
        return {}

_SCHEDULE_WEEK_MAP_CACHE: Dict[int, Dict[int, Dict]] = {}


def _pll_week_from_date(game_date: Optional[str], year: int = 2026) -> Optional[int]:
    """
    Map a game date to its PLL week number using the committed schedule.
    A game date matches a week if it falls within that week's date range.
    Falls back to a calendar heuristic if the schedule parquet is unavailable.
    """
    if not game_date:
        return None
    try:
        gd = pd.to_datetime(game_date, utc=True, errors="coerce")
        if pd.isna(gd):
            return None
        gd_date = gd.date()

        global _SCHEDULE_WEEK_MAP_CACHE
        if year not in _SCHEDULE_WEEK_MAP_CACHE:
            _SCHEDULE_WEEK_MAP_CACHE[year] = _build_schedule_week_map(year)
        week_map = _SCHEDULE_WEEK_MAP_CACHE.get(year, {})

        if week_map:
            for week_num in sorted(week_map.keys()):
                info = week_map[week_num]
                # Allow ±1 day tolerance for timezone edge cases
                from datetime import timedelta
                if info["first_date"] - timedelta(days=1) <= gd_date <= info["last_date"] + timedelta(days=1):
                    return week_num
            return None  # date outside the known schedule

        # Fallback: calendar heuristic
        season_start = date(year, 4, 26)
        if gd_date < season_start:
            return None
        days_in = (gd_date - season_start).days
        return max(1, min(14, 1 + days_in // 7))
    except Exception:
        return None


class GamedayRosterFilter:
    """
    Applies an official PLL gameday roster for a specific game.

    Priority rules:
    - Loaded from data/reference_tables/gameday_rosters/gameday_{year}_week{week:02d}.csv
    - Matched strictly by home_team_id AND away_team_id to prevent a gameday
      roster from one matchup bleeding into a different matchup on the same week.
    - Only applied for current/future games (not historical backtests).
    - If no gameday CSV exists for the game's week, or if the game is not found
      in the CSV, returns available=False and the caller falls through to
      CurrentRosterFilter then historical fallback.
    - gameday_latest.csv is intentionally NOT used as a fallback to prevent
      last week's gameday roster from polluting future-game projections.
    """

    def __init__(
        self,
        home_team_id: str,
        away_team_id: str,
        game_date: Optional[str] = None,
        year: int = 2026,
    ):
        self.home_team_id = str(home_team_id).upper()
        self.away_team_id = str(away_team_id).upper()
        self.game_date = game_date
        self.year = year
        self.available = False
        self.week: Optional[int] = None
        self.source_path: str = ""
        self._filter_by_team: Dict[str, CurrentRosterFilter] = {}
        self.status: Dict[str, object] = {"available": False, "reason": "not_loaded"}
        self._load()

    def _load(self) -> None:
        week = _pll_week_from_date(self.game_date, self.year)
        self.week = week
        if week is None:
            self.status = {"available": False, "reason": "could_not_determine_week_from_game_date"}
            return

        gameday_dir = _gameday_roster_dir()
        path = gameday_dir / f"gameday_{self.year}_week{week:02d}.csv"

        if not path.exists():
            self.status = {
                "available": False,
                "reason": f"no_gameday_csv_for_week_{week}",
                "path_checked": str(path),
            }
            return

        try:
            df = pd.read_csv(path)
        except Exception as exc:
            self.status = {"available": False, "reason": f"read_error: {exc}"}
            return

        # Filter to only the rows for THIS specific matchup.
        # This is the critical guard: prevents week-N gameday roster from
        # applying to a different week-N game (multiple games share a week).
        if "home_team_id" in df.columns and "away_team_id" in df.columns:
            mask = (
                (df["home_team_id"].astype(str).str.upper() == self.home_team_id) &
                (df["away_team_id"].astype(str).str.upper() == self.away_team_id)
            )
            game_df = df[mask].copy()
        else:
            # CSV has no game-ID columns — filter by team membership only
            team_mask = df["team_id"].astype(str).str.upper().isin(
                {self.home_team_id, self.away_team_id}
            )
            game_df = df[team_mask].copy()

        if game_df.empty:
            self.status = {
                "available": False,
                "reason": f"gameday_week_{week}_exists_but_this_matchup_not_found",
                "path": str(path),
                "week": week,
                "matchup": f"{self.away_team_id}@{self.home_team_id}",
            }
            return

        # Rename columns so CurrentRosterFilter can consume this DataFrame.
        # gameday CSVs use player_name; CurrentRosterFilter expects Player.
        rename_map = {
            "player_name": "Player",
            "first_name":  "First_Name",
            "last_name":   "Last_Name",
            "team_id":     "Team_ID",
            "team_name":   "Team",
            "team_code":   "Team_Code",
            "position":    "Position",
        }
        game_df = game_df.rename(columns={k: v for k, v in rename_map.items() if k in game_df.columns})

        # Only keep active players (rosterStatus = Active)
        if "is_active" in game_df.columns:
            game_df = game_df[game_df["is_active"].astype(str).str.lower().isin(
                ("true", "1", "yes", "active")
            )].copy()

        # Build one CurrentRosterFilter per team using the gameday data.
        # CurrentRosterFilter.available normally requires >= 100 players across all 8 teams,
        # which a single-game gameday slice never satisfies. Force available=True after
        # construction because the data is already filtered and validated above.
        for tid in [self.home_team_id, self.away_team_id]:
            team_rows = game_df[
                game_df.get("Team_ID", game_df.get("team_id", pd.Series(dtype=str)))
                .astype(str).str.upper() == tid
            ].copy() if "Team_ID" in game_df.columns else game_df.copy()

            if not team_rows.empty:
                flt = CurrentRosterFilter(team_rows)
                if flt._name_keys_by_team:
                    flt.available = True
                    self._filter_by_team[tid] = flt

        if not self._filter_by_team:
            self.status = {
                "available": False,
                "reason": "gameday_roster_loaded_but_no_valid_team_filters_built",
                "week": week,
                "rows": len(game_df),
            }
            return

        self.source_path = str(path)
        self.available = True
        self.status = {
            "available": True,
            "reason": "gameday_roster_csv",
            "week": week,
            "path": str(path),
            "matchup": f"{self.away_team_id}@{self.home_team_id}",
            "total_rows": len(game_df),
            "teams_loaded": list(self._filter_by_team.keys()),
        }
        logger.info(
            "GamedayRosterFilter loaded: %s @ %s week=%d rows=%d",
            self.away_team_id, self.home_team_id, week, len(game_df),
        )

    def get_filter_for_team(self, team_id: str) -> Optional[CurrentRosterFilter]:
        """Return a CurrentRosterFilter-compatible object for one team, or None."""
        return self._filter_by_team.get(str(team_id).upper())


# ---------------------------------------------------------------------------
# Math helpers
# ---------------------------------------------------------------------------

def _nan(x, default: float = 0.0) -> float:
    if x is None:
        return default
    try:
        v = float(x)
        return v if np.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def _safe_div(n: float, d: float, fill: float = 0.0) -> float:
    if not d or not np.isfinite(d):
        return fill
    return float(n / d) if np.isfinite(n) else fill


def _season_w(season: int, current: int) -> float:
    return float(0.5 ** ((current - season) / SEASON_HALFLIFE))


def _ewm_shift(series: pd.Series, halflife: int) -> pd.Series:
    """Leakage-safe EWM: shift before smoothing. Missing games (stat not tracked,
    or no denominator) are skipped rather than counted as zero."""
    return series.shift(1).ewm(halflife=halflife, min_periods=1, ignore_na=True).mean()


def _nan_rate(num: pd.Series, den: pd.Series) -> pd.Series:
    """num/den per game, NaN where the denominator is 0 or missing (a game with no
    shots has no shot%; it is not a 0% game)."""
    num = pd.to_numeric(num, errors="coerce")
    den = pd.to_numeric(den, errors="coerce")
    return (num / den.where(den > 0)).astype(float)


ANCHOR_FLAG = "_is_next_game_anchor"


def add_next_game_anchors(df: pd.DataFrame, key: str, keep_cols: Sequence[str]) -> pd.DataFrame:
    """Append one stat-less row per `key` (team or player) after its last game.

    Every rating is built from shift(1) — game N sees games 0..N-1 — so the row of
    the last COMPLETED game never contains that game. Retrieval used to read that
    row, leaving every projection one game behind (the most recent result, the
    single most informative one, was ignored). The anchor row's shifted values
    cover all completed games; retrieval reads it. Anchors carry identity columns
    only, are dated just after the entity's last game, and are excluded from model
    fitting (they have no target).
    """
    if df.empty:
        return df
    s = df.sort_values([c for c in ("season", "game_date_utc", "game_number") if c in df.columns])
    last = s.groupby(key, sort=False).tail(1)
    anc = last[[c for c in keep_cols if c in last.columns]].copy()
    if "game_number" in anc.columns:
        anc["game_number"] = pd.to_numeric(anc["game_number"], errors="coerce") + 0.5
    if "game_date_utc" in anc.columns:
        gd = pd.to_datetime(anc["game_date_utc"], utc=True, errors="coerce")
        anc["game_date_utc"] = gd + pd.Timedelta(hours=1)
    anc["game_id"] = anc[key].astype(str) + "__next"
    anc[ANCHOR_FLAG] = 1
    out = pd.concat([df.assign(**{ANCHOR_FLAG: 0}), anc], ignore_index=True, sort=False)
    return out


def _rolling_stat(series: pd.Series, window: int = 10) -> pd.Series:
    """Shift-safe expanding-window rolling stat."""
    return series.shift(1).expanding(min_periods=1)


def _safe_div_s(num: pd.Series, den: pd.Series) -> pd.Series:
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(den > 0, num / den, 0.0)
    return pd.Series(out, index=num.index).fillna(0.0)


def _nearest_half(v: float) -> float:
    return round(v * 2.0) / 2.0


def _bayesian_rate(s: float, n: float, a: float = 2.0, b: float = 2.0) -> float:
    denom = n + a + b
    if denom <= 0:
        return a / (a + b)
    return float((s + a) / denom)


def _negbinom_params(mu: float, phi: float) -> Tuple[float, float]:
    # numpy's negative_binomial accepts a real shape n > 0, so phi is used as-is:
    # mean = mu and variance = mu + mu^2/phi exactly. (It used to round phi to an
    # integer >= 1, which kept the mean but changed the variance, e.g. phi 0.4 -> 1.)
    mu = max(mu, 0.01)
    n = max(float(phi), 0.1)
    p = n / (mu + n)
    return n, min(max(p, 1e-6), 1 - 1e-6)


def _var_index_to_phi(var_index: float, mu: float) -> float:
    """Convert a user 'dispersion index' (variance/mean ratio) to a NegBin phi.

    var/mean = 1 + mu/phi  ⇒  phi = mu / (var_index - 1). A var_index of 1.0 is
    Poisson (steadiest); higher = fatter tails (more boom/bust) = higher X+
    prices, with the MEAN unchanged. Clamped to a sane band so extreme values
    can't destabilise the sim.
    """
    vi = min(max(float(var_index), 1.01), 3.0)
    mu = max(mu, 0.05)
    phi = mu / (vi - 1.0)
    return min(max(phi, 0.3), 500.0)


def _cap_zero_rate(zero_prob: float, mu: float,
                   slack: float = ZERO_RATE_POISSON_SLACK) -> float:
    """Clamp a zero rate to what is consistent with the projected mean.

    ``ZERO_RATE`` priors are measured across a whole position, but props are only
    offered on the highest-usage players in it. A mixture of low- and high-usage
    players has a much higher zero rate than any individual member, so applying
    the pooled prior to a front-line player overstates his chance of being blanked
    and underprices his over.

    The mean itself bounds the zero rate: a player projected for ``mu`` events has
    a Poisson-implied floor of ``exp(-mu)``, and real counts here sit close to it
    (measured on offered players, observed P(0) is within 0.04 of ``exp(-mu)`` for
    A/M goals and assists alike). ``slack`` allows genuine overdispersion above
    that floor while blocking the contradiction of, say, a 1.5-goal projection
    carrying a 40% shutout probability.

    Only ever lowers a rate; sparse and low-usage players keep their priors.
    """
    mu = max(float(mu), 0.0)
    if mu <= 0.0:
        return float(zero_prob)
    ceiling = min(math.exp(-mu) + slack, 0.99)
    return float(min(float(zero_prob), ceiling))


def _solve_excess_zero(mu: float, phi: float, target_p0: float) -> float:
    """Excess zero mass such that a ZINB's TOTAL P(0) equals ``target_p0``.

    A NegBin already places mass at zero, so feeding a measured zero rate
    straight into a zero-inflated draw double-counts it:

        P(0) = z + (1 - z) * P_nb(0)   >   z

    The mean is unaffected (the ``mu / (1 - z)`` inflation compensates for it),
    which is why this error is invisible to bias/MAE checks and only shows up in
    the priced probability. Measured on 2026 weeks 8-12, assists were priced at
    35.0% to go over 0.5 when the true rate was 52.3% — a 17-point gap that
    traced entirely to this stacking.

    Inverts the relation by bisection: P(0) is monotonically increasing in z, so
    60 halvings reach machine precision. Returns 0.0 when the NegBin alone
    already meets or exceeds the target, in which case no inflation belongs in
    the draw at all and the raw NegBin is the correct distribution.
    """
    mu = max(mu, 0.01)
    target_p0 = min(max(float(target_p0), 0.0), 0.999)
    nb_n, nb_p = _negbinom_params(mu, phi)
    if nb_p ** nb_n >= target_p0:
        return 0.0
    lo, hi = 0.0, 0.999
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        n_i, p_i = _negbinom_params(mu / max(1.0 - mid, 0.01), phi)
        if mid + (1.0 - mid) * (p_i ** n_i) < target_p0:
            lo = mid
        else:
            hi = mid
    return lo


def _draw_goalie_saves(rng: np.random.Generator, mu: float, phi: float, n: int,
                       partial_prob: float = P_GOALIE_PARTIAL_GAME) -> np.ndarray:
    """Draw saves as playing time first, then saves conditional on it.

    ``mu`` is the projected saves for the start, which already averages over
    playing time (``LG_STARTER_SF_PER_OPP_SOG`` embeds the mean backup share).
    So the full-game rate is recovered by dividing out ``E[share]`` before the
    share is redrawn; the mixture mean then returns to ``mu`` by construction and
    the projection does not move — only the shape does.

    Without this, every start is simulated at the average share and a pulled or
    relieved goalie is impossible. That understates the low tail precisely where
    a market-selection payout lives: at ``phi=120`` the model puts 0.05% on two
    saves or fewer, against 1.19% observed. The dispersion constant is not the
    problem and is left alone — full appearances run var/mean 0.88 against the
    1.10 ``phi=120`` implies, so widening it would break the common case.

    ``partial_prob=0.0`` disables the mixture and returns a plain NegBin draw,
    used when a caller has stated the dispersion explicitly.
    """
    mu = max(float(mu), 0.01)
    partial_prob = min(max(float(partial_prob), 0.0), 1.0)
    if partial_prob <= 0.0:
        nb_n, nb_p = _negbinom_params(mu, phi)
        return rng.negative_binomial(nb_n, nb_p, n).astype(float)

    alpha, beta = GOALIE_PARTIAL_SHARE_BETA
    mean_partial_share = alpha / (alpha + beta)
    expected_share = (1.0 - partial_prob) + partial_prob * mean_partial_share
    mu_full = mu / max(expected_share, 0.01)

    share = np.where(rng.random(n) < partial_prob, rng.beta(alpha, beta, n), 1.0)
    # Vectorised _negbinom_params: n is the shape (constant across draws, since
    # phi is per-goalie) and p varies with each draw's mean. Same algebra as the
    # scalar helper, so the per-draw NegBin mean is exactly mu_full * share.
    nb_n = max(int(round(max(phi, 0.1))), 1)
    per_draw_mu = np.maximum(mu_full * share, 0.01)
    nb_p = np.clip(nb_n / (per_draw_mu + nb_n), 1e-6, 1 - 1e-6)
    return rng.negative_binomial(nb_n, nb_p).astype(float)


def _condition_to_team_total(
    rng: np.random.Generator,
    player_draws: List[np.ndarray],
    team_draws: np.ndarray,
    weights: Sequence[float],
) -> List[np.ndarray]:
    """Reconcile per-player counts to a team total by moving whole events.

    Every player's draw must add up to the team's own draw in each simulation,
    since a teammate's goal is the same goal. The obvious way to enforce that is
    to rescale — ``round(draw * team_total / sum_of_draws)`` — and that is what
    this engine did. It has two flaws, and the second is expensive:

    1. **It rarely hits the target.** Rounding each player independently lands on
       the exact team total in only ~50% of sims, so the constraint the step
       exists to enforce is half-enforced.
    2. **Zero is an absorbing state, so it manufactures zeros.** ``0 * scale`` is
       zero for every scale, but a player who drew one goal loses it whenever
       ``scale < 0.5``. Mass therefore flows into zero and never back out. On a
       200k-draw six-player field this added 4-7 points of zero mass at every
       projection level, pushing fair P(Over) on a 0.5 line 5-7 points BELOW the
       Poisson floor at the player's own mean — i.e. the price contradicted the
       projection behind it. It is the same defect as the zero-inflation
       double-count (see :func:`_solve_excess_zero`) arriving by a different
       route, and equally invisible to a mean-based check: the team total is
       conserved, so bias and MAE both look clean.

    So reconcile additively instead. Compute the shortfall between the team draw
    and the sum of the player draws, then transfer that many whole events:
    surplus is removed from players who have events (weighted by how many they
    have), shortfall is added (weighted by ``weights``, normally projected mean).
    Adding is the branch that lets a zero become a one, which is exactly what the
    multiplicative version could never do.

    When the sums already agree this is the identity, so a player's marginal is
    left alone rather than perturbed by a scale near 1.0.

    Args:
        rng: generator, used for the weighted picks.
        player_draws: one array of counts per player, all the same length.
        team_draws: the team's own draw, same length; rounded and floored at 0.
        weights: relative propensity to receive an added event, per player.
            Non-positive or degenerate weights fall back to uniform.

    Returns:
        New arrays in the same order. The originals are not modified.
    """
    if not player_draws:
        return []
    n = len(player_draws[0])
    k = len(player_draws)
    counts = np.stack([np.asarray(d, dtype=float) for d in player_draws])

    target = np.round(np.asarray(team_draws, dtype=float)).clip(min=0)
    diff = np.rint(target - counts.sum(axis=0)).astype(np.int64)

    w = np.asarray(weights, dtype=float)
    if w.shape[0] != k or not np.all(np.isfinite(w)) or w.sum() <= 0:
        w = np.ones(k)
    w = np.maximum(w, 1e-9)
    w = w / w.sum()

    # Loop over the transfer budget rather than over sims: the two sums differ by
    # only a few events, and each pass handles every sim at once. Bounded by
    # MAX_TRANSFER_PASSES so a pathological team draw cannot hang the sim.
    MAX_TRANSFER_PASSES = 64
    for _ in range(min(int(np.abs(diff).max(initial=0)), MAX_TRANSFER_PASSES)):
        if not diff.any():
            break

        add_idx = np.flatnonzero(diff > 0)
        if add_idx.size:
            pick = rng.choice(k, size=add_idx.size, p=w)
            counts[pick, add_idx] += 1.0
            diff[add_idx] -= 1

        rem_idx = np.flatnonzero(diff < 0)
        if rem_idx.size:
            have = counts[:, rem_idx]
            tot = have.sum(axis=0)
            ok = tot > 0
            if ok.any():
                sub = rem_idx[ok]
                # Weighted pick per sim by inverse CDF: a player is chosen in
                # proportion to the events they actually hold, so we never try to
                # take an event from someone at zero.
                cdf = np.cumsum(have[:, ok] / tot[ok], axis=0)
                u = rng.random(sub.size)
                pick = (cdf < u).sum(axis=0).clip(0, k - 1)
                counts[pick, sub] -= 1.0
                diff[sub] += 1
            # A sim with nothing left to remove cannot reach a lower target. Stop
            # trying: this is the same floor the multiplicative version hits, and
            # it only occurs when the team draw is below the field's minimum.
            diff[rem_idx[~ok]] = 0

    return [counts[i] for i in range(k)]


def _draw_thinned(
    rng: np.random.Generator,
    parent: np.ndarray,
    rate: float,
    var_index: Optional[float] = None,
) -> np.ndarray:
    """Draw a sub-count of ``parent`` by thinning, preserving ``rate * E[parent]``.

    For a stat that is a strict subset of another — a shot on goal *is* a shot —
    the sub-count must be drawn **conditionally on the parent draw**, not drawn
    independently and then clipped to it.

    The engine previously did the latter::

        sog = np.minimum(_nb(proj_sog, "sog"), shots_draw)

    which is wrong for a reason that is easy to miss: **the minimum of two
    independent draws sits below both of their means.** Clipping only ever removes
    mass, and it removes it whenever the shots draw happens to come in low, which
    for a 4-shot player is often. The damage scales inversely with volume, because
    a low-volume player's two draws overlap more:

        proj_shots  proj_sog  mean actually returned   loss
              6.00     3.780                   3.287   -13.0%
              4.50     2.835                   2.361   -16.7%
              2.50     1.575                   1.154   -26.7%
              1.50     0.945                   0.588   -37.7%

    On the 430 graded SOG props this is visible directly: projections ran 0.788x
    actual while every other stat sat within 5% of 1.0, and SOG carried a +16.3
    point calibration gap — the second worst market on the book. It also made the
    displayed number disagree with the priced one, since the UI shows the clean
    pre-clamp ``proj_sog`` (see pages/3_Player_Props.py) while the price came from
    the clipped distribution.

    Thinning fixes it exactly: draw ``Binomial(parent, rate)``, so every SOG is one
    of that sim's shots by construction. ``E[Binomial(N, r)] = r * E[N]``, so the
    mean is preserved for free rather than corrected after the fact, and the
    ``sog <= shots`` invariant holds in every sim instead of being imposed.

    The data says thinning is also the right *model*, not just the convenient one.
    Measured on 4,315 player-games, the realized SOG rate is flat in shot volume —
    0.596 / 0.634 / 0.619 / 0.627 / 0.634 across shots buckets 1-2, 2-3, 3-4, 4-6,
    6+ — which is what a constant per-shot probability predicts. Within-player
    season SOG is also *under*-dispersed (var/mean 0.927 pooled over 443
    player-seasons), so an independent NegBin was the wrong shape regardless of
    the clipping.

    ``var_index`` keeps the user's per-player dispersion override working. A plain
    binomial is the steadiest possible shape and cannot widen on request, so the
    per-shot probability itself is drawn from a Beta with the same mean, which
    widens the result without moving it (a Beta-binomial). Solving for the Beta
    variance ``s2`` that hits a target var/mean ``vi``, using
    ``Var(S) = E[N](r - r^2 - s2) + (Var(N) + E[N]^2) s2 + r^2 Var(N)``:

        s2 = (r*E[N]*(vi - 1 + r) - r^2*Var(N)) / (Var(N) + E[N]^2 - E[N])

    Verified against simulation to within 0.005 of the requested var/mean across
    ``vi`` 1.05-2.0, with the mean held to 0.005 throughout. Requests below the
    binomial's natural floor clamp to it, which is the honest answer: a subset
    count cannot be steadier than one draw per parent event.

    Args:
        rng: generator.
        parent: the containing count per sim (shots). Non-integer input is floored.
        rate: expected share of the parent, clamped to [0, 1].
        var_index: optional target variance/mean. ``None`` uses a plain binomial.

    Returns:
        A float array of the same length as ``parent``, elementwise ``<= parent``.
    """
    par = np.maximum(np.asarray(parent, dtype=float), 0.0)
    n_par = par.astype(np.int64)
    r = min(max(float(rate), 0.0), 1.0)
    if r <= 0.0:
        return np.zeros(len(par), dtype=float)
    if r >= 1.0:
        return par.copy()

    p = r
    if var_index is not None:
        m_s = float(par.mean())
        v_s = float(par.var())
        den = v_s + m_s * m_s - m_s
        if den > 1e-9 and m_s > 0.0:
            vi = min(max(float(var_index), 1.01), 3.0)
            s2 = (r * m_s * (vi - 1.0 + r) - r * r * v_s) / den
            # A Beta on [0,1] with mean r cannot exceed variance r(1-r); stay just
            # inside so the concentration stays positive and finite.
            s2 = min(max(s2, 0.0), r * (1.0 - r) * 0.999)
            if s2 > 1e-9:
                k = r * (1.0 - r) / s2 - 1.0
                if k > 1e-6:
                    p = rng.beta(r * k, (1.0 - r) * k, len(par))

    return rng.binomial(n_par, p).astype(float)


def _trunc_normal_sample(rng: np.random.Generator, mu: float, sigma: float, n: int,
                          lo: float = 0.0) -> np.ndarray:
    """Sample from Normal(mu, sigma), clipped (censored) below at lo. Team goal means are
    ~10+ with sigma ~3, so the mass below 0 is negligible and clipping vs truncating
    does not move the mean."""
    raw = rng.normal(mu, max(sigma, 0.5), n)
    raw = np.maximum(raw, lo)
    return raw


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class TeamProjection:
    team_id: str
    team_name: str
    proj_goals: float
    proj_scores: float
    proj_shots: float
    proj_sog: float
    proj_faceoff_wins: float
    proj_faceoff_pct: float
    proj_saves: float
    proj_shots_faced: float
    proj_save_pct: float
    proj_turnovers: float
    proj_caused_turnovers: float
    proj_ground_balls: float
    proj_assists: float
    proj_2pt_goals: float
    proj_1pt_goals: float
    confidence: float
    model_used: str = "v3"
    off_mult: float = 1.0          # user offence lever applied in predict()


@dataclass
class PlayerProjection:
    player_id: str
    full_name: str
    team_id: str
    position: str
    proj_goals: float
    proj_1pt_goals: float
    proj_2pt_goals: float
    proj_assists: float
    proj_points: float
    proj_shots: float
    proj_sog: float
    proj_ground_balls: float
    proj_turnovers: float
    proj_caused_turnovers: float
    proj_saves: float
    proj_save_pct: float
    proj_faceoff_wins: float
    proj_faceoff_pct: float
    zero_prob_goals: float = 0.0
    zero_prob_assists: float = 0.0
    confidence: float = 0.5
    active: bool = True
    usage_multiplier: float = 1.0
    is_starter: bool = False
    clean_save_rate: float = LG_CLEAN_SAVE_RATE  # goalie consistency signal
    # Optional user overrides of the per-stat dispersion index (variance/mean).
    # None = use the model default PHI. Higher index = fatter tails = higher X+
    # prices; the mean/O-U projection is preserved. See _var_index_to_phi.
    var_index_goals: Optional[float] = None
    var_index_assists: Optional[float] = None
    var_index_shots: Optional[float] = None
    var_index_sog: Optional[float] = None
    var_index_saves: Optional[float] = None
    var_index_fo_wins: Optional[float] = None
    _fo_pct_overridden: bool = False
    _goals_overridden: bool = False    # user explicitly set share_goals_ewm or shot_pct_ewm
    _assists_overridden: bool = False  # user explicitly set share_assists_ewm / assist_conv / pass_per_touch
    _shots_overridden: bool = False    # user explicitly set share_shots_ewm / shots_per_touch
    _sog_overridden: bool = False      # user explicitly set sog_rate_ewm (pins SOG independently)
    # Pure bottom-up anchor estimates (player's OWN volume×rate, pre-reconcile),
    # used by two-way reconciliation to let the team total flex slightly toward
    # collective player evidence. 0.0 = no independent anchor for this stat.
    _goal_anchor: float = 0.0
    _assist_anchor: float = 0.0
    # Touches: proj_touches = baseline_touches × usage_multiplier. baseline_touches
    # is the player's touches_ewm (the touch count at usage 1.0), exposed so the
    # depth-chart control can be entered as a concrete projected-touches number
    # and mapped back to the usage multiplier (usage = entered_touches / baseline).
    # This is a UI reframe of usage; the projection math is unchanged.
    proj_touches: float = 0.0
    baseline_touches: float = 0.0


@dataclass
class GameSimulation:
    n_sims: int
    home_goals: np.ndarray
    away_goals: np.ndarray
    home_scores: np.ndarray
    away_scores: np.ndarray
    home_win_prob: float
    away_win_prob: float
    tie_prob: float
    expected_total: float
    spread_home: float
    total_distribution: np.ndarray
    margin_distribution: np.ndarray


@dataclass
class PlayerSimulation:
    player_id: str
    full_name: str
    stat_distributions: Dict[str, np.ndarray]
    proj_values: Dict[str, float]
    prop_lines: Dict[str, float]


@dataclass
class MarketLine:
    stat: str
    line: float
    fair_over_prob: float
    fair_under_prob: float
    over_odds: str
    under_odds: str
    juice: float
    # False when the simulation cannot support a price at this line — either too
    # few sims cleared it to estimate the tail, or the projection carries no
    # playing-time signal at all. The line is still returned (callers and the UI
    # expect a MarketLine) but it must not be published. See
    # PricingEngine.price_prop and MIN_SIM_SUPPORT.
    offerable: bool = True
    suppress_reason: str = ""


@dataclass
class GameMarket:
    home_ml: str
    away_ml: str
    home_win_prob: float
    away_win_prob: float
    spread_home: float
    spread_home_odds: str
    spread_away_odds: str
    total_line: float
    over_odds: str
    under_odds: str


@dataclass
class BacktestResult:
    n_games: int
    mae_home_goals: float
    mae_away_goals: float
    mae_total_goals: float
    rmse_total_goals: float
    brier_score: float
    correct_winner_pct: float
    mae_total_scores: float
    bias_total_goals: float
    calibration_table: pd.DataFrame
    raw_rows: List[Dict]


@dataclass
class ProjectionResult:
    game_id: str
    home_team: str
    away_team: str
    home_proj: TeamProjection
    away_proj: TeamProjection
    home_players: List[PlayerProjection]
    away_players: List[PlayerProjection]
    game_sim: GameSimulation
    home_player_sims: List[PlayerSimulation]
    away_player_sims: List[PlayerSimulation]
    game_market: GameMarket
    player_markets: Dict[str, Dict]
    generated_at: str


# ---------------------------------------------------------------------------
# Class 1: DataLoader
# ---------------------------------------------------------------------------

class DataLoader:
    _DEFAULT_RELATIVE = Path("data") / "analytics_database" / "pll_warehouse.duckdb"

    def __init__(self, db_path: Optional[str] = None):
        if db_path:
            self.db_path = Path(db_path)
        elif os.environ.get("PLL_DB_PATH"):
            self.db_path = Path(os.environ["PLL_DB_PATH"])
        else:
            self.db_path = Path(__file__).resolve().parents[1] / self._DEFAULT_RELATIVE
        if not self.db_path.exists():
            raise FileNotFoundError(f"DuckDB not found: {self.db_path}")
        logger.info("DataLoader: %s", self.db_path)

    def _conn(self) -> duckdb.DuckDBPyConnection:
        return duckdb.connect(str(self.db_path), read_only=True)

    def _competition_filter(self, con, table: str, include_postseason: bool) -> str:
        """WHERE clause that keeps regular-season rows only, unless the caller wants
        the postseason too.

        clean.team_game_stats / clean.player_game_stats carry both segments tagged
        with competition_type. Regular-season projections must see regular-season
        games only so their numbers (and the stored backtest baselines) do not move;
        playoff projections train on both.

        Warehouses built before the postseason ingest have no competition_type
        column — those tables are already regular-only, so no filter is needed.
        """
        if include_postseason:
            return ""
        try:
            cols = {
                str(r[0]).lower()
                for r in con.execute(f"DESCRIBE {table}").fetchall()
            }
        except Exception:
            return ""
        if "competition_type" not in cols:
            return ""
        return (
            " WHERE LOWER(COALESCE(CAST(competition_type AS VARCHAR),'regular')) "
            f"NOT IN ({POSTSEASON_SQL_LIST})"
        )

    def load_team_games(self, include_postseason: bool = False) -> pd.DataFrame:
        con = self._conn()
        try:
            where = self._competition_filter(con, "clean.team_game_stats_all", include_postseason)
            df = con.execute(
                f"SELECT * FROM clean.team_game_stats_all{where}"
                " ORDER BY season, game_number, team_id"
            ).df()
            # Add clean faceoff denominator and shots_faced
            # Denominators stay NaN where there is nothing to divide by: a game with
            # no faceoffs recorded has no FO%, it is not a 0% game.
            fo_den = df["faceoffs_won"] + df["faceoffs_lost"]
            df["fo_denom"] = fo_den.where(fo_den > 0)
            df["fo_pct_clean"] = df["faceoffs_won"] / df["fo_denom"]
            df["shots_faced"] = df["saves"] + df["goals_against"]
            df["save_pct_clean"] = df["saves"] / df["shots_faced"].where(df["shots_faced"] > 0)
            logger.info("Loaded %d team-game rows", len(df))
            return df
        finally:
            con.close()

    def load_player_games(self, include_postseason: bool = False) -> pd.DataFrame:
        con = self._conn()
        try:
            where = self._competition_filter(con, "clean.player_game_stats_all", include_postseason)
            df = con.execute(
                f"SELECT * FROM clean.player_game_stats_all{where}"
                " ORDER BY season, game_number, team_id, player_id"
            ).df()
            df["position_norm"] = df["position"].fillna("M").apply(_norm_pos)
            fo_den = df["faceoffs_won"].fillna(0) + df["faceoffs_lost"].fillna(0)
            df["fo_denom_p"] = fo_den.where(fo_den > 0)          # NaN = took no draws
            df["shots_faced_p"] = df["saves"].fillna(0) + df["goals_against"].fillna(0)
            logger.info("Loaded %d player-game rows", len(df))
            return df
        finally:
            con.close()

    def load_schedule(self, include_completed: bool = False) -> pd.DataFrame:
        con = self._conn()
        try:
            if include_completed:
                df = con.execute("SELECT * FROM clean.game_schedule_all").df()
            else:
                df = con.execute("""
                    SELECT * FROM clean.game_schedule_all
                    WHERE LOWER(COALESCE(event_status_label,'')) NOT IN ('final','completed')
                      AND COALESCE(CAST(event_status AS VARCHAR),'') NOT IN ('3')
                      AND season = (SELECT MAX(season) FROM clean.game_schedule_all)
                """).df()
            logger.info("Loaded %d schedule rows", len(df))
            return df
        finally:
            con.close()

    def load_team_defense(self, include_postseason: bool = False) -> pd.DataFrame:
        """Load per-season defensive stats per team for opponent context adjustment.

        The regular-only mart and its postseason-inclusive twin are separate tables
        (the mart is a season aggregate, so it cannot be filtered after the fact).
        """
        tables = ["marts.team_defense_season_stats"]
        if include_postseason:
            tables = ["marts.team_defense_season_stats_all"] + tables

        con = self._conn()
        try:
            for table in tables:
                try:
                    df = con.execute(
                        f"SELECT * FROM {table} ORDER BY season, team_id"
                    ).df()
                except Exception:
                    continue
                logger.info("Loaded %d team-defense rows from %s", len(df), table)
                return df
            logger.warning("team_defense_season_stats not available; skipping opp defense context")
            return pd.DataFrame()
        finally:
            con.close()

    def load_player_directory(self) -> pd.DataFrame:
        con = self._conn()
        try:
            return con.execute("SELECT * FROM clean.player_directory").df()
        finally:
            con.close()

    def load_current_rosters(self) -> Tuple[pd.DataFrame, Dict[str, object]]:
        return load_current_rosters_cache(self.db_path)

    def resolve_current_team(self, player_games: pd.DataFrame) -> Dict[str, str]:
        """
        Return {player_id: team_id} based on the most recent season that has data,
        preferring the current/latest season over all-time last game.

        This prevents players who appeared for Team A in 2023 but switched to Team B
        in 2025 from still showing up on Team A's 2026 roster.
        """
        if player_games.empty:
            return {}

        # Use the most recent season with data for each player
        sorted_pg = player_games.sort_values(["season", "game_number"])

        # First try: current season (max season in data)
        max_season = int(sorted_pg["season"].max())
        current_pg = sorted_pg[sorted_pg["season"] == max_season]

        # For each player in current season, get their latest team
        current_map: Dict[str, str] = {}
        if not current_pg.empty:
            latest_current = (
                current_pg.groupby("player_id")[["team_id"]].last().reset_index()
            )
            current_map = dict(zip(
                latest_current["player_id"].astype(str),
                latest_current["team_id"].astype(str),
            ))

        # For players not in current season, fall back to most recent prior season
        prior_pg = sorted_pg[sorted_pg["season"] < max_season]
        if not prior_pg.empty:
            latest_prior = (
                prior_pg.groupby("player_id")[["team_id"]].last().reset_index()
            )
            prior_map = dict(zip(
                latest_prior["player_id"].astype(str),
                latest_prior["team_id"].astype(str),
            ))
            # Only add players NOT already resolved from current season
            for pid, tid in prior_map.items():
                if pid not in current_map:
                    current_map[pid] = tid

        return current_map


# ---------------------------------------------------------------------------
# Class 2: RatingBuilder
# ---------------------------------------------------------------------------

class RatingBuilder:
    """
    Builds rich, leakage-safe per-(team|player, game) ratings.

    For each stat: mean, median, EWM (half-life tuned per stat), std, IQR.
    All computed via shift(1) so game N uses only games 0..N-1.

    Team ratings also include possession chain metrics:
        fo_pct -> top_sec -> osp -> shots -> goals
    """

    def __init__(self, team_games: pd.DataFrame, player_games: pd.DataFrame):
        self.tg = team_games.copy()
        self.pg = player_games.copy()
        for _f in (self.tg, self.pg):
            if ANCHOR_FLAG in _f.columns:
                _f.drop(columns=[ANCHOR_FLAG], inplace=True)
        self._current_season = int(team_games["season"].max()) if len(team_games) else 2026
        self._tr: Optional[pd.DataFrame] = None   # team ratings
        self._pr: Optional[pd.DataFrame] = None   # player ratings

        # League means — blend multi-year historical average with current-season
        # average. When the current season has >= 4 games played (8 team-game rows),
        # weight current season at 60% so early-season scoring trends are reflected
        # rather than anchoring entirely to multi-year averages that may not hold.
        _curr = self.tg[self.tg["season"] == self._current_season] if len(self.tg) else pd.DataFrame()
        _curr_games = len(_curr) // 2  # team-game rows → actual games
        _hist = self.tg[self.tg["season"] < self._current_season] if len(self.tg) else pd.DataFrame()

        def _lg_mean(col, fallback):
            if len(self.tg) == 0:
                return fallback
            hist_mean = float(_hist[col].mean()) if len(_hist) else fallback
            # Fix 4 (enhanced): engage at 3 games (not 4), higher early credibility.
            # 3 games=51%, 5 games=69%, 8 games=84%, 10 games=93%
            if _curr_games >= 3 and col in _curr.columns:
                curr_mean = float(_curr[col].mean())
                cred = min((_curr_games - 2) / 8.0, 1.0) * 0.93
                return cred * curr_mean + (1.0 - cred) * hist_mean
            return hist_mean

        self._lg = {
            "goals":       _lg_mean("goals", LG_GOALS),
            "shots":       _lg_mean("shots", LG_SHOTS),
            "sog":         _lg_mean("shots_on_goal", LG_SOG),
            "saves":       _lg_mean("saves", LG_SAVES),
            "shots_faced": _lg_mean("shots_faced", LG_SHOTS_FACED),
            "fo_pct":      LG_FO_PCT,
            "to":          _lg_mean("turnovers", LG_TO),
            "gb":          _lg_mean("ground_balls", LG_GB),
            "top":         LG_TOP_SEC,
            "osp":         LG_OSP,
            "touches":     LG_TEAM_TOUCHES,
        }

    # ── Team ratings ──────────────────────────────────────────────────────

    _TEAM_ID_COLS = ("season", "competition_type", "team_id", "team_name", "game_date_utc",
                     "game_number", "week")

    def build_team_ratings(self) -> pd.DataFrame:
        chunks = []
        tg = add_next_game_anchors(self.tg, "team_id", self._TEAM_ID_COLS)
        for tid, df in tg.groupby("team_id", sort=False):
            df = df.sort_values(["season", "game_number"]).reset_index(drop=True)
            chunks.append(self._team_chunk(df))
        if not chunks:
            self._tr = pd.DataFrame()
            return self._tr
        result = pd.concat(chunks, ignore_index=True).sort_values(
            ["season", "game_number", "team_id"]
        ).reset_index(drop=True)
        self._tr = result
        logger.info("Built team ratings: %d rows x %d cols", result.shape[0], result.shape[1])
        return self._tr

    def _team_chunk(self, df: pd.DataFrame) -> pd.DataFrame:
        lg = self._lg

        seasons = pd.to_numeric(df["season"], errors="coerce")
        season_start = seasons.ne(seasons.shift(1)) & seasons.shift(1).notna()

        def _stat_block(series: pd.Series, fill: float, hl: int, name: str,
                        decay: bool = True) -> pd.DataFrame:
            """mean/median/ewm/std/iqr for one stat, all leakage-safe.

            Missing games (stat not tracked, e.g. touches before 2022, or no
            denominator) are skipped — never counted as zero and never replaced by
            a constant (which faked data and shrank std/IQR). The prior `fill` is
            used only where there is no history at all. At each new season the EWM
            is pulled 25% toward the league mean so a team's prior-season form
            does not carry at full strength into a new roster.
            """
            s = pd.to_numeric(series, errors="coerce").astype(float)
            lag = s.shift(1)
            exp = lag.expanding(min_periods=1)
            ewm_s = _ewm_shift(s, hl)
            if decay:
                ewm_s = ewm_s.where(~season_start, 0.75 * ewm_s + 0.25 * fill)
            sd_floor = max(0.02 * abs(fill), 1e-3)
            return pd.DataFrame({
                f"{name}_mean":   exp.mean().fillna(fill),
                f"{name}_median": exp.median().fillna(fill),
                f"{name}_ewm":    ewm_s.fillna(fill),
                f"{name}_std":    exp.std().fillna(0.25 * abs(fill)).clip(lower=sd_floor),
                f"{name}_iqr":    (exp.quantile(0.75) - exp.quantile(0.25)).fillna(0.3 * abs(fill)).clip(lower=sd_floor),
                f"{name}_ewm_std": lag.ewm(halflife=hl, min_periods=2, ignore_na=True).std()
                                      .fillna(0.25 * abs(fill)).clip(lower=sd_floor),
            }, index=df.index)

        blocks = []

        # ── Offensive stats
        blocks.append(_stat_block(df["goals"],         lg["goals"], HL_GOALS, "goals"))
        blocks.append(_stat_block(df["shots"],         lg["shots"], HL_SHOTS, "shots"))
        blocks.append(_stat_block(df["shots_on_goal"], lg["sog"],   HL_SHOTS, "sog"))
        blocks.append(_stat_block(df["assists"],       lg["goals"] * 0.65, HL_GOALS, "assists"))

        two_pt = df["two_point_goals"] if "two_point_goals" in df.columns else pd.Series(np.nan, index=df.index)
        blocks.append(_stat_block(_nan_rate(two_pt, df["goals"]), LG_2PT_RATE, HL_GOALS, "two_pt_rate"))
        blocks.append(_stat_block(_nan_rate(df["goals"], df["shots"]), LG_SHOT_PCT, HL_SHOTS, "shot_pct"))
        blocks.append(_stat_block(_nan_rate(df["shots_on_goal"], df["shots"]), LG_SOG_RATE, HL_SHOTS, "sog_rate"))

        # ── Defensive stats
        blocks.append(_stat_block(df["goals_against"], lg["goals"], HL_GOALS, "goals_against"))
        blocks.append(_stat_block(df["shots_faced"],   lg["shots_faced"], HL_SHOTS, "shots_faced"))
        blocks.append(_stat_block(df["save_pct_clean"], LG_SAVE_PCT, HL_SHOTS, "save_pct"))
        blocks.append(_stat_block(df["saves"], lg["saves"], HL_SHOTS, "saves"))

        # ── Possession chain (not tracked before 2022: those games are skipped)
        top = pd.to_numeric(df["time_in_possession"], errors="coerce")
        blocks.append(_stat_block(top.where(top > 0), lg["top"], HL_POSS, "top_sec"))
        blocks.append(_stat_block(df["touches"], lg["touches"], HL_POSS, "touches"))
        blocks.append(_stat_block(df["total_passes"], LG_PASSES, HL_POSS, "passes"))
        blocks.append(_stat_block(df["offensive_sequence_proxy"], lg["osp"], HL_POSS, "osp"))

        blocks.append(_stat_block(df["turnovers"], lg["to"], HL_TO, "turnovers"))
        blocks.append(_stat_block(df["caused_turnovers"], 5.0, HL_TO, "caused_turnovers"))
        blocks.append(_stat_block(df["ground_balls"], lg["gb"], HL_SHOTS, "ground_balls"))

        # ── FO (highest autocorrelation = longest half-life)
        blocks.append(_stat_block(df["fo_pct_clean"], LG_FO_PCT, HL_FO, "fo_pct"))
        blocks.append(_stat_block(df["faceoffs_won"], LG_FOS_PER_GAME * 0.5, HL_FO, "fo_wins"))

        # ── Bayesian career rates (cumulative, shifted: through the previous game)
        def _bayes(num, den, a, b):
            n_ = pd.to_numeric(num, errors="coerce").fillna(0).shift(1).cumsum().fillna(0)
            d_ = pd.to_numeric(den, errors="coerce").fillna(0).shift(1).cumsum().fillna(0)
            return ((n_ + a) / (d_ + a + b)).to_numpy()

        df["bayes_fo_pct"] = _bayes(df["faceoffs_won"].where(df["fo_denom"].notna()), df["fo_denom"], 2, 2)
        df["bayes_save_pct"] = _bayes(df["saves"].where(df["shots_faced"].notna()), df["shots_faced"],
                                      SAVE_PRIOR_A, SAVE_PRIOR_B)
        df["bayes_shot_pct"] = _bayes(df["goals"], df["shots"], 4, 10)

        # ── Context
        df["games_played"] = np.arange(len(df))  # games before this row (anchor row = all completed)
        df["season_weight"] = df["season"].apply(lambda s: _season_w(int(s), self._current_season))

        # Merge all blocks efficiently
        extra = pd.concat(blocks, axis=1)
        result = pd.concat([df.reset_index(drop=True), extra.reset_index(drop=True)], axis=1)
        return result

    # ── Player ratings ────────────────────────────────────────────────────

    _PLAYER_ID_COLS = ("season", "competition_type", "team_id", "team_name", "player_id",
                       "full_name", "first_name", "last_name", "position", "position_norm",
                       "position_name", "jersey_number", "game_date_utc", "game_number", "week")

    def build_player_ratings(self) -> pd.DataFrame:
        if self.pg.empty:
            self._pr = pd.DataFrame()
            return self._pr

        pg = self.pg.copy()
        pg["game_date_utc"] = pd.to_datetime(pg["game_date_utc"], utc=True, errors="coerce")

        # Merge team totals for share computation (left join on game_id + team_id).
        # Do NOT cast to str -- astype(str) converts NaN to literal "nan" which
        # breaks valid joins. Keep native types; fill missing totals after merge.
        tg_totals = self.tg[["game_id", "team_id"] + [
            c for c in ("goals", "assists", "shots") if c in self.tg.columns
        ]].rename(columns={"goals": "team_goals", "assists": "team_assists",
                           "shots": "team_shots"}).copy()
        pg = pg.merge(tg_totals, on=["game_id", "team_id"], how="left")
        # Fill any missing team totals with league averages so shares are never zero
        for col, fill in [("team_goals", LG_GOALS), ("team_assists", LG_GOALS * 0.65),
                          ("team_shots", LG_SHOTS)]:
            if col in pg.columns:
                pg[col] = pg[col].fillna(fill)

        pg = add_next_game_anchors(pg, "player_id", self._PLAYER_ID_COLS)
        chunks = []
        for pid, df in pg.groupby("player_id", sort=False):
            df = df.sort_values(["season", "game_date_utc", "game_number"],
                                na_position="last").reset_index(drop=True)
            chunks.append(self._player_chunk(df))

        if not chunks:
            self._pr = pd.DataFrame()
            return self._pr

        result = pd.concat(chunks, ignore_index=True)
        # Fill numeric NaNs with 0, but preserve season -- zeroing season causes
        # the recency filter in project_roster to drop all season=0 players,
        # leaving a tiny roster where _reconcile divides goals equally (flat output).
        # Raw per-game stats on anchor rows are NaN by design; rating columns were
        # filled with their priors inside _player_chunk. Fill only the raw stat
        # columns (they are never read as ratings) so downstream code that sums
        # them is unaffected.
        protect = {"season", "game_number", ANCHOR_FLAG}
        raw_cols = [c for c in self.pg.columns if c in result.columns and c not in protect
                    and pd.api.types.is_numeric_dtype(result[c])]
        result[raw_cols] = result[raw_cols].fillna(0)
        # Ensure season is always a valid non-zero int
        if "season" in result.columns:
            result["season"] = pd.to_numeric(result["season"], errors="coerce")
            result["season"] = (result.groupby("player_id")["season"]
                                .transform(lambda s: s.ffill().bfill())
                                .fillna(0).astype(int))
        self._pr = result
        logger.info("Built player ratings: %d rows x %d cols", result.shape[0], result.shape[1])
        return self._pr

    def _player_chunk(self, df: pd.DataFrame) -> pd.DataFrame:
        pos_raw = str(
            df["position_norm"].dropna().iloc[0]
            if "position_norm" in df.columns and df["position_norm"].notna().any()
            else "M"
        )
        pos = _norm_pos(pos_raw)
        df["pos_norm"] = pos

        # Season progression weighting: tighten half-lives late-season so recent
        # form matters more, loosen early-season to regress harder to career average.
        # Uses the max week in the player's current-season data as the season position.
        # Week 1-2: +2 to HL (more regression), week 7+: -1 to HL (trust recent form).
        # One half-life per stat for the whole history. (This used to switch the
        # half-life by the max week of the player's LATEST season and apply it to
        # every row, so a week-2 backtest row was smoothed with the week-12 choice:
        # a look-ahead. The switch was also measured to add nothing.)
        _hl_goals = HL_GOALS
        _hl_shots = HL_SHOTS

        def _pstat(series: pd.Series, fill: float, hl: int, name: str):
            """Leakage-safe mean/median/EWM/std. Games where the stat is missing
            (untracked before 2022, or no denominator for a rate) are skipped;
            the prior `fill` is used only with no history at all."""
            s = pd.to_numeric(series, errors="coerce").astype(float)
            exp = s.shift(1).expanding(min_periods=1)
            return pd.DataFrame({
                f"{name}_mean": exp.mean().fillna(fill),
                f"{name}_median": exp.median().fillna(fill),
                f"{name}_ewm": _ewm_shift(s, hl).fillna(fill),
                f"{name}_std": exp.std().fillna(0.5).clip(lower=0.05),
            }, index=df.index)

        blocks = []
        blocks.append(_pstat(df["goals"], 0, _hl_goals, "goals"))
        blocks.append(_pstat(df["assists"], 0, _hl_goals, "assists"))
        blocks.append(_pstat(df["shots"], 0, _hl_shots, "shots"))
        blocks.append(_pstat(df["shots_on_goal"], 0, _hl_shots, "sog"))
        blocks.append(_pstat(df["ground_balls"], 0, _hl_shots, "ground_balls"))
        blocks.append(_pstat(df["turnovers"], 0, HL_TO, "turnovers"))
        blocks.append(_pstat(df["caused_turnovers"], 0, HL_TO, "caused_turnovers"))

        two_pt = df["two_point_goals"] if "two_point_goals" in df.columns else pd.Series(np.nan, index=df.index)
        blocks.append(_pstat(_nan_rate(two_pt, df["goals"]), LG_2PT_RATE, _hl_goals, "two_pt_rate"))
        blocks.append(_pstat(_nan_rate(df["goals"], df["shots"]), LG_SHOT_PCT, _hl_shots, "shot_pct"))
        blocks.append(_pstat(_nan_rate(df["shots_on_goal"], df["shots"]), LG_SOG_RATE, _hl_shots, "sog_rate"))

        # Share features (player's share of team totals)
        for stat, fill_team in [("goals", LG_GOALS), ("assists", LG_GOALS * 0.65), ("shots", LG_SHOTS)]:
            if stat not in df.columns:
                df[f"share_{stat}_ewm"] = POS_DEFAULTS.get(pos, {}).get(f"{stat}_share", 0.05)
                continue
            tcol = f"team_{stat}"
            denom = df[tcol] if tcol in df.columns else pd.Series(fill_team, index=df.index)
            share = _nan_rate(df[stat], denom)
            df[f"share_{stat}_ewm"] = _ewm_shift(share, _hl_goals).fillna(
                POS_DEFAULTS.get(pos, {}).get(f"{stat}_share", 0.05)
            )
            vals = pd.to_numeric(df[stat], errors="coerce")
            df[f"career_{stat}_pg"] = vals.shift(1).expanding(min_periods=1).mean().fillna(0)
            # Recent-seasons average: games from this row's season and the one
            # before, through the previous game. (Was measured from the player's
            # LAST season for every row — a look-ahead in replays/backtests.)
            if "season" in df.columns:
                ssn = pd.to_numeric(df["season"], errors="coerce").to_numpy()
                lagged = vals.shift(1).to_numpy()
                lag_ssn = pd.Series(ssn).shift(1).to_numpy()
                out = np.full(len(df), np.nan)
                for i in range(len(df)):
                    w = (lag_ssn[:i + 1] >= ssn[i] - 1) & ~np.isnan(lagged[:i + 1])
                    if w.any():
                        out[i] = lagged[:i + 1][w].mean()
                df[f"recent_{stat}_pg"] = pd.Series(out, index=df.index).fillna(df[f"career_{stat}_pg"])
            else:
                df[f"recent_{stat}_pg"] = df[f"career_{stat}_pg"]

        # Per-touch efficiency ratings
        # shots_per_touch: how shot-generative is this player per possession touch.
        # Most stable of the touch-rate signals (CV ~0.35 vs ~1.3 for assist_conv).
        touches_s = pd.to_numeric(df["touches"], errors="coerce") if "touches" in df.columns \
            else pd.Series(np.nan, index=df.index)
        spt = _nan_rate(df["shots"], touches_s)
        lg_spt = LG_SHOTS_PER_TOUCH.get(pos, 0.20)
        blocks.append(_pstat(spt, lg_spt, HL_SHOTS, "shots_per_touch"))

        # touches VOLUME EWM: the feature study found touches is a genuinely
        # additive usage proxy for goals/assists/points/shots/SOG (out-of-sample
        # delta-R2 +0.007..+0.025, 99% coverage). It measures opportunity — how
        # often a player handles the ball — which is more concrete and stable
        # than the abstract usage_multiplier. Built here so downstream projection
        # can anchor/adjust offensive volume on it. Additive rating only; no
        # behavior change until it is wired into a projection stage.
        blocks.append(_pstat(touches_s, LG_TOUCHES.get(pos, 25.0), HL_SHOTS, "touches"))

        # assist_conv: assists / assist_opportunities — feeder quality signal.
        # Noisier game-to-game (CV ~1.3) so uses a longer half-life (HL_FO=8)
        # to smooth toward the player's true conversion rate.
        aopp_s = pd.to_numeric(df["assist_opportunities"], errors="coerce") if "assist_opportunities" in df.columns \
            else pd.Series(np.nan, index=df.index)
        aconv = _nan_rate(df["assists"], aopp_s)
        lg_aconv = LG_ASSIST_CONV.get(pos, 0.28)
        blocks.append(_pstat(aconv, lg_aconv, HL_FO, "assist_conv"))

        # assist_opportunities volume (Fix 2): a player's assist-opportunity count
        # is the single most persistent + predictive assist signal (YoY ~0.9;
        # next-game corr 0.57 vs 0.43 for the goals-anchored proxy). Built as its
        # own EWM level so the projector can anchor assists on opportunities×conv
        # rather than only nudging a goals-derived share.
        lg_aopp = LG_ASSIST_OPPS.get(pos, 1.2)
        blocks.append(_pstat(aopp_s, lg_aopp, HL_GOALS, "assist_opps"))

        # 2PT shot rate: two_point_shots / shots — intent-based 2PT signal.
        # Better than outcome-based two_pt_rate (2pt_goals/goals) because it
        # captures the player's shooting decision, not just conversion luck.
        twopts_s = df["two_point_shots"] if "two_point_shots" in df.columns else pd.Series(np.nan, index=df.index)
        two_shot_rate = _nan_rate(twopts_s, df["shots"])
        lg_2pt_sr = LG_2PT_SHOT_RATE.get(pos, 0.12)
        blocks.append(_pstat(two_shot_rate, lg_2pt_sr, HL_GOALS, "two_pt_shot_rate"))

        # pass_per_touch: total_passes / touches — player archetype (passer vs shooter).
        # Extremely stable signal (CV ~0.10-0.16). High value = distributor, low = shooter.
        # Nudges assist projections upward for high-pass-rate players.
        passes_s = pd.to_numeric(df["total_passes"], errors="coerce") if "total_passes" in df.columns \
            else pd.Series(np.nan, index=df.index)
        ppt = _nan_rate(passes_s, touches_s)
        lg_ppt = LG_PASS_PER_TOUCH.get(pos, 0.75)
        blocks.append(_pstat(ppt, lg_ppt, HL_POSS, "pass_per_touch"))

        # clean_save_rate: clean_saves / saves — goalie consistency signal.
        # High rate = controlled stops, low rate = reactive/traffic-heavy.
        if pos == "G":
            cs_s = df["clean_saves"] if "clean_saves" in df.columns else pd.Series(np.nan, index=df.index)
            csr = _nan_rate(cs_s, df["saves"])
            blocks.append(_pstat(csr, LG_CLEAN_SAVE_RATE, HL_SHOTS, "clean_save_rate"))

        # Zero-inflation: EWM fraction of games player scored 0.
        # Uses same half-life as goals so recent form drives zero rates
        # the same way it drives counting stat projections.
        # For established players (20+ games) cap zero-rate at their empirical
        # career rate × 1.2 — prevents consistent scorers from being assigned
        # 50%+ zero probability just because the position prior is high.
        for stat in ["goals", "assists"]:
            if stat in df.columns:
                _v = pd.to_numeric(df[stat], errors="coerce")
                zero_series = (_v == 0).astype(float).where(_v.notna())
                zero_ewm = zero_series.shift(1).ewm(
                    halflife=_hl_goals, min_periods=1, ignore_na=True
                ).mean().fillna(ZERO_RATE.get(f"{pos}_{stat}", 0.6))
                # Career empirical zero rate (expanding mean, leakage-safe)
                career_zero = zero_series.shift(1).expanding(min_periods=1).mean()
                n_games = np.arange(len(df))  # 0-indexed game count
                # Cap where player has enough games to have a meaningful rate.
                # Cap threshold: 12 games gives enough data for a meaningful
                # empirical zero rate without being too aggressive for new players.
                # Multiplier 1.1 (was 1.2) keeps a tighter ceiling so consistent
                # scorers don't get over-assigned zero probability.
                cap = np.where(
                    n_games >= 12,
                    (career_zero * 1.1).clip(upper=0.92),
                    1.0   # no cap for sparse players
                )
                df[f"zero_rate_{stat}"] = np.minimum(zero_ewm, cap)
            else:
                df[f"zero_rate_{stat}"] = ZERO_RATE.get(f"{pos}_{stat}", 0.6)

        # Bayesian rates + FO EWM (used by _project_player for FO specialists)
        fo_wins_series = pd.to_numeric(df["faceoffs_won"], errors="coerce") if "faceoffs_won" in df.columns \
            else pd.Series(np.nan, index=df.index)
        fo_den = pd.to_numeric(df["fo_denom_p"], errors="coerce")
        fo_w = fo_wins_series.where(fo_den.notna()).fillna(0).shift(1).cumsum().fillna(0)
        fo_t = fo_den.fillna(0).shift(1).cumsum().fillna(0)
        df["bayes_fo_pct"] = ((fo_w + 2) / (fo_t + 4)).to_numpy()
        # fo_wins_ewm: leakage-safe EWM of raw faceoff wins per game.
        # Filled with LG_FOS_PER_GAME * 0.5 as prior for sparse players so
        # _project_player always has a non-NaN value to work with.
        df["fo_wins_ewm"] = _ewm_shift(fo_wins_series, HL_FO).fillna(LG_FOS_PER_GAME * 0.5)
        # fo_pct_ewm: leakage-safe EWM of the player's per-game FO win RATE.
        # Backtest showed EWM(hl=8) of fo_pct predicts next-game FO% better than
        # the career Bayesian rate (MAE 0.114 vs 0.116, more responsive). Used as
        # the base rate in _project_player (blended with a log5 opponent term).
        df["fo_pct_ewm"] = _ewm_shift(_nan_rate(fo_wins_series, fo_den), HL_FO)

        sv_n = pd.to_numeric(df["saves"], errors="coerce").fillna(0).shift(1).cumsum().fillna(0)
        sv_d = pd.to_numeric(df["shots_faced_p"], errors="coerce").fillna(0).shift(1).cumsum().fillna(0)
        df["bayes_save_pct"] = ((sv_n + SAVE_PRIOR_A) / (sv_d + SAVE_PRIOR_A + SAVE_PRIOR_B)).to_numpy()

        df["games_played"] = np.arange(len(df))  # career total, not per-season reset

        extra = pd.concat(blocks, axis=1)
        result = pd.concat([df.reset_index(drop=True), extra.reset_index(drop=True)], axis=1)
        return result

    # ── Retrieval helpers ─────────────────────────────────────────────────

    def get_team_rating(self, team_id: str, as_of_date=None) -> Dict:
        if self._tr is None:
            self.build_team_ratings()
        df = self._tr
        if df is None or df.empty:
            return {}

        mask = df["team_id"].astype(str) == str(team_id)

        # Parquet/DuckDB can return game_date_utc as Arrow string dtype on
        # Streamlit Cloud/Python 3.14. Always coerce both sides to UTC datetime
        # before filtering, otherwise pandas raises:
        #   TypeError: Invalid comparison between dtype=string and Timestamp
        if as_of_date and "game_date_utc" in df.columns:
            cutoff = pd.to_datetime(as_of_date, utc=True, errors="coerce")
            if pd.notna(cutoff):
                game_dates = pd.to_datetime(df["game_date_utc"], utc=True, errors="coerce")
                mask &= game_dates.lt(cutoff).fillna(False)

        sub = df[mask].copy()
        if sub.empty:
            logger.warning("No ratings for team_id=%s", team_id)
            return {}

        if "game_date_utc" in sub.columns:
            sub["_sort_game_date_utc"] = pd.to_datetime(sub["game_date_utc"], utc=True, errors="coerce")
            sort_cols = [c for c in ["season", "_sort_game_date_utc", "game_number"] if c in sub.columns]
        else:
            sort_cols = [c for c in ["season", "game_number"] if c in sub.columns]

        row = sub.sort_values(sort_cols, na_position="last").iloc[-1]
        out = row.drop(labels=["_sort_game_date_utc"], errors="ignore").to_dict()
        return {k: _nan(v) if isinstance(v, float) else v for k, v in out.items()}

    def get_player_rating(self, player_id: str, as_of_date=None) -> Dict:
        if self._pr is None:
            self.build_player_ratings()
        df = self._pr
        if df is None or df.empty:
            return {}

        mask = df["player_id"].astype(str) == str(player_id)

        # Same defensive date coercion as get_team_rating(). This keeps
        # historical rating lookups safe regardless of whether the column
        # is stored as string, object, date, or datetime.
        if as_of_date and "game_date_utc" in df.columns:
            cutoff = pd.to_datetime(as_of_date, utc=True, errors="coerce")
            if pd.notna(cutoff):
                game_dates = pd.to_datetime(df["game_date_utc"], utc=True, errors="coerce")
                mask &= game_dates.lt(cutoff).fillna(False)

        sub = df[mask].copy()
        if sub.empty:
            return {}

        if "game_date_utc" in sub.columns:
            sub["_sort_game_date_utc"] = pd.to_datetime(sub["game_date_utc"], utc=True, errors="coerce")
            sort_cols = [c for c in ["season", "_sort_game_date_utc", "game_number"] if c in sub.columns]
        else:
            sort_cols = [c for c in ["season", "game_number"] if c in sub.columns]

        row = sub.sort_values(sort_cols, na_position="last").iloc[-1]
        out = row.drop(labels=["_sort_game_date_utc"], errors="ignore").to_dict()
        return {k: _nan(v) if isinstance(v, float) else v for k, v in out.items()}


# ---------------------------------------------------------------------------
# Class 3: TeamModel  (possession chain)
# ---------------------------------------------------------------------------

class TeamModel:
    """
    Possession-chain projection model.

    Stage 1 — FO rating  →  projected FO win%
    Stage 2 — FO% + team possession style  →  proj offensive sequences (OSP)
    Stage 3 — OSP + shot volume rating  →  proj shots, SOG
    Stage 4 — shots + shot quality rating  →  proj goals
    Stage 5 — goals + 2pt rate + assist rate  →  scores, assists
    Stage 6 — opponent defensive adjustment at shots stage (not goals)

    No forced regression to league mean.
    No hardcoded home advantage.
    Opponent quality adjusts the shot-to-goal conversion stage.
    """

    # Ridge input features — strictly pre-game ratings. The opponent's defensive
    # ratings enter as separate opp_* columns (they used to be merged into the
    # same dict keys as the team's and silently overwritten).
    _RIDGE_OPP_FEATS = ["goals_against_ewm", "save_pct_ewm", "shots_faced_ewm", "bayes_save_pct",
                        "fo_pct_ewm", "bayes_fo_pct"]
    _RIDGE_FEATS = [
        "goals_ewm", "goals_mean", "shot_pct_ewm", "sog_rate_ewm",
        "shots_ewm", "sog_ewm", "osp_ewm", "fo_pct_ewm",
        "turnovers_ewm", "ground_balls_ewm", "top_sec_ewm",
        "goals_against_ewm", "save_pct_ewm",
        "bayes_fo_pct", "bayes_shot_pct",
    ]

    def __init__(self):
        self._ridge: Dict[str, RidgeCV] = {}
        self._scalers: Dict[str, StandardScaler] = {}
        self._quality_model: Optional[LogisticRegression] = None
        self._quality_scaler: Optional[StandardScaler] = None
        self._fitted = False
        self._lg: Dict[str, float] = {}
        self._ridge_feats: List[str] = []

    @classmethod
    def _with_opponent(cls, ratings_df: pd.DataFrame) -> pd.DataFrame:
        """Attach the opponent's pre-game defensive ratings to each team-game row."""
        if "game_id" not in ratings_df.columns:
            return ratings_df
        cols = [c for c in cls._RIDGE_OPP_FEATS if c in ratings_df.columns]
        opp = ratings_df[["game_id", "team_id"] + cols].rename(
            columns={"team_id": "_opp_tid", **{c: f"opp_{c}" for c in cols}})
        m = ratings_df.merge(opp, on="game_id", how="left")
        m = m[m["team_id"].astype(str) != m["_opp_tid"].astype(str)]
        return m.drop(columns=["_opp_tid"]).drop_duplicates(["game_id", "team_id"])

    def fit(self, ratings_df: pd.DataFrame) -> None:
        if ratings_df.empty:
            logger.warning("TeamModel.fit: empty frame")
            return
        # Next-game anchor rows carry ratings but no result: never train on them.
        if ANCHOR_FLAG in ratings_df.columns:
            ratings_df = ratings_df[ratings_df[ANCHOR_FLAG].fillna(0) == 0]
        ratings_df = ratings_df[pd.to_numeric(ratings_df.get("goals"), errors="coerce").notna()]
        if ratings_df.empty:
            logger.warning("TeamModel.fit: no completed games")
            return

        # Compute league averages from the training data
        # League means from the training games, weighted toward recent seasons
        # (scoring and shot volume shift between eras). Each key falls back to
        # its own constant (the old getattr(__builtins__…) lookup always fell
        # through to LG_GOALS, e.g. 11.25 shots on goal).
        w_lg = pd.to_numeric(ratings_df.get("season_weight", 1.0), errors="coerce")
        w_lg = w_lg if isinstance(w_lg, pd.Series) else pd.Series(1.0, index=ratings_df.index)
        for col, key, const in [
            ("goals", "goals", LG_GOALS), ("shots", "shots", LG_SHOTS), ("shots_on_goal", "sog", LG_SOG),
            ("goals_against", "goals_against", LG_GOALS), ("saves", "saves", LG_SAVES),
            ("turnovers", "to", LG_TO), ("ground_balls", "gb", LG_GB),
            ("osp_ewm", "osp", LG_OSP), ("fo_pct_clean", "fo_pct", LG_FO_PCT),
            ("shots_faced", "shots_faced", LG_SHOTS_FACED),
        ]:
            v = pd.to_numeric(ratings_df[col], errors="coerce") if col in ratings_df.columns else None
            ok = v.notna() if v is not None else None
            if v is not None and ok.any():
                self._lg[key] = float(np.average(v[ok], weights=w_lg.fillna(1.0)[ok]))
            else:
                self._lg[key] = const

        fit_df = self._with_opponent(ratings_df)
        avail = [c for c in self._RIDGE_FEATS if c in fit_df.columns] + \
                [f"opp_{c}" for c in self._RIDGE_OPP_FEATS if f"opp_{c}" in fit_df.columns]
        if len(avail) < 3:
            logger.warning("Not enough Ridge features available")
            return
        self._ridge_feats = avail

        X_num = fit_df[avail].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
        # Fill gaps with the training mean (0 would sit far outside the scaled
        # range and teach the Ridge an era flag for pre-2022 possession data).
        self._ridge_fill = X_num.mean().fillna(0.0).to_dict()
        X_raw = X_num.fillna(self._ridge_fill)
        weights = fit_df.get("season_weight", pd.Series(1.0, index=fit_df.index)).fillna(1.0)

        # Only the goals Ridge is used (predict blends it 25%); the other five
        # targets were fitted and never read.
        targets = {"goals": fit_df.get("goals", pd.Series(dtype=float))}

        for stat, y_full in targets.items():
            if y_full is None or len(y_full) == 0:
                continue
            y = pd.to_numeric(y_full.reindex(fit_df.index), errors="coerce")
            valid = y.notna()
            if valid.sum() < 20:
                continue
            try:
                scaler = StandardScaler()
                Xs = scaler.fit_transform(X_raw[valid].values)
                mdl = RidgeCV(alphas=[0.1, 1.0, 10.0, 100.0], cv=5)
                mdl.fit(Xs, y[valid].values, sample_weight=weights[valid].values)
                self._ridge[stat] = mdl
                self._scalers[stat] = scaler
            except Exception as exc:
                logger.warning("Ridge %s failed: %s", stat, exc)

        # ── Team quality composite model for win probability ─────────────────
        # Fits a logistic regression on leakage-safe EWM ratings to predict
        # win outcome. Used to supplement simulation win probability with a
        # quality-differentiation signal, lifting winner accuracy.
        # Features: goal_diff_ewm, shot_diff_ewm, fo_pct_ewm, to_diff_ewm
        try:
            tr = ratings_df.copy()
            # Build per-game opponent stats by joining same game_id
            if "game_id" in tr.columns and "team_id" in tr.columns:
                # Merge each team-game row with its opponent's ratings
                opp = tr[["game_id", "team_id",
                           "goals_ewm", "shots_ewm", "fo_pct_ewm", "turnovers_ewm"]].copy()
                opp.columns = ["game_id", "opp_team_id",
                               "opp_goals_ewm", "opp_shots_ewm", "opp_fo_pct_ewm", "opp_to_ewm"]
                merged = tr.merge(opp, on="game_id", how="inner")
                merged = merged[merged["team_id"] != merged["opp_team_id"]].copy()

                q_feats = []
                if "goals_ewm" in merged and "opp_goals_ewm" in merged:
                    merged["_gdiff"] = merged["goals_ewm"] - merged["opp_goals_ewm"]
                    q_feats.append("_gdiff")
                if "shots_ewm" in merged and "opp_shots_ewm" in merged:
                    merged["_sdiff"] = merged["shots_ewm"] - merged["opp_shots_ewm"]
                    q_feats.append("_sdiff")
                if "fo_pct_ewm" in merged and "opp_fo_pct_ewm" in merged:
                    merged["_fodiff"] = merged["fo_pct_ewm"] - merged["opp_fo_pct_ewm"]
                    q_feats.append("_fodiff")
                if "turnovers_ewm" in merged and "opp_to_ewm" in merged:
                    merged["_todiff"] = merged["opp_to_ewm"] - merged["turnovers_ewm"]
                    q_feats.append("_todiff")

                if q_feats and "goals" in tr.columns and "goals_against" in tr.columns:
                    # Win label: team scored more points (use scores if available)
                    score_col = "scores" if "scores" in merged.columns else "goals"
                    opp_score_col = "scores_against" if "scores_against" in merged.columns else "goals_against"
                    if score_col in merged.columns and opp_score_col in merged.columns:
                        merged["_win"] = (merged[score_col] > merged[opp_score_col]).astype(int)
                        Xq = merged[q_feats].apply(pd.to_numeric, errors="coerce").fillna(0)
                        yq = merged["_win"]
                        valid_q = yq.notna() & Xq.notna().all(axis=1)
                        if valid_q.sum() >= 30:
                            qs = StandardScaler()
                            Xqs = qs.fit_transform(Xq[valid_q].values)
                            # Fix 6: C=0.3 loosens regularization → stronger
                            # coefficients → predictions spread further from 0.5
                            qm = LogisticRegression(C=0.3, max_iter=500)
                            qm.fit(Xqs, yq[valid_q].values)
                            self._quality_model = qm
                            self._quality_scaler = qs
                            logger.info("TeamModel quality model fitted on %d rows", valid_q.sum())
        except Exception as exc:
            logger.warning("Quality model fit failed (non-fatal): %s", exc)

        self._fitted = True
        logger.info("TeamModel fitted: %s", sorted(self._ridge.keys()))

    def quality_win_prob(self, team_r: Dict, opp_r: Dict) -> Optional[float]:
        """
        Return quality-model win probability for team vs opp, or None if unavailable.
        Uses goal_diff, shot_diff, fo_pct, and turnover_diff EWM ratings.
        """
        if self._quality_model is None or self._quality_scaler is None:
            return None
        try:
            feats = []
            if "goals_ewm" in team_r and "goals_ewm" in opp_r:
                feats.append(float(team_r["goals_ewm"]) - float(opp_r["goals_ewm"]))
            if "shots_ewm" in team_r and "shots_ewm" in opp_r:
                feats.append(float(team_r["shots_ewm"]) - float(opp_r["shots_ewm"]))
            if "fo_pct_ewm" in team_r and "fo_pct_ewm" in opp_r:
                feats.append(float(team_r["fo_pct_ewm"]) - float(opp_r["fo_pct_ewm"]))
            if "turnovers_ewm" in team_r and "turnovers_ewm" in opp_r:
                feats.append(float(opp_r["turnovers_ewm"]) - float(team_r["turnovers_ewm"]))
            if not feats:
                return None
            X = np.array(feats).reshape(1, -1)
            Xs = self._quality_scaler.transform(X)
            prob = float(self._quality_model.predict_proba(Xs)[0, 1])
            return float(np.clip(prob, 0.10, 0.90))
        except Exception:
            return None

    def predict(
        self,
        team_r: Dict,
        opp_r: Dict,
        team_adj: Optional[Dict] = None,
    ) -> TeamProjection:
        """
        Project stats for one team.

        Parameters
        ----------
        team_r   : rating dict for the projecting team
        opp_r    : rating dict for the opponent
        team_adj : optional {"off_mult": float, "def_mult": float} overrides
        """
        adj = team_adj or {}
        off_mult = float(adj.get("off_mult", 1.0))
        def_mult_opp = float(adj.get("def_mult_opp", 1.0))  # applied to opponent defense

        lg_goals = self._lg.get("goals", LG_GOALS)
        lg_shots = self._lg.get("shots", LG_SHOTS)
        lg_sog = self._lg.get("sog", LG_SOG)

        # ── Stage 1: FO projection ──────────────────────────────────────
        fo_pct = _nan(float(team_r.get("bayes_fo_pct", team_r.get("fo_pct_ewm", LG_FO_PCT))), LG_FO_PCT)
        fo_pct = min(max(fo_pct, 0.25), 0.75)
        proj_fo_wins = fo_pct * LG_FOS_PER_GAME

        # ── Stage 2: Shots ────────────────────────────────────────────────
        # Use team's shots EWM directly, adjusted by FO-driven possession edge.
        # Chaining through OSP introduced noise; shots EWM (autocorr 0.124) is
        # a more reliable direct signal than deriving shots from OSP.
        team_shots_ewm = _nan(float(team_r.get("shots_ewm", lg_shots)), lg_shots)
        team_shots_mean = _nan(float(team_r.get("shots_mean", lg_shots)), lg_shots)
        # Blend EWM (recent form) 60% + career mean 40% for stability
        blended_shots_base = 0.60 * team_shots_ewm + 0.40 * team_shots_mean

        # FO drives possession, which drives shot volume — but only modestly.
        # Measured within-team (removing team-quality confound): a team's shots
        # rise ~0.84 per +10pp FO% above its own average = ~2.1% of ~41 shots per
        # +10pp (cross-sectional 1.8%). The prior coefficient 0.50 implied ~5% per
        # +10pp — ~2.5x too strong — over-propagating faceoffs into shots/goals.
        # 0.20 matches the empirical ~2% per +10pp.
        fo_shots_adj = 1.0 + (fo_pct - LG_FO_PCT) * 0.20
        fo_shots_adj = min(max(fo_shots_adj, 0.90), 1.10)
        proj_shots = max(blended_shots_base * fo_shots_adj, 5.0)

        # SOG from shots × team's SOG rate (quality of shot selection)
        sog_rate = _nan(float(team_r.get("sog_rate_ewm", LG_SOG_RATE)), LG_SOG_RATE)
        sog_rate = min(max(sog_rate, 0.40), 0.85)
        proj_sog = proj_shots * sog_rate
        # NOTE: Step D (opponent-allowed SOG adjustment) was tested and REJECTED —
        # team SOG was already well-calibrated (bias −0.53) and the opp adjustment
        # pushed it worse (bias −1.04, team goal MAE 3.670→3.690). The team layer
        # is calibrated; don't layer opponent adjustments onto already-good stats.

        # ── Stage 4: Goals — two paths that should agree ──────────────────
        #
        # Path A: shots × shot_pct (goals/shots = 0.274 at league avg)
        #   This is CORRECT — shot% is defined on all shots, not just SOG.
        #   BUG IN PRIOR VERSION: applied shot_pct to SOG, giving ~7 goals.
        #   Correct: 41 shots × 0.274 = 11.2 goals ✓
        #
        # Path B: SOG × goals_per_SOG (goals/SOG = 0.436 at league avg)
        #   Equivalent numerically: 26 SOG × 0.436 = 11.3 goals ✓
        #
        # Blend both paths 50/50 — they are equivalent numerically at league
        # average but diverge at extremes, providing mutual correction.

        bayes_sp = _nan(float(team_r.get("bayes_shot_pct", LG_SHOT_PCT)), LG_SHOT_PCT)
        ewm_sp   = _nan(float(team_r.get("shot_pct_ewm",   LG_SHOT_PCT)), LG_SHOT_PCT)
        blended_sp = 0.55 * bayes_sp + 0.45 * ewm_sp
        blended_sp = min(max(blended_sp, 0.12), 0.55)

        # True goals-per-SOG rate (not shot_pct; different denominator)
        lg_goals_per_sog = lg_goals / max(self._lg.get("sog", LG_SOG), 1.0)

        goals_path_A = proj_shots * blended_sp                # shots × shot%
        goals_path_B = proj_sog   * lg_goals_per_sog          # SOG × goals/SOG

        goals_quality = 0.50 * goals_path_A + 0.50 * goals_path_B

        # Opponent defensive adjustment — applied here at the goals stage (not shots)
        # log5: proj = lg × (team_off/lg) × (opp_def/lg)
        lg_goals = self._lg.get("goals", LG_GOALS)
        team_off_idx = _nan(float(team_r.get("goals_ewm", lg_goals)), lg_goals) / max(lg_goals, 1.0)
        opp_ga       = _nan(float(opp_r.get("goals_against_ewm", lg_goals)), lg_goals)
        opp_def_idx  = (opp_ga * def_mult_opp) / max(lg_goals, 1.0)
        goals_log5   = lg_goals * team_off_idx * opp_def_idx

        # Final goal projection: 60% quality chain + 40% log5 opponent adjustment
        proj_goals_raw = 0.60 * goals_quality + 0.40 * goals_log5

        # ── Ridge correction (25% blend) ─────────────────────────────────
        # Ridge learns residual patterns the chain misses.
        # Kept at 25% to avoid overfitting on 336 training rows.
        if self._fitted and "goals" in self._ridge and self._ridge_feats:
            fill = getattr(self, "_ridge_fill", {})
            def _feat(c):
                src, key = (opp_r, c[4:]) if c.startswith("opp_") else (team_r, c)
                return _nan(src.get(key), fill.get(c, 0.0))
            fv = np.array([_feat(c) for c in self._ridge_feats], dtype=float)
            try:
                ridge_pred = float(self._ridge["goals"].predict(
                    self._scalers["goals"].transform(fv.reshape(1, -1)))[0])
                proj_goals_raw = 0.75 * proj_goals_raw + 0.25 * max(ridge_pred, 0.5)
            except Exception as exc:
                logger.warning("Ridge goals prediction failed: %s", exc)

        # User offence lever: applied once, to goals (it used to scale shots too,
        # which feed goals, so goals moved by off_mult squared). Shots follow it
        # proportionally below for consistency.
        proj_goals = max(proj_goals_raw, 0.5) * off_mult
        proj_shots *= off_mult
        proj_sog *= off_mult

        # ── Stage 5: Derived stats ────────────────────────────────────────
        two_pt_rate = _nan(float(team_r.get("two_pt_rate_ewm", LG_2PT_RATE)), LG_2PT_RATE)
        two_pt_rate = min(max(two_pt_rate, 0.0), 0.40)
        proj_2pt = proj_goals * two_pt_rate
        proj_1pt = max(proj_goals - proj_2pt, 0.0)
        proj_scores = proj_1pt + 2.0 * proj_2pt

        assist_rate = _nan(float(team_r.get("assists_ewm", lg_goals * 0.65)), lg_goals * 0.65) / max(
            _nan(float(team_r.get("goals_ewm", lg_goals)), lg_goals), 0.5
        )
        assist_rate = min(max(assist_rate, 0.30), 1.20)
        proj_assists = proj_goals * assist_rate

        proj_to = max(_nan(float(team_r.get("turnovers_ewm", LG_TO)), LG_TO), 1.0)
        proj_cto = max(_nan(float(team_r.get("caused_turnovers_ewm", 5.0)), 5.0), 0.0)
        proj_gb = max(_nan(float(team_r.get("ground_balls_ewm", LG_GB)), LG_GB), 1.0)

        # Goalie stats (filled by orchestrator using opp projections)
        opp_sog = max(proj_sog * 0.95, 1.0)   # placeholder; replaced later
        opp_save_pct_proj = _nan(float(team_r.get("bayes_save_pct", LG_SAVE_PCT)), LG_SAVE_PCT)
        proj_shots_faced = opp_sog
        proj_saves = opp_sog * opp_save_pct_proj
        proj_save_pct = opp_save_pct_proj

        gp = int(_nan(float(team_r.get("games_played", 0))))
        confidence = round(min(0.45 + 0.03 * gp, 0.90), 3)

        return TeamProjection(
            team_id=str(team_r.get("team_id", "")),
            team_name=str(team_r.get("team_name", "")),
            proj_goals=round(proj_goals, 3),
            proj_scores=round(proj_scores, 3),
            proj_shots=round(proj_shots, 3),
            proj_sog=round(proj_sog, 3),
            proj_faceoff_wins=round(proj_fo_wins, 3),
            proj_faceoff_pct=round(fo_pct, 4),
            proj_saves=round(proj_saves, 3),
            proj_shots_faced=round(proj_shots_faced, 3),
            proj_save_pct=round(proj_save_pct, 4),
            proj_turnovers=round(proj_to, 3),
            proj_caused_turnovers=round(proj_cto, 3),
            proj_ground_balls=round(proj_gb, 3),
            proj_assists=round(proj_assists, 3),
            proj_2pt_goals=round(proj_2pt, 3),
            proj_1pt_goals=round(proj_1pt, 3),
            confidence=confidence,
            model_used="v3_chain" + ("+ridge" if "goals" in self._ridge else ""),
            off_mult=off_mult,
        )


# ---------------------------------------------------------------------------
# Class 4: PlayerModel
# ---------------------------------------------------------------------------

class PlayerModel:
    """
    Share-based player projection with zero-inflation awareness.
    Blends EWM share + career share + position default.
    """

    def __init__(self, player_ratings: pd.DataFrame,
                 current_team_map: Optional[Dict[str, str]] = None,
                 current_roster_filter: Optional[CurrentRosterFilter] = None):
        self.pr = player_ratings.copy() if player_ratings is not None and not player_ratings.empty else pd.DataFrame()
        self._current_team = current_team_map or {}
        self.current_roster_filter = current_roster_filter
        self.last_roster_filter_details: Dict[str, Dict[str, object]] = {}

    def _latest_rows(self) -> pd.DataFrame:
        if getattr(self, "_latest_cache", None) is None or self._latest_cache[0] is not self.pr:
            pr = self.pr
            sort_cols = [c for c in ("season", "game_date_utc", "game_number") if c in pr.columns]
            lat = pr.sort_values(sort_cols).drop_duplicates("player_id", keep="last")
            self._latest_cache = (pr, lat.reset_index(drop=True))
        return self._latest_cache[1]

    def project_roster(
        self,
        team_id: str,
        team_proj: TeamProjection,
        overrides: Optional[Dict] = None,
        starter_goalie: Optional[str] = None,
        use_current_roster_filter: bool = True,
        override_roster_filter: Optional[CurrentRosterFilter] = None,
        opp_def_mult: float = 1.0,
    ) -> List[PlayerProjection]:
        """
        Parameters
        ----------
        override_roster_filter : if provided, use this filter instead of
            self.current_roster_filter. Used by ProjectionEngine.project() to
            inject a GamedayRosterFilter for the specific matchup while keeping
            self.current_roster_filter as the fallback for other games.
        """
        if self.pr.empty:
            return []
        # Each player's latest rating row is his next-game anchor (all completed
        # games, any team). Candidates for this team = players whose latest row
        # is with this team; the roster filters below then add/remove by the
        # official or gameday roster. (This used to take rows for THIS team only
        # and groupby().last(), which mixed columns from different rows and gave a
        # traded player only his history with the new club — often none.)
        latest = self._latest_rows()
        roster_latest = latest[latest["team_id"] == team_id].copy()
        if roster_latest.empty and not use_current_roster_filter:
            return []

        # Determine which filter to use:
        # 1. override_roster_filter (gameday-specific, passed per projection call)
        # 2. self.current_roster_filter (official season roster, always available)
        # 3. historical fallback
        active_filter = override_roster_filter if override_roster_filter is not None else (
            self.current_roster_filter if use_current_roster_filter else None
        )

        official_applied = False
        if use_current_roster_filter and active_filter is not None:
            # Match the official roster against every player's latest row, not just
            # those last seen with this team, so a player who changed clubs keeps
            # his full history (filter_player_rows re-labels team_id).
            filtered, detail = active_filter.filter_player_rows(team_id, latest)
            self.last_roster_filter_details[str(team_id)] = detail
            if filtered is not None:
                roster_latest = filtered
                official_applied = True

                # Add official-roster players who have no historical PLL stat row.
                placeholders = active_filter.build_placeholder_rows(team_id, roster_latest)
                if placeholders is not None and not placeholders.empty:
                    roster_latest = pd.concat([roster_latest, placeholders], ignore_index=True, sort=False)
                    detail["synthetic_current_roster_added"] = int(len(placeholders))
                    detail["final_projection_roster_count"] = int(len(roster_latest))
                else:
                    detail["synthetic_current_roster_added"] = 0
                    detail["final_projection_roster_count"] = int(len(roster_latest))
                self.last_roster_filter_details[str(team_id)] = detail
        elif not use_current_roster_filter:
            self.last_roster_filter_details[str(team_id)] = {
                "team_id": str(team_id),
                "official_filter_available": bool(self.current_roster_filter and self.current_roster_filter.available),
                "applied": False,
                "reason": "current_roster_filter_disabled_for_historical_game_date",
                "historical_candidate_count": int(len(roster_latest)),
            }

        # Fallback: latest historical team map. This is only used if no official
        # roster cache exists or if name matching fails badly.
        if (not official_applied) and self._current_team:
            roster_latest = roster_latest[
                roster_latest["player_id"].astype(str).map(
                    lambda pid: self._current_team.get(pid, team_id) == team_id
                )
            ].copy()
            prior_detail = self.last_roster_filter_details.get(str(team_id), {})
            reason = prior_detail.get("reason") or "fallback_latest_historical_team_map"
            if reason == "not_attempted":
                reason = "fallback_latest_historical_team_map"
            self.last_roster_filter_details[str(team_id)] = {
                **prior_detail,
                "team_id": str(team_id),
                "official_filter_available": bool(self.current_roster_filter and self.current_roster_filter.available),
                "applied": False,
                "fallback_applied": True,
                "reason": reason if not use_current_roster_filter else "fallback_latest_historical_team_map",
                "historical_candidate_count": int(len(roster_latest)),
                "final_projection_roster_count": int(len(roster_latest)),
            }

        # Season-recency guardrail: always limit to players from the last 2 seasons.
        # Safety net for when current_rosters.csv is unavailable -- without it,
        # 60+ historical players flood in and _reconcile spreads team goals across
        # all of them, flattening every player's projection to team_goals/n_players.
        # Only for current/future games; historical backtests unaffected.
        if "season" in roster_latest.columns and not official_applied:
            max_s = int(roster_latest["season"].max()) if len(roster_latest) else 0
            if max_s > 0:
                recent = roster_latest[
                    roster_latest["season"].astype(int) >= (max_s - 1)
                ].copy()
                if len(recent) >= 8:
                    roster_latest = recent

        overrides = overrides or {}
        projections = []

        for _, row in roster_latest.iterrows():
            pid = str(row.get("player_id", ""))
            po = overrides.get(pid, {})
            active = bool(po.get("active", True))
            usage = _nan(float(po.get("usage_multiplier", row.get("usage_multiplier", 1.0))), 1.0)
            # usage=0.0 is treated as inactive regardless of the active flag
            if usage == 0.0:
                active = False
            is_starter = bool(po.get("is_starter", starter_goalie == pid))

            feats = row.to_dict()
            feats["usage_multiplier"] = usage
            # Capture the DB baseline for shot_pct_ewm BEFORE the po loop can
            # overwrite it with the user's override value.
            feats["_baseline_shot_pct"] = _nan(
                float(feats.get("shot_pct_ewm", LG_SHOT_PCT)), LG_SHOT_PCT
            )
            # Capture DB baseline for bayes_fo_pct before any user override is applied.
            feats["_baseline_bayes_fo_pct"] = _nan(
                float(feats.get("bayes_fo_pct", LG_FO_PCT)), LG_FO_PCT
            )
            # Capture DB baselines for the other efficiency ratings too, so a user
            # override scales the projection relative to the player's OWN value
            # (raising always increases, lowering always decreases) — same robust
            # pattern as shot_pct. Grabbed before the po loop overwrites them.
            for _bk in ("sog_rate_ewm", "shots_per_touch_ewm", "assist_conv_ewm",
                        "pass_per_touch_ewm", "two_pt_rate_ewm", "two_pt_shot_rate_ewm"):
                feats[f"_baseline_{_bk}"] = _nan(float(feats.get(_bk, 0.0)), 0.0)
            # _override_keys is pre-built by build_overrides() — grab it directly
            # rather than reconstructing from po iteration to avoid double-counting.
            override_keys = list(po.get("_override_keys", []))
            for k, v in po.items():
                if k not in ("active", "usage_multiplier", "is_starter", "_override_keys"):
                    feats[k] = v
            feats["_override_keys"] = override_keys
            feats["_opp_def_mult"] = opp_def_mult

            proj = self._project_player(feats, team_proj)
            proj.active = active
            proj.usage_multiplier = usage
            proj.is_starter = is_starter

            if not active:
                proj = self._zero(proj)
            projections.append(proj)

        return self._reconcile(projections, team_proj)

    def _project_player(self, f: Dict, tp: TeamProjection) -> PlayerProjection:
        pos = _norm_pos(str(f.get("pos_norm", f.get("position_norm", f.get("position", "M")))))
        pid = str(f.get("player_id", ""))
        name = str(f.get("full_name", pid))
        tid = str(f.get("team_id", ""))
        usage = _nan(float(f.get("usage_multiplier", 1.0)), 1.0)
        usage_input = usage  # pre-nudge multiplier the depth-chart control edits
        gp = int(_nan(float(f.get("games_played", 0))))
        pos_def = POS_DEFAULTS.get(pos, POS_DEFAULTS["M"])

        # Keys the user explicitly overrode — these bypass credibility blending.
        _user_overrides: set = set(f.get("_override_keys", []))

        # Touches-based usage signal (offensive skaters only). The feature study
        # found touches — how often a player handles the ball — is a genuinely
        # additive opportunity proxy for offensive volume (goals/assists/shots).
        # We fold it into `usage` as a gentle, credibility-weighted nudge: a
        # player who touches the ball more than his position average gets a small
        # volume bump, and vice versa. This makes usage CONCRETE (grounded in a
        # real quantity) rather than purely the abstract multiplier. Scoped to
        # A/M (touches is not the workload story for FO/G/defenders), skipped
        # when the user set an explicit usage override, and clamped ±20% so it
        # complements rather than overrides the existing usage control.
        if pos in {"A", "M"} and "usage_multiplier" not in _user_overrides:
            touches_ewm = _nan(float(f.get("touches_ewm", LG_TOUCHES.get(pos, 20.0))),
                                LG_TOUCHES.get(pos, 20.0))
            pos_touches = LG_TOUCHES.get(pos, 20.0)
            if pos_touches > 0 and touches_ewm > 0:
                t_ratio = touches_ewm / pos_touches
                # Credibility: thin samples stay near 1.0 (no nudge).
                # NOTE: strengthening this nudge (coeff/cap sweep, 2026-07-23)
                # monotonically WORSENED goals/assists/shots MAE — touches is ~0.73
                # correlated with shots_ewm and ~0.75 with assist_opps, the anchors
                # the projector already uses, so extra touch weight double-counts
                # volume and overshoots. Kept at the calibrated gentle level.
                t_cred = min(gp / (gp + 8.0), 0.6) if gp > 0 else 0.0
                t_nudge = 1.0 + t_cred * 0.5 * (t_ratio - 1.0)
                t_nudge = min(max(t_nudge, 0.80), 1.20)
                usage = usage * t_nudge
        # Opponent defensive multiplier — suppresses/boosts player projections based
        # on how tough the opposing defense is vs league average. Only applied when
        # no share overrides are active (user overrides take precedence over model).
        _opp_def_mult = _nan(float(f.get("_opp_def_mult", 1.0)), 1.0)

        def _share(stat: str, team_total: float) -> float:
            team_total = max(team_total, 1.0)
            share_key = "share_" + stat + "_ewm"
            ewm_s    = _nan(float(f.get(share_key, 0.0)))
            career_v = _nan(float(f.get("career_" + stat + "_pg", 0.0)))
            career_s = career_v / team_total
            pos_s    = pos_def.get(stat + "_share", 0.05)
            # Synthetic placeholders: low prior only so they don't dilute real players.
            # Use explicit == 1 check -- bool(NaN) is True in Python, which would
            # incorrectly route all real players (whose column value is NaN) here.
            if f.get("synthetic_current_roster") == 1:
                # Tighter prior for new/unknown players: 0.10 × pos_s so they don't
                # steal meaningful volume from established players before user sets a role.
                return min(pos_s * 0.10, 0.008)
            # User explicitly set this share — use it as the final share directly,
            # bypassing the credibility blend. The value the user set represents
            # their desired fraction of team goals/assists/shots, and should be
            # used as-is without any blend with prior or career data.
            # Note: this still goes through _reconcile proportional rescaling.
            # To also bypass reconcile, the caller sets _direct_share_override.
            if share_key in _user_overrides:
                return max(ewm_s, 0.0)
            # Credibility-weighted blend (Bühlmann-Straub style).
            #
            # Two-speed credibility curve:
            #   Early games (1-5): steep ramp so actual rookie performance
            #     is reflected quickly. gp=1→35%, gp=2→50%, gp=4→65%, gp=5→70%
            #   Later games (5+): standard linear own = gp/(gp+_K)
            #
            # Rationale: a rookie who scores 2G in his first 2 games is
            # demonstrably better than a zero-sample prior. The old linear
            # formula gave gp=4 only 29% own weight (too prior-heavy for
            # established early performance). The steep early ramp respects
            # small-sample evidence while the asymptotic behavior for
            # veterans (20+ games) is unchanged.
            #
            # _K still controls long-run convergence:
            #   A/M: K=10, so gp=20→0.67, gp=40→0.80
            #   Def positions: K=15, more conservative
            # Adaptive credibility: elite players (career avg >> position default)
            # converge to own data faster. A player averaging 2× the position
            # default has proven themselves — they shouldn't keep regressing to
            # the average of all players at that position.
            # K controls long-run convergence: lower K → faster convergence.
            #   Standard A/M: K=6  (gp=20→77%, gp=40→87%)
            #   Elite 1.5×:   K=4  (gp=20→83%, gp=40→91%)
            #   Elite 2×:     K=3  (gp=20→87%, gp=40→93%)
            #   Def:          K=12 (more conservative — less individual variance)
            if pos in {"A", "M"}:
                if career_s > 0 and pos_s > 0:
                    elite_ratio = career_s / pos_s
                else:
                    elite_ratio = 1.0
                if elite_ratio >= 2.0:
                    _K = 3.0
                elif elite_ratio >= 1.5:
                    _K = 4.0
                else:
                    _K = 6.0
            else:
                _K = 12.0

            if gp == 0:
                own = 0.0
            else:
                own = gp / (gp + _K)

            w_ewm    = 0.65 * own
            w_career = 0.35 * own
            w_pos    = max(1.0 - own, 0.0)

            # Career-informed position prior: for players with 10+ games blend
            # their own career share into the position prior so elite players
            # don't regress to the generic position average as their fallback.
            if gp >= 10 and career_s > 0:
                pos_s_informed = 0.5 * career_s + 0.5 * pos_s
            else:
                pos_s_informed = pos_s

            pos_prior_scale = 0.25 if gp == 0 else 1.0
            pos_s_scaled = pos_s_informed * pos_prior_scale
            blend = w_ewm * ewm_s + w_career * career_s + w_pos * pos_s_scaled

            # Fix 2 (recalibrated): for goals only — supplement with recent-seasons
            # average goals/game to anchor elite players without over-projecting
            # players whose career peak was years ago. Uses last-2-seasons average
            # (not all-time career) to prevent stale peak years from dominating.
            # Blend weight reduced from 30% to 20% to avoid overcorrection.
            if stat == "goals" and gp >= 20 and career_s > 0:
                recent_pg = _nan(float(f.get("recent_goals_pg", 0.0)),
                                 _nan(float(f.get("career_goals_pg", 0.0)), 0.0))
                direct_s = recent_pg / max(team_total, 1.0)
                if direct_s > 0:
                    blend = 0.80 * blend + 0.20 * direct_s

            return max(blend, 0.0)

        # Goals
        _goal_anchor_val = 0.0
        _assist_anchor_val = 0.0
        if pos == "G":
            proj_goals = 0.0
        else:
            proj_goals = tp.proj_goals * _share("goals", tp.proj_goals) * usage
            # If the user explicitly overrode shot_pct_ewm, scale goals by the
            # ratio of the player's overridden shot% vs the team's shot% so the
            # override meaningfully shifts the player's goal projection.
            if "shot_pct_ewm" in _user_overrides:
                player_sp   = _nan(float(f.get("shot_pct_ewm", LG_SHOT_PCT)), LG_SHOT_PCT)
                baseline_sp = _nan(float(f.get("_baseline_shot_pct", LG_SHOT_PCT)), LG_SHOT_PCT)
                baseline_sp = max(baseline_sp, 0.05)
                # Scale goals by the ratio of overridden value to the player's own
                # DB baseline — so lowering shot% always reduces goals and raising
                # it always increases them, regardless of where the player sits
                # relative to the team or league average.
                sp_mult = min(max(player_sp / baseline_sp, 0.25), 4.0)
                proj_goals = proj_goals * sp_mult

            # Volume anchor. Player goals are otherwise pure top-down allocation
            # (team_goals × share), which carries little player-specific signal —
            # next-game goal autocorr is only ~0.16, the weakest metric. The
            # feature study's prescription: anchor on VOLUME (prior shots), with
            # the conversion rate SHRUNK toward a stable per-player/position mean.
            # A first naive attempt using the player's own raw shot%_ewm made
            # goals WORSE (MAE 0.983→0.997, corr 0.164→0.146) because raw shot% is
            # noise at player grain — exactly what the study warned. Here shot% is
            # a credibility blend: w·(player career shot%) + (1-w)·(position mean),
            # w = gp/(gp+K_sp) with a LARGE K so the rate regresses hard (elite
            # finishers still keep an edge via their career rate, but a hot EWM
            # streak can't drive the projection). Volume stays fully personalized.
            if "share_goals_ewm" not in _user_overrides \
                    and "shot_pct_ewm" not in _user_overrides:
                shots_ewm = _nan(float(f.get("shots_ewm", 0.0)), 0.0)
                # Personalized volume, shrunk rate:
                pos_sp    = LG_SHOT_PCT  # position-level stable mean
                career_sp = _nan(float(f.get("shot_pct_mean", pos_sp)), pos_sp)
                career_sp = min(max(career_sp, 0.05), 0.55)
                K_sp = 20.0  # large -> rate regresses hard toward the stable mean
                w_sp = gp / (gp + K_sp) if gp > 0 else 0.0
                shrunk_sp = w_sp * career_sp + (1.0 - w_sp) * pos_sp
                anchor = shots_ewm * shrunk_sp * usage
                if anchor > 0:
                    # Credibility on the anchor vs the share projection: cap 0.5 so
                    # the team-conserved share always retains >=50% (reconcile-safe;
                    # goals are low-autocorr so we lean conservative here).
                    cred = min(gp / (gp + 8.0), 0.5) if gp > 0 else 0.0
                    proj_goals = (1.0 - cred) * proj_goals + cred * anchor
                    _goal_anchor_val = anchor  # pure bottom-up estimate for two-way reconcile

        # Assists
        if pos == "G":
            proj_assists = 0.0
        else:
            proj_assists = tp.proj_assists * _share("assists", tp.proj_assists) * usage

            # Fix 2: opportunity-volume anchor. A player's assist_opportunities is
            # the most persistent/predictive assist signal (next-game corr 0.57 vs
            # 0.43 for the goals-share proxy). Blend a direct opportunities×conv
            # projection into the share-based one so assists track a player's
            # FEEDING VOLUME, not their team's scoring. Skipped when the user has
            # overridden assist share/conv (their intent takes precedence), and
            # scaled by games-played credibility so thin samples don't dominate.
            if "share_assists_ewm" not in _user_overrides \
                    and "assist_conv_ewm" not in _user_overrides:
                aopp_ewm = _nan(float(f.get("assist_opps_ewm", LG_ASSIST_OPPS.get(pos, 1.2))),
                                LG_ASSIST_OPPS.get(pos, 1.2))
                aconv_ewm = _nan(float(f.get("assist_conv_ewm", LG_ASSIST_CONV.get(pos, 0.28))),
                                 LG_ASSIST_CONV.get(pos, 0.28))
                anchor = aopp_ewm * aconv_ewm * usage
                if anchor > 0:
                    # Credibility on the anchor: more games -> trust the player's
                    # own opportunity history more. gp/(gp+6) matches the share
                    # credibility curve; cap at 0.6 so the team-conserved share
                    # projection always retains at least 40% (reconcile safety).
                    cred = min(gp / (gp + 6.0), 0.6) if gp > 0 else 0.0
                    proj_assists = (1.0 - cred) * proj_assists + cred * anchor
                    _assist_anchor_val = anchor  # pure bottom-up estimate for two-way reconcile

        # Assists — dual touch-efficiency nudge (assist_conv + pass_per_touch)
        # DEFAULT (no override): both signals only engage when the user hasn't
        # overridden assist share, and apply gentle model nudges — unchanged.
        # assist_conv (assists/assist_opp): feeder quality, 15% blend, ±20% cap.
        # pass_per_touch: distributor archetype, 10% blend, ±15% cap.
        # The opportunity anchor above already multiplies by assist_conv; the
        # conversion nudge applies only to the share-based part it did not cover.
        if pos != "G" and "share_assists_ewm" not in _user_overrides \
                and "assist_conv_ewm" not in _user_overrides and _assist_anchor_val <= 0:
            aconv_ewm = _nan(float(f.get("assist_conv_ewm", LG_ASSIST_CONV.get(pos, 0.28))),
                             LG_ASSIST_CONV.get(pos, 0.28))
            lg_aconv  = LG_ASSIST_CONV.get(pos, 0.28)
            if lg_aconv > 0 and aconv_ewm > 0:
                aconv_ratio  = aconv_ewm / lg_aconv
                aconv_nudge  = 1.0 + 0.15 * (aconv_ratio - 1.0)
                aconv_nudge  = min(max(aconv_nudge, 0.80), 1.20)
                proj_assists = proj_assists * aconv_nudge

        if pos != "G" and "share_assists_ewm" not in _user_overrides \
                and "pass_per_touch_ewm" not in _user_overrides:
            ppt_ewm = _nan(float(f.get("pass_per_touch_ewm", LG_PASS_PER_TOUCH.get(pos, 0.75))),
                           LG_PASS_PER_TOUCH.get(pos, 0.75))
            lg_ppt  = LG_PASS_PER_TOUCH.get(pos, 0.75)
            if lg_ppt > 0 and ppt_ewm > 0:
                ppt_ratio  = ppt_ewm / lg_ppt
                ppt_nudge  = 1.0 + 0.10 * (ppt_ratio - 1.0)
                ppt_nudge  = min(max(ppt_nudge, 0.85), 1.15)
                proj_assists = proj_assists * ppt_nudge

        # OVERRIDE: user set assist_conv and/or pass_per_touch directly. Scale
        # assists by the ratio of the override to the player's own DB baseline, so
        # the change is direct and noticeable (raising always increases assists,
        # lowering always decreases). Affects ASSISTS ONLY. Marked overridden so
        # _reconcile redistributes teammates' assists around it (team total held)
        # rather than rescaling this player's assists away.
        if pos != "G" and "share_assists_ewm" not in _user_overrides:
            for _rk in ("assist_conv_ewm", "pass_per_touch_ewm"):
                if _rk in _user_overrides:
                    cur  = _nan(float(f.get(_rk, 0.0)), 0.0)
                    base = _nan(float(f.get(f"_baseline_{_rk}", 0.0)), 0.0)
                    if base > 1e-6 and cur > 0:
                        mult = min(max(cur / base, 0.25), 4.0)
                        proj_assists = proj_assists * mult

        # Shots
        if pos == "G":
            proj_shots = max(_nan(float(f.get("shots_ewm", 0.2)), 0.2) * usage, 0.0)
        else:
            proj_shots = tp.proj_shots * _share("shots", tp.proj_shots) * usage

        # Shots — touch-efficiency nudge
        # DEFAULT (no override): nudge proj_shots by how the player's
        # shots-per-touch compares to the positional league avg. Blend 0.20, ±30%.
        if pos != "G" and "share_shots_ewm" not in _user_overrides \
                and "shots_per_touch_ewm" not in _user_overrides:
            spt_ewm  = _nan(float(f.get("shots_per_touch_ewm", LG_SHOTS_PER_TOUCH.get(pos, 0.20))),
                            LG_SHOTS_PER_TOUCH.get(pos, 0.20))
            lg_spt   = LG_SHOTS_PER_TOUCH.get(pos, 0.20)
            if lg_spt > 0 and spt_ewm > 0:
                spt_ratio  = spt_ewm / lg_spt
                spt_nudge  = 1.0 + 0.20 * (spt_ratio - 1.0)
                spt_nudge  = min(max(spt_nudge, 0.70), 1.30)
                proj_shots = proj_shots * spt_nudge

        # OVERRIDE: user set shots_per_touch directly — scale shots by the ratio
        # to the player's own baseline (SHOTS ONLY; SOG follows since SOG = shots
        # × sog_rate, which is expected). Reconcile-protected via shots flag below.
        if pos != "G" and "share_shots_ewm" not in _user_overrides \
                and "shots_per_touch_ewm" in _user_overrides:
            cur  = _nan(float(f.get("shots_per_touch_ewm", 0.0)), 0.0)
            base = _nan(float(f.get("_baseline_shots_per_touch_ewm", 0.0)), 0.0)
            if base > 1e-6 and cur > 0:
                proj_shots = proj_shots * min(max(cur / base, 0.25), 4.0)

        # SOG rate — DEFAULT uses the model value. OVERRIDE: user sets the fraction
        # of shots that are on goal directly (affects SOG ONLY, not shots/goals).
        sog_rate = _nan(float(f.get("sog_rate_ewm", LG_SOG_RATE)), LG_SOG_RATE)
        sog_rate = min(max(sog_rate, 0.20), 1.0)
        proj_sog = proj_shots * sog_rate

        # Ground balls, TOs
        proj_gb = max(_nan(float(f.get("ground_balls_ewm", pos_def.get("gb_pg", 1.0))), pos_def.get("gb_pg", 1.0)) * usage, 0.0)
        proj_to = max(_nan(float(f.get("turnovers_ewm", pos_def.get("to_pg", 0.5))), pos_def.get("to_pg", 0.5)) * usage, 0.0)
        proj_cto = max(_nan(float(f.get("caused_turnovers_ewm", pos_def.get("cto_pg", 0.2))), pos_def.get("cto_pg", 0.2)) * usage, 0.0)

        # 2pt split — blend intent signal with outcome signal
        # two_pt_rate_ewm: outcome-based (2pt_goals/goals) — what actually converted
        # two_pt_shot_rate_ewm: intent-based (2pt_shots/shots) — what was attempted
        # 50/50 blend uses both; intent rate is less luck-dependent but needs conversion
        # context. If user overrode two_pt_rate_ewm directly, use only that value.
        # The 2pt rate here is a share of GOALS (proj_2pt = goals x rate). The old
        # blend put 60% weight on two_pt_shot_rate, a share of SHOTS: two-pointers
        # convert at roughly a third of the one-point rate, so a player taking 20%
        # of shots from distance scores far fewer than 20% of goals that way
        # (D/LSM priors of 0.63-0.67 made every defender goal ~0.45 two-pointers).
        # Intent is now converted to a goal share before blending:
        #     goal_share = s*c2 / (s*c2 + (1-s)*c1)
        # with s = shot share from distance, c2/c1 the league conversion rates.
        two_rate_outcome = _nan(float(f.get("two_pt_rate_ewm", LG_2PT_RATE)), LG_2PT_RATE)
        if "two_pt_rate_ewm" in _user_overrides:
            two_rate = two_rate_outcome
        else:
            two_sr = _nan(float(f.get("two_pt_shot_rate_ewm", LG_2PT_SHOT_RATE.get(pos, LG_2PT_RATE))),
                          LG_2PT_SHOT_RATE.get(pos, LG_2PT_RATE))
            two_sr = min(max(two_sr, 0.0), 1.0)
            intent_goal_share = (two_sr * LG_2PT_CONV) / max(
                two_sr * LG_2PT_CONV + (1.0 - two_sr) * LG_1PT_CONV, 1e-6)
            two_rate = 0.60 * intent_goal_share + 0.40 * two_rate_outcome
        two_rate = min(max(two_rate, 0.0), 0.45)
        proj_2pt = proj_goals * two_rate
        proj_1pt = max(proj_goals - proj_2pt, 0.0)
        proj_points = proj_1pt + 2.0 * proj_2pt + proj_assists

        # Saves (goalie only) — using correct denominator
        if pos == "G":
            sv_pct = _nan(float(f.get("bayes_save_pct", LG_SAVE_PCT)), LG_SAVE_PCT)
            sv_pct = min(max(sv_pct, 0.30), 0.80)
            proj_saves = tp.proj_sog * sv_pct   # opp SOG assigned by orchestrator
            proj_sv_pct = sv_pct
        else:
            proj_saves = 0.0
            proj_sv_pct = 0.0

        # FO
        if pos == "FO":
            # If the user explicitly overrode bayes_fo_pct, honour it directly and
            # derive proj_fo from it so the override is fully reflected in win count.
            if "bayes_fo_pct" in _user_overrides:
                fo_pct = _nan(float(f.get("bayes_fo_pct", LG_FO_PCT)), LG_FO_PCT)
                fo_pct = min(max(fo_pct, 0.25), 0.75)
                # Direct projection: override_rate * league_faceoffs_per_game * usage.
                # This is the most intuitive interpretation — 70% FO rate = 70% of
                # ~26 faceoffs = ~18.2 wins. The _reconcile FO rescale is bypassed
                # for this player so the override is fully preserved.
                proj_fo = max(fo_pct * LG_FOS_PER_GAME * usage, 0.0)
            else:
                # Player-driven FO rate. The specialist takes ~92% of the team's
                # faceoffs, so faceoffs are really a player stat. Backtest of what
                # predicts a specialist's next-game FO%:
                #   EWM(hl=8) of fo_pct  — MAE 0.114, corr 0.31 (best single base)
                #   career bayes_fo_pct  — MAE 0.116, corr 0.25 (staler)
                # so use fo_pct_ewm as the base, falling back to bayes then league.
                # The opponent (log5) matchup adjustment is applied post-reconcile
                # in _assign_faceoff_from_specialist, where both specialists are
                # known — it lifts corr 0.31 -> 0.42 and removes the +0.02 bias.
                base_fo = f.get("fo_pct_ewm")
                try:
                    base_fo = float(base_fo)
                    if np.isnan(base_fo) or base_fo <= 0:
                        raise ValueError
                except (TypeError, ValueError):
                    base_fo = _nan(float(f.get("bayes_fo_pct", LG_FO_PCT)), LG_FO_PCT)
                fo_pct = min(max(base_fo, 0.25), 0.75)
                # Win count set from rate × specialist pool × usage. The final
                # wins are (re)computed post-reconcile in _assign_faceoff_from_
                # specialist so the player rate isn't rescaled to a team aggregate.
                proj_fo = max(fo_pct * LG_SPECIALIST_FOS_PER_GAME * usage, 0.0)
            proj_fo_pct = fo_pct
        else:
            proj_fo = 0.0
            proj_fo_pct = 0.0

        # Zero-inflation probabilities
        z_goals = _nan(float(f.get("zero_rate_goals", ZERO_RATE.get(f"{pos}_goals", 0.6))), 0.6)
        z_assists = _nan(float(f.get("zero_rate_assists", ZERO_RATE.get(f"{pos}_assists", 0.75))), 0.75)

        confidence = min(0.40 + 0.025 * gp, 0.85)

        # Goalie clean save rate — passed to simulator to adjust variance.
        # Use 0-fallback because global fill zeros this for non-G positions;
        # for goalies, 0 means no data so fall back to league average.
        _csr_raw = float(f.get("clean_save_rate_ewm", 0.0) or 0.0)
        csr = _csr_raw if _csr_raw > 0.01 else LG_CLEAN_SAVE_RATE
        csr = min(max(csr, 0.0), 1.0)

        fo_pct_was_overridden  = pos == "FO" and "bayes_fo_pct" in _user_overrides
        # Per-stat override flags — pin the stat the user actually shaped so
        # _reconcile redistributes the REST of the team around it (team total held)
        # instead of rescaling the user's change away. Each rating pins only its
        # own stat: goal levers→goals, assist levers→assists, shot levers→shots.
        #   shot_pct_ewm also pins goals (it directly scales proj_goals).
        #   assist_conv / pass_per_touch pin assists (they directly scale assists).
        #   shots_per_touch pins shots (directly scales shots).
        goals_was_overridden   = any(k in _user_overrides for k in ("share_goals_ewm", "shot_pct_ewm"))
        assists_was_overridden = any(k in _user_overrides for k in
                                     ("share_assists_ewm", "assist_conv_ewm", "pass_per_touch_ewm"))
        shots_was_overridden   = any(k in _user_overrides for k in
                                     ("share_shots_ewm", "shots_per_touch_ewm"))

        # Opponent defensive context — applied after all share/touch nudges and
        # after override flags are known. Suppresses goals and shots when facing a
        # tough defense. Bypassed when user has explicitly overridden those stats.
        # (A per-player opponent-defence multiplier used to be applied here. Every
        # free player got the same factor and _reconcile then rescaled them back to
        # the team total, so it cancelled; it only shifted volume between free and
        # user-pinned players. Opponent defence enters once, in the team total.)
        raw = PlayerProjection(
            player_id=pid, full_name=name, team_id=tid, position=pos,
            proj_goals=max(proj_goals, 0.0),
            proj_1pt_goals=max(proj_1pt, 0.0),
            proj_2pt_goals=max(proj_2pt, 0.0),
            proj_assists=max(proj_assists, 0.0),
            proj_points=max(proj_points, 0.0),
            proj_shots=max(proj_shots, 0.0),
            proj_sog=max(proj_sog, 0.0),
            proj_ground_balls=max(proj_gb, 0.0),
            proj_turnovers=max(proj_to, 0.0),
            proj_caused_turnovers=max(proj_cto, 0.0),
            proj_saves=max(proj_saves, 0.0),
            proj_save_pct=max(proj_sv_pct, 0.0),
            proj_faceoff_wins=max(proj_fo, 0.0),
            proj_faceoff_pct=proj_fo_pct,
            zero_prob_goals=z_goals,
            zero_prob_assists=z_assists,
            confidence=confidence,
            clean_save_rate=csr,
        )
        capped = self._apply_caps(raw)
        capped._fo_pct_overridden  = fo_pct_was_overridden
        capped._goals_overridden   = goals_was_overridden
        capped._assists_overridden = assists_was_overridden
        capped._shots_overridden   = shots_was_overridden
        capped._sog_overridden     = "sog_rate_ewm" in _user_overrides
        # Pure bottom-up anchor estimates for two-way reconciliation (0 if none).
        capped._goal_anchor   = _goal_anchor_val
        capped._assist_anchor = _assist_anchor_val
        # Touches (UI reframe of usage): baseline = player's touches_ewm (the
        # count at usage 1.0); projected = baseline × usage. Lets the depth chart
        # expose a concrete projected-touches control that maps to the multiplier.
        _base_touch = _nan(float(f.get("touches_ewm", LG_TOUCHES.get(pos, 0.0))),
                           LG_TOUCHES.get(pos, 0.0))
        capped.baseline_touches = max(_base_touch, 0.0)
        # Use the pre-nudge usage the depth-chart control edits, so the displayed
        # projected touches round-trips exactly with what the user enters
        # (touches = baseline × usage_input, usage_input = entered / baseline).
        capped.proj_touches     = max(_base_touch * usage_input, 0.0)
        # Per-stat volatility overrides (dispersion index) — sim-only; reshape the
        # tails for X+/milestone pricing, mean projection preserved.
        for _vk in ("var_index_goals", "var_index_assists", "var_index_shots",
                    "var_index_sog", "var_index_saves", "var_index_fo_wins"):
            if _vk in _user_overrides:
                _vv = _nan(float(f.get(_vk, 0.0)), 0.0)
                if _vv > 0:
                    setattr(capped, _vk, _vv)
        return capped

    def _apply_caps(self, p: PlayerProjection) -> PlayerProjection:
        # The 2pt share is taken before capping and re-applied after, so a capped
        # goal total keeps its split. (Goals used to be rebuilt as 1pt + 2pt AFTER
        # the cap, which undid every goal cap.)
        r2 = p.proj_2pt_goals / p.proj_goals if p.proj_goals > 0 else 0.0
        caps = POS_CAPS.get(p.position, {})
        for stat, cap in caps.items():
            attr = f"proj_{stat}"
            if hasattr(p, attr):
                setattr(p, attr, min(getattr(p, attr), cap))
        for attr in vars(p):
            if attr.startswith("proj_") and isinstance(getattr(p, attr), float):
                if getattr(p, attr) < 0:
                    setattr(p, attr, 0.0)
        p.proj_2pt_goals = p.proj_goals * r2
        p.proj_1pt_goals = p.proj_goals - p.proj_2pt_goals
        p.proj_points = p.proj_1pt_goals + 2.0 * p.proj_2pt_goals + p.proj_assists
        return p

    def _reconcile(self, projs: List[PlayerProjection], tp: TeamProjection) -> List[PlayerProjection]:
        """
        Rescale active player projections so their sums match the team projection.

        Uses full proportional rescaling (not 80/20 soft blend). This is necessary
        because the share sums across a multi-season roster are typically 2-3×
        the team total due to historical players no longer on the roster. Full
        rescaling ensures player prop lines are consistent with team-level totals.
        """
        active = [p for p in projs if p.active]
        if not active:
            return projs

        # ── Two-way reconciliation (keystone) ─────────────────────────────
        # The default reconcile is ONE-WAY: it force-rescales players so their
        # sum equals the team total exactly, treating the team total as gospel.
        # That erases the LEVEL of player-specific signal (ranking survives, but
        # a player the model believes in can't lift the team total at all).
        #
        # Two-way: where players have a genuine BOTTOM-UP anchor (their own
        # volume×rate — goals & assists, set in _project_player), let the active
        # players' summed anchors nudge the team total a SMALL amount before we
        # rescale. The team model stays dominant (it's well-calibrated — team
        # goal MAE 3.67, and every attempt to move it directly made it worse),
        # so the blend weight is deliberately small and the result is clamped to
        # within ±8% of the original team total. This gives collective player
        # evidence a voice without letting noisy sums drag the team projection.
        def _two_way_total(stat: str, team_total: float, anchor_attr: str) -> float:
            if team_total <= 0:
                return team_total
            # Sum pure bottom-up anchors over active players that HAVE one.
            anchors = [getattr(p, anchor_attr, 0.0) for p in active]
            anchored = [a for a in anchors if a and a > 0]
            if len(anchored) < 3:
                return team_total  # too little bottom-up evidence — trust team
            # Anchors are pre-lever player estimates; scale by the user's offence
            # lever so the lever is not pulled back toward the unadjusted players.
            bottom_up = sum(anchored) * getattr(tp, "off_mult", 1.0)
            # Coverage: how much of the team total do anchored players explain?
            # Low coverage (few anchored players) -> trust team total more.
            coverage = min(bottom_up / team_total, 1.0)
            LAMBDA = 0.20  # max pull toward bottom-up; small by design
            w = LAMBDA * coverage
            blended = (1.0 - w) * team_total + w * bottom_up
            # Clamp: never move the team total more than ±8%.
            lo, hi = team_total * 0.92, team_total * 1.08
            return min(max(blended, lo), hi)

        tw_goals   = _two_way_total("goals", tp.proj_goals, "_goal_anchor")
        tw_assists = _two_way_total("assists", tp.proj_assists, "_assist_anchor")
        # Sync the team projection to the two-way totals so team-level output
        # (score, totals, win prob) and player props stay consistent — the whole
        # point is that player evidence gets a (small) voice in the team total.
        if tp.proj_goals > 0 and tw_goals != tp.proj_goals:
            r2_team = tp.proj_2pt_goals / tp.proj_goals
            tp.proj_2pt_goals = tw_goals * r2_team
            tp.proj_1pt_goals = tw_goals - tp.proj_2pt_goals
            tp.proj_scores = tp.proj_1pt_goals + 2.0 * tp.proj_2pt_goals
        tp.proj_goals   = tw_goals
        tp.proj_assists = tw_assists

        def _rescale(stat: str, team_total: float):
            """
            Proportionally rescale active player projections to match team total.
            Only players whose specific stat was explicitly overridden are held fixed;
            players whose other stats were overridden are still free for this stat.
            This means overriding a player's goal share does not accidentally pin
            their assists or shots during reconcile.
            """
            if team_total <= 0:
                return
            flag = f"_{stat}_overridden"
            if stat == "sog":
                # SOG is pinned if the user pinned shots (sog = shots × sog_rate)
                # OR overrode the sog_rate itself. Either way, hold this player's
                # SOG and redistribute the rest of the team's SOG around it.
                overridden = [p for p in active
                              if getattr(p, "_shots_overridden", False)
                              or getattr(p, "_sog_overridden", False)]
                free = [p for p in active if p not in overridden]
                fixed_sum = sum(getattr(p, "proj_sog", 0.0) for p in overridden)
                free_sum  = sum(getattr(p, "proj_sog", 0.0) for p in free)
                remaining = max(team_total - fixed_sum, 0.0)
                if free_sum > 0 and remaining > 0:
                    scale = remaining / free_sum
                    for p in free:
                        p.proj_sog = max(p.proj_sog * scale, 0.0)
                return
            overridden = [p for p in active if getattr(p, flag, False)]
            free       = [p for p in active if not getattr(p, flag, False)]
            fixed_sum  = sum(getattr(p, f"proj_{stat}", 0.0) for p in overridden)
            free_sum   = sum(getattr(p, f"proj_{stat}", 0.0) for p in free)
            remaining  = max(team_total - fixed_sum, 0.0)
            if free_sum > 0 and remaining > 0:
                scale = remaining / free_sum
                for p in free:
                    orig = getattr(p, f"proj_{stat}", 0.0)
                    setattr(p, f"proj_{stat}", max(orig * scale, 0.0))
            elif free_sum > 0 and remaining == 0:
                # All team volume consumed by overridden players — zero out the rest
                for p in free:
                    setattr(p, f"proj_{stat}", 0.0)

        _rescale("goals", tw_goals)
        _rescale("assists", tw_assists)
        _rescale("shots", tp.proj_shots)
        _rescale("ground_balls", tp.proj_ground_balls)
        _rescale("turnovers", tp.proj_turnovers)
        # Rescale SOG after shots so proj_sog stays consistent with rescaled proj_shots.
        # Without this, proj_sog can exceed proj_shots for players whose shots were
        # scaled down, causing the sog NegBin draw in simulate_players to be biased high.
        _rescale("sog", tp.proj_sog)
        # SOG can never exceed shots (a shot-on-goal is a shot). Enforce after all
        # rescaling — matters when a sog_rate override + redistribution pushes a
        # player's SOG above their shot count.
        for p in active:
            if p.proj_sog > p.proj_shots:
                p.proj_sog = p.proj_shots

        fo_players = [p for p in active if p.position == "FO"]
        # If any FO player has an explicit bayes_fo_pct override, their individual
        # proj_faceoff_wins already reflects the user's intent — do not rescale them
        # back to the team total (which would erase the override). Only rescale
        # players whose fo_wins came from the model, not from a user override.
        fo_overridden = {p.player_id for p in fo_players
                         if getattr(p, "_fo_pct_overridden", False)}
        fo_free = [p for p in fo_players if p.player_id not in fo_overridden]
        fo_sum = sum(p.proj_faceoff_wins for p in fo_free)
        overridden_sum = sum(p.proj_faceoff_wins for p in fo_players
                             if p.player_id in fo_overridden)
        remaining_total = max(tp.proj_faceoff_wins - overridden_sum, 0.0)
        if fo_free and fo_sum > 0 and remaining_total > 0:
            scale = remaining_total / fo_sum
            for p in fo_free:
                p.proj_faceoff_wins = max(p.proj_faceoff_wins * scale, 0.0)
        elif fo_free and fo_sum > 0 and not fo_overridden:
            # No overrides anywhere — standard rescale to team total
            scale = tp.proj_faceoff_wins / fo_sum
            for p in fo_free:
                p.proj_faceoff_wins = max(p.proj_faceoff_wins * scale, 0.0)

        # 2pt goals: keep each player's relative 2pt tendency, but scale so the
        # roster's 2pt goals add up to the team's (player 2pt used to be left at
        # its own ratio and summed to ~1.5x the team, inflating every points prop).
        # Players hitting the 0.6 x goals cap are fixed there and the excess is
        # re-spread over the rest (water-filling), so the sum still lands on the team.
        raw2 = {p.player_id: max(p.proj_2pt_goals, 0.0) if p.proj_goals > 0 else 0.0 for p in active}
        cap2 = {p.player_id: 0.6 * max(p.proj_goals, 0.0) for p in active}
        out2 = {pid: 0.0 for pid in raw2}
        free = {pid for pid, v in raw2.items() if v > 0}
        target = min(tp.proj_2pt_goals, sum(cap2.values()))
        for _ in range(len(active) + 1):
            remaining = target - sum(out2[pid] for pid in raw2 if pid not in free)
            sfree = sum(raw2[pid] for pid in free)
            if sfree <= 0 or remaining <= 0:
                break
            k2 = remaining / sfree
            over = {pid for pid in free if raw2[pid] * k2 > cap2[pid]}
            if not over:
                for pid in free:
                    out2[pid] = raw2[pid] * k2
                break
            for pid in over:
                out2[pid] = cap2[pid]
            free -= over
        for p in active:
            g = p.proj_goals
            t2 = out2[p.player_id] if g > 0 else 0.0
            p.proj_2pt_goals = t2
            p.proj_1pt_goals = g - t2
            p.proj_points = p.proj_1pt_goals + 2.0 * p.proj_2pt_goals + p.proj_assists
        return projs

    def _zero(self, p: PlayerProjection) -> PlayerProjection:
        for attr in list(vars(p).keys()):
            if attr.startswith("proj_") and isinstance(getattr(p, attr), float):
                setattr(p, attr, 0.0)
        return p


# ---------------------------------------------------------------------------
# Class 5: GameSimulator  (corrected distributions)
# ---------------------------------------------------------------------------

class GameSimulator:
    """
    Monte Carlo simulation with distribution assumptions matched to data.

    Team goals: truncated Normal (var/mean = 0.854, underdispersed)
    Player goals/assists: zero-inflated NegBin (61-78% zero rate)
    Player shots: NegBin (var/mean = 3.03)
    FO wins: Normal (specialists are consistent)
    Saves: NegBin (moderate variance)
    """

    def __init__(self, n_sims: int = N_SIMS, seed: int = 42):
        self.n_sims = n_sims
        self.seed = seed
        # Correlation matrices keyed by frozenset of player_ids — built lazily
        self._corr_cache: Dict[frozenset, np.ndarray] = {}

    def correlation_for(self, player_games: pd.DataFrame, player_ids: List[str]) -> Optional[np.ndarray]:
        """Goal correlation matrix for exactly these players, from games they
        played together (any team). Pairs with < 6 shared games get 0. Cached."""
        key = (id(player_games), tuple(player_ids))
        if key in self._corr_cache:
            return self._corr_cache[key]
        pg = player_games[player_games["player_id"].astype(str).isin(player_ids)]
        out = None
        if not pg.empty:
            piv = pg.pivot_table(index="game_id", columns=pg["player_id"].astype(str),
                                 values="goals", aggfunc="sum")
            n = len(player_ids)
            corr = np.eye(n)
            for i in range(n):
                for j in range(i + 1, n):
                    a, b = player_ids[i], player_ids[j]
                    if a in piv and b in piv:
                        sh = piv[[a, b]].dropna()
                        if len(sh) >= 6 and sh[a].std() > 0 and sh[b].std() > 0:
                            r = float(np.clip(np.corrcoef(sh[a], sh[b])[0, 1], -0.95, 0.95))
                            corr[i, j] = corr[j, i] = r
            out = corr
        self._corr_cache[key] = out
        return out

    @staticmethod
    def build_team_correlation(player_games: pd.DataFrame, team_id: str,
                               top_n: int = 4) -> Optional[np.ndarray]:
        """
        Estimate a goal-correlation matrix for the top-N scorers on a team
        from historical per-game data.

        Returns an (N x N) correlation matrix, or None if insufficient data.
        Only players with >= 6 shared games are included; others get rho=0.
        """
        pg = player_games
        if pg.empty or "goals" not in pg.columns:
            return None
        team_rows = pg[pg["team_id"] == team_id][["player_id", "game_id", "goals"]].copy()
        if team_rows.empty:
            return None
        # Pivot to wide: rows=games, cols=players
        pivot = team_rows.pivot_table(index="game_id", columns="player_id",
                                      values="goals", aggfunc="sum").fillna(0)
        if pivot.shape[1] < 2:
            return None
        # Select top-N by mean goals
        top_players = pivot.mean().nlargest(top_n).index.tolist()
        sub = pivot[top_players]
        if len(sub) < 8:
            return None
        # Pairwise correlation with shared-games check
        n = len(top_players)
        corr = np.eye(n)
        for i in range(n):
            for j in range(i + 1, n):
                shared = sub[[top_players[i], top_players[j]]].dropna()
                if len(shared) >= 6:
                    r = float(np.corrcoef(shared.iloc[:, 0], shared.iloc[:, 1])[0, 1])
                    r = float(np.clip(r, -0.95, 0.95))
                else:
                    r = 0.0
                corr[i, j] = corr[j, i] = r
        return corr

    def simulate_game(self, home_proj: TeamProjection, away_proj: TeamProjection) -> GameSimulation:
        rng = np.random.default_rng(self.seed)
        n = self.n_sims

        # Team goals: truncated Normal
        # Sigma from data (~3.1) blended with team's own std rating if available
        mu_h = max(float(home_proj.proj_goals) + HOME_GOALS_EDGE / 2.0, 0.5)
        mu_a = max(float(away_proj.proj_goals) - HOME_GOALS_EDGE / 2.0, 0.5)

        home_goals = _trunc_normal_sample(rng, mu_h, TEAM_GOAL_SIGMA_BASE, n, lo=0.0)
        away_goals = _trunc_normal_sample(rng, mu_a, TEAM_GOAL_SIGMA_BASE, n, lo=0.0)

        # Round to nearest integer for discrete scoring.
        # np.floor was used previously but introduces a systematic ~0.5-goal
        # downward bias per team (E[floor(X)] ≈ mu - 0.5 for continuous X).
        # np.round is unbiased: E[round(X)] ≈ mu.
        home_goals_int = np.round(home_goals).astype(int).clip(min=0)
        away_goals_int = np.round(away_goals).astype(int).clip(min=0)

        # 2pt goals: Binomial within each draw
        r_h = min(max(float(home_proj.proj_2pt_goals) / max(mu_h, 1.0), 0.01), 0.45)
        r_a = min(max(float(away_proj.proj_2pt_goals) / max(mu_a, 1.0), 0.01), 0.45)

        two_h = rng.binomial(home_goals_int, r_h)
        two_a = rng.binomial(away_goals_int, r_a)

        home_scores = (home_goals_int - two_h) + 2.0 * two_h
        away_scores = (away_goals_int - two_a) + 2.0 * two_a

        # PLL has overtime — ties are resolved, so true tie rate = 0.
        # Simulated ties (same integer score) are broken by a coin flip,
        # distributing them 50/50 to home and away.
        # PLL overtime is sudden victory: a tied regulation ends with one more goal
        # by the overtime winner. It used to be settled by a coin flip on the win
        # flag only, leaving margin 0 and the total one goal short in every tied
        # sim (several % of sims): spread and total prices and the players' goal
        # draws never saw the OT goal. The OT goal is added to both.
        tied = home_scores == away_scores
        p_ot_home = mu_h / (mu_h + mu_a)
        ot_home = tied & (rng.random(n) < p_ot_home)
        ot_away = tied & ~ot_home
        ot_two_h = ot_home & (rng.random(n) < r_h)
        ot_two_a = ot_away & (rng.random(n) < r_a)
        home_goals_int = home_goals_int + ot_home
        away_goals_int = away_goals_int + ot_away
        home_scores = home_scores + ot_home * (1.0 + ot_two_h)
        away_scores = away_scores + ot_away * (1.0 + ot_two_a)
        home_goals = home_goals_int.astype(float)
        away_goals = away_goals_int.astype(float)
        home_wins = home_scores > away_scores
        away_wins = away_scores > home_scores

        home_win_prob = float(np.mean(home_wins))
        away_win_prob = float(np.mean(away_wins))
        tie_prob = 0.0   # resolved by OT
        spread_home = float(np.mean(home_scores - away_scores))     # expected margin (home - away)
        expected_total = float(np.mean(home_scores + away_scores))

        return GameSimulation(
            n_sims=n,
            home_goals=home_goals,
            away_goals=away_goals,
            home_scores=home_scores,
            away_scores=away_scores,
            home_win_prob=home_win_prob,
            away_win_prob=away_win_prob,
            tie_prob=tie_prob,
            expected_total=expected_total,
            spread_home=spread_home,
            total_distribution=home_scores + away_scores,
            margin_distribution=home_scores - away_scores,
        )

    def simulate_players(
        self,
        player_projs: List[PlayerProjection],
        team_goal_draws: np.ndarray,
        team_proj_goals: float,
        opp_save_pct: float = LG_SAVE_PCT,
        player_games: Optional[pd.DataFrame] = None,
        game_total_goals: Optional[np.ndarray] = None,
    ) -> List[PlayerSimulation]:
        """
        Simulate player stats. Player goals conditioned on team goal draws.
        Uses zero-inflated NegBin for goals and assists.

        opp_save_pct: opponent goalie's projected save%. Used to scale each
        player's proj_goals before drawing so that a strong goalie matchup
        tightens the goal distribution and a weak goalie widens it.
        The scaling is relative to the league average save% so a league-average
        goalie has no effect (scale = 1.0).
        """
        # Own random stream per team: both teams used seed+1, so home player i and
        # away player i drew identical uniforms (their outcomes were perfectly
        # rank-correlated across teams).
        team_key = next((p.team_id for p in player_projs if p.team_id), "")
        rng = np.random.default_rng([self.seed, 1, sum(ord(c) * 31 ** i for i, c in enumerate(str(team_key))) % (2 ** 31)])
        n = self.n_sims
        active = [p for p in player_projs if p.active]
        results = []

        # Goalie quality adjustment: scale player goal projections relative to
        # league-average save%. A goalie at 0.60 sv% (vs 0.537 avg) reduces
        # effective goal probability by ~(1 - 0.60) / (1 - 0.537) = 0.86.
        # Cap adjustment to ±20% so extreme outliers don't dominate.
        opp_sv = min(max(float(opp_save_pct), 0.30), 0.75)
        goalie_adj = min(max((1.0 - opp_sv) / max(1.0 - LG_SAVE_PCT, 0.01), 0.80), 1.20)

        def _zinb(mu: float, phi_key: str, zero_prob: float,
                  phi_override: Optional[float] = None) -> np.ndarray:
            """Zero-inflated NegBin draw. phi_override lets a caller set the
            dispersion directly (used by the per-player goals variance override);
            it changes tail fatness / X+ prices while the mean stays = mu.

            ``zero_prob`` is the measured rate of scoreless games, i.e. the
            TOTAL probability of zero we want the draw to reproduce. The NegBin
            supplies part of that mass on its own, so only the shortfall is
            added as explicit inflation — see :func:`_solve_excess_zero`. Passing
            ``zero_prob`` straight through would stack the two and systematically
            underprice every over.
            """
            mu = max(mu, 0.01)
            phi = phi_override if phi_override is not None else PHI_PLAYER.get(phi_key, 2.0)
            z = _solve_excess_zero(mu, phi, _cap_zero_rate(zero_prob, mu))
            nb_n, nb_p = _negbinom_params(mu / max(1.0 - z, 0.01), phi)
            is_zero = rng.random(n) < z
            counts = rng.negative_binomial(nb_n, nb_p, n).astype(float)
            return np.where(is_zero, 0.0, counts)

        def _nb(mu: float, phi_key: str, phi_override: Optional[float] = None) -> np.ndarray:
            mu = max(mu, 0.01)
            phi = phi_override if phi_override is not None else PHI_PLAYER.get(phi_key, 2.0)
            nb_n, nb_p = _negbinom_params(mu, phi)
            return rng.negative_binomial(nb_n, nb_p, n).astype(float)

        def _pin_mean(draw: np.ndarray, target_mu: float) -> np.ndarray:
            """Rebalance an integer count array so its sample mean == target_mu
            exactly, by moving a minimal number of counts by ±1. Preserves the
            fattened upper tail (X+ prices) while keeping the O/U line fixed."""
            diff = int(round(float(np.sum(draw)) - target_mu * n))
            if diff > 0:  # too many — decrement random positive draws
                pos = np.flatnonzero(draw > 0)
                if pos.size:
                    pick = rng.choice(pos, size=min(diff, pos.size), replace=False)
                    draw[pick] -= 1.0
            elif diff < 0:  # too few — increment random draws
                pick = rng.choice(n, size=min(-diff, n), replace=False)
                draw[pick] += 1.0
            return draw

        def _draw_zinb_var(mu: float, phi_key: str, zero_prob: float,
                           phi_override: Optional[float]) -> np.ndarray:
            """ZINB draw; if a volatility override is active, pin the mean so the
            projection/O-U line is unchanged and only the tails reshape."""
            d = _zinb(mu, phi_key, zero_prob, phi_override=phi_override)
            return _pin_mean(d, max(mu, 0.01)) if phi_override is not None else d

        def _draw_nb_var(mu: float, phi_key: str,
                         phi_override: Optional[float]) -> np.ndarray:
            d = _nb(mu, phi_key, phi_override=phi_override)
            return _pin_mean(d, max(mu, 0.01)) if phi_override is not None else d

        # Collect raw goal draws for conditioning
        raw_goals: Dict[str, np.ndarray] = {}
        raw_assists: Dict[str, np.ndarray] = {}
        raw_shots: Dict[str, np.ndarray] = {}

        field = [p for p in active if p.position != "G"]
        goalies = [p for p in active if p.position == "G"]

        for pp in field:
            # Scale proj_goals by goalie_adj before drawing so the distribution
            # reflects the specific goalie matchup. Assists and shots are not
            # scaled — only goal-scoring is directly suppressed by the goalie.
            adj_goals = pp.proj_goals * goalie_adj
            # Per-player volatility overrides: convert the user's dispersion index
            # (variance/mean) to a NegBin phi so the tails (X+ prices) widen or
            # tighten. _draw_with_var keeps the sample MEAN pinned to the target
            # (the O/U line does not move) via a minimal integer rebalance, so the
            # override reshapes only the tails.
            _gphi = (_var_index_to_phi(pp.var_index_goals, adj_goals)
                     if pp.var_index_goals is not None else None)
            # Goals are team-conditioned below (per-sim rescale), which itself pins
            # the mean; don't _pin_mean here (it fights the per-sim scale). Just
            # draw at the chosen dispersion — stochastic rounding in conditioning
            # keeps the mean honest.
            raw_goals[pp.player_id] = _zinb(
                adj_goals, "goals", pp.zero_prob_goals, phi_override=_gphi)
            _aphi = (_var_index_to_phi(pp.var_index_assists, pp.proj_assists)
                     if pp.var_index_assists is not None else None)
            raw_assists[pp.player_id] = _draw_zinb_var(
                pp.proj_assists, "assists", pp.zero_prob_assists, _aphi)
            _shphi = (_var_index_to_phi(pp.var_index_shots, pp.proj_shots)
                      if pp.var_index_shots is not None else None)
            raw_shots[pp.player_id] = _draw_nb_var(pp.proj_shots, "shots", _shphi)

        # Player correlation adjustment via Cholesky decomposition.
        # Applies to the top-N field players on the team (by proj_goals).
        # Converts independent uniform percentile ranks to correlated ranks, then
        # maps back through each player's own marginal CDF.
        # This preserves marginal distributions (P10/P50/P90 unchanged) while
        # making joint draws realistically correlated (teammates share possessions).
        if field and player_games is not None and len(field) >= 2:
            try:
                top_field = sorted(field, key=lambda p: p.proj_goals, reverse=True)[:min(4, len(field))]
                top_ids = [p.player_id for p in top_field]
                corr = self.correlation_for(player_games, top_ids)
                if corr is not None and corr.shape[0] >= 2:
                    # Cholesky decomposition of correlation matrix
                    # Add small jitter to ensure positive definiteness
                    C = corr + np.eye(len(top_ids)) * 1e-6
                    try:
                        L = np.linalg.cholesky(C)
                    except np.linalg.LinAlgError:
                        L = None
                    if L is not None:
                        n_corr = len(top_ids)
                        # Draw independent standard normals and correlate them
                        z_indep = rng.standard_normal((n_corr, self.n_sims))
                        z_corr  = L @ z_indep   # shape (n_corr, n_sims)
                        # Convert to uniform percentile ranks [0,1]
                        from scipy.stats import norm as _snorm
                        u_corr = _snorm.cdf(z_corr)   # shape (n_corr, n_sims)
                        # Map back through each player's empirical marginal CDF
                        for i, pid in enumerate(top_ids):
                            orig = raw_goals[pid]
                            if orig.std() < 0.01:
                                continue  # all-zero draws, skip
                            sorted_orig = np.sort(orig)
                            # Map correlated quantiles to player's own distribution
                            idx = np.clip(
                                (u_corr[i] * len(sorted_orig)).astype(int),
                                0, len(sorted_orig) - 1
                            )
                            raw_goals[pid] = sorted_orig[idx]
            except Exception as exc:  # best-effort, but never silent
                logger.warning("Player correlation step skipped: %s", exc)

        # Condition field players' goals on team draw.
        #
        # Reconciled by transferring whole goals rather than by rescaling. The
        # rescale-and-round version this replaces looked mean-safe — the team
        # total was conserved — but it silently piled mass onto zero, because
        # round(1 * scale) drops to 0 whenever scale < 0.5 while 0 * scale can
        # never climb back. That cost 4-7 points of zero mass per player and put
        # fair P(Over) on 0.5-line goals props ~7 points BELOW a Poisson at the
        # player's own projected mean, i.e. the price contradicted the
        # projection. It also only hit the exact team total in ~50% of sims.
        # See _condition_to_team_total for the full argument and the measurement.
        if field and len(raw_goals) > 0:
            ordered = [pp for pp in field if pp.player_id in raw_goals]
            if ordered:
                conditioned = _condition_to_team_total(
                    rng,
                    [raw_goals[pp.player_id] for pp in ordered],
                    team_goal_draws,
                    # Projected goals is the right propensity for receiving a
                    # transferred goal: it is the same quantity that set the
                    # relative size of the draws being reconciled.
                    [max(pp.proj_goals, 1e-6) for pp in ordered],
                )
                for pp, arr in zip(ordered, conditioned):
                    raw_goals[pp.player_id] = arr.clip(min=0)

        # Build simulations
        for pp in field:
            pid = pp.player_id
            g = raw_goals.get(pid, np.zeros(n))
            two_rate = pp.proj_2pt_goals / max(pp.proj_goals, 0.01)
            two_rate = min(max(two_rate, 0.01), 0.45)
            t = rng.binomial(g.astype(int), two_rate).astype(float)
            one = np.maximum(g - t, 0)
            a = raw_assists.get(pid, np.zeros(n))
            sh = raw_shots.get(pid, np.zeros(n))
            # SOG is a SUBSET of shots, so it is thinned out of the shots draw
            # rather than drawn separately and clipped to it. The old
            # min(_nb(proj_sog), sh) wiring lost 13-38% of the projected mean --
            # the minimum of two independent draws sits below both -- which showed
            # up on the book as SOG projections running 0.788x actual and a +16.3
            # point calibration gap, the second worst market. Thinning preserves
            # the mean by construction and keeps sog <= shots in every sim.
            # See _draw_thinned for the measurement and the dispersion algebra.
            sog_rate = pp.proj_sog / max(pp.proj_shots, 0.01)
            sog = _draw_thinned(rng, sh, sog_rate, pp.var_index_sog)

            dists: Dict[str, np.ndarray] = {
                "goals": g,
                "one_pt_goals": one,
                "two_pt_goals": t,
                "assists": a,
                # CORRECT points: 1pt + 2*2pt + assists
                "points": one + 2.0 * t + a,
                "shots": sh,
                "shots_on_goal": sog,
                "ground_balls": _nb(pp.proj_ground_balls, "gb"),
            }

            proj_vals = {k: float(np.mean(v)) for k, v in dists.items()}
            prop_lines = {k: _nearest_half(float(np.median(v))) for k, v in dists.items()}

            results.append(PlayerSimulation(
                player_id=pid, full_name=pp.full_name,
                stat_distributions=dists, proj_values=proj_vals, prop_lines=prop_lines,
            ))

        for pp in goalies:
            pid = pp.player_id
            # Consistent goalies (high clean_save_rate) get tighter variance.
            # phi=120 is baseline (empirical var/mean of saves ~1.0, near-Poisson);
            # clean rate above lg_avg tightens further, below average loosens.
            # Range [70, 220] keeps var/mean within ~[1.06, 1.19] at typical mu.
            csr_ratio = pp.clean_save_rate / max(LG_CLEAN_SAVE_RATE, 0.01)
            goalie_phi = float(np.clip(PHI_PLAYER["saves"] * csr_ratio, 70.0, 220.0))
            # Saves volatility override: user-set dispersion index takes over the
            # phi (mean pinned so the saves O/U line is unchanged).
            _pin_sv = pp.var_index_saves is not None
            if _pin_sv:
                goalie_phi = _var_index_to_phi(pp.var_index_saves, max(pp.proj_saves, 0.01))
            # Playing time first, saves second. Drawing a share rather than
            # assuming a full game is what makes a short outing possible at all;
            # holding phi fixed is deliberate, because full appearances have
            # var/mean 0.88 and widening phi would corrupt the 91% of starts the
            # model already fits in order to reach the 9% it does not simulate.
            # mu is divided by E[share] first, since proj_saves is already the
            # share-averaged mean (see P_GOALIE_PARTIAL_GAME) — without that the
            # mixture would double-count the backup's share and cut the
            # projection ~3%.
            sv = _draw_goalie_saves(
                rng, max(pp.proj_saves, 0.01), goalie_phi, n,
                # A user dispersion override is an explicit statement about the
                # spread of THIS goalie's outcomes, so honour it as given and skip
                # the league playing-time mixture rather than compounding the two.
                partial_prob=0.0 if _pin_sv else P_GOALIE_PARTIAL_GAME,
            )
            if _pin_sv:
                sv = _pin_mean(sv, max(pp.proj_saves, 0.01))
            shots_faced = max(pp.proj_saves / max(pp.proj_save_pct, 0.01), 1.0)
            dists = {
                "saves": sv,
                "save_pct": np.where(
                    shots_faced > 0,
                    np.minimum(sv / max(shots_faced, 1.0), 1.0),
                    pp.proj_save_pct,
                ),
            }
            proj_vals = {k: float(np.mean(v)) for k, v in dists.items()}
            prop_lines = {"saves": _nearest_half(float(np.median(dists["saves"])))}
            results.append(PlayerSimulation(
                player_id=pid, full_name=pp.full_name,
                stat_distributions=dists, proj_values=proj_vals, prop_lines=prop_lines,
            ))

        for pp in [p for p in active if p.position == "FO"]:
            pid = pp.player_id
            existing = next((r for r in results if r.player_id == pid), None)
            if existing is not None:
                _fophi = (_var_index_to_phi(pp.var_index_fo_wins, pp.proj_faceoff_wins)
                          if pp.var_index_fo_wins is not None else None)
                tot = game_total_goals
                if FO_BINOMIAL and _fophi is None and tot is not None and len(tot) == n:
                    # Faceoffs per game = 4 quarter starts + every goal (residual sd
                    # 0.6), so the specialist's draws come from this sim's game; his
                    # wins are Binomial at his matchup rate times his share of draws.
                    # The NegBin(phi=20) it replaces ignored game state and was about
                    # twice as wide in the low tail.
                    share = min(max(pp.proj_faceoff_wins / max(pp.proj_faceoff_pct, 0.05)
                                    / max(LG_FOS_PER_GAME, 1), 0.0), 1.0)
                    taken = rng.binomial(4 + tot.astype(int), share)
                    fo_draws = rng.binomial(taken, min(max(pp.proj_faceoff_pct, 0.01), 0.99)).astype(float)
                else:
                    fo_draws = _draw_nb_var(pp.proj_faceoff_wins, "fo_wins", _fophi)
                existing.stat_distributions["faceoff_wins"] = fo_draws
                existing.proj_values["faceoff_wins"] = float(np.mean(fo_draws))
                existing.prop_lines["faceoff_wins"] = _nearest_half(float(np.median(fo_draws)))

        return results


# ---------------------------------------------------------------------------
# Class 6: Calibrator
# ---------------------------------------------------------------------------

class Calibrator:
    def __init__(self):
        self._model: Optional[LogisticRegression] = None
        self._fitted = False

    def fit(self, raw_rows: List[Dict]) -> None:
        """Fit on list of {pred_prob, actual} dicts — raw game predictions."""
        if len(raw_rows) < 15:
            logger.warning("Calibrator: only %d samples, skipping", len(raw_rows))
            return
        preds = np.array([r["pred_prob"] for r in raw_rows]).reshape(-1, 1)
        actuals = np.array([r["actual"] for r in raw_rows])
        self._model = LogisticRegression(C=1e6)
        self._model.fit(preds, actuals)
        self._fitted = True
        logger.info("Calibrator fitted on %d samples", len(raw_rows))

    def calibrate(self, p: float) -> float:
        if not self._fitted or self._model is None:
            return p
        try:
            return float(min(max(self._model.predict_proba([[p]])[0, 1], 0.01), 0.99))
        except Exception:
            return p


# ---------------------------------------------------------------------------
# Class 7: PricingEngine
# ---------------------------------------------------------------------------

# Per-market margin (hold) defaults. DraftKings does NOT use a single flat hold:
# observed live DK holds cluster by market type (tighter/low-scoring props carry
# more vig). These defaults were reverse-engineered from live DK two-way prices
# (goals ~9%, points ~8.7%, assists ~6-7%, ML ~6.8%, spread ~5.9%, total ~6.9%)
# so that entering the app's over into DK regenerates (close to) the app's under.
# Keys are canonical market/stat identifiers; see _stat_hold_key() for mapping.
DEFAULT_HOLDS: Dict[str, float] = {
    # game markets
    "moneyline":     0.065,
    "spread":        0.060,
    "total":         0.070,
    "team_total":    0.070,
    # player props
    "goals":         0.090,
    "points":        0.085,
    "assists":       0.065,
    "shots":         0.080,
    "shots_on_goal": 0.080,
    "two_pt_goals":  0.080,
    "one_pt_goals":  0.080,
    "saves":         0.080,
    "save_pct":      0.080,
    "faceoff_wins":  0.080,
    "ground_balls":  0.080,
}

# Fallback hold for any market/stat not explicitly listed above.
DEFAULT_GLOBAL_HOLD: float = 0.075


def _base_stat_key(stat: str) -> str:
    """Strip milestone suffixes ('goals_3+') and market decorations so a priced
    stat maps back to a DEFAULT_HOLDS key. Unknown keys pass through unchanged."""
    if not stat:
        return stat
    s = str(stat)
    # milestone form: "goals_3+", "assists_2+"
    m = re.match(r"^(.*?)_\d+\+?$", s)
    if m:
        s = m.group(1)
    return s


class PricingEngine:
    def __init__(self, hold_pct: float = 0.045,
                 hold_by_stat: Optional[Dict[str, float]] = None):
        # Global fallback hold (used when a stat/market has no per-stat entry).
        self.hold_pct = hold_pct
        # Per-market/per-stat holds. When provided, these override hold_pct for
        # matching keys; anything not listed falls back to hold_pct. Passing None
        # preserves the legacy single-hold behavior exactly.
        self.hold_by_stat: Dict[str, float] = dict(hold_by_stat) if hold_by_stat else {}

    def _hold_for(self, stat: Optional[str]) -> float:
        """Resolve the hold to apply for a given market/stat key."""
        if stat is None:
            return self.hold_pct
        key = _base_stat_key(stat)
        if key in self.hold_by_stat:
            return self.hold_by_stat[key]
        return self.hold_pct

    def price_game(self, gs: GameSimulation, cal: Optional[Calibrator] = None) -> GameMarket:
        h = gs.home_win_prob
        a = gs.away_win_prob
        if cal is not None and cal._fitted:
            h = cal.calibrate(h)
            a = 1.0 - h
        # tie_prob is always 0 (OT resolves ties), but guard defensively
        tie = gs.tie_prob
        if tie > 1e-6:
            split = h / max(h + a, 1e-9)
            h += tie * split
            a = 1.0 - h
        h_adj, a_adj = self._hold(max(h, 1e-4), max(a, 1e-4),
                                  hold=self._hold_for("moneyline"))

        # Market lines should be x.5 only so integer PLL scoring outcomes cannot push.
        # Model projections can still be any decimal; only priced/displayed lines are snapped.
        total_line = self._opt_line(gs.total_distribution, allow_negative=False)
        ov_p = float(np.mean(gs.total_distribution > total_line))
        ov_adj, un_adj = self._hold(max(ov_p, 1e-4), max(1.0 - ov_p, 1e-4),
                                    hold=self._hold_for("total"))

        spread_line = self._opt_line(gs.margin_distribution, allow_negative=True)
        if abs(spread_line) < 1.5:  # minimum displayed spread is 1.5
            spread_line = 1.5 if spread_line >= 0 else -1.5
        h_cover = float(np.mean(gs.margin_distribution > spread_line))
        h_spd_adj, a_spd_adj = self._hold(max(h_cover, 1e-4), max(1.0 - h_cover, 1e-4),
                                          hold=self._hold_for("spread"))

        return GameMarket(
            home_ml=self._am(h_adj), away_ml=self._am(a_adj),
            home_win_prob=round(h, 4), away_win_prob=round(a, 4),
            spread_home=round(float(spread_line), 1),
            spread_home_odds=self._am(h_spd_adj), spread_away_odds=self._am(a_spd_adj),
            total_line=round(float(total_line), 1),
            over_odds=self._am(ov_adj), under_odds=self._am(un_adj),
        )

    def price_prop(self, ps: PlayerSimulation, stat: str, line: Optional[float] = None) -> MarketLine:
        _stat_hold = self._hold_for(stat)
        if stat not in ps.stat_distributions:
            fb = ps.prop_lines.get(stat, 0.5)
            return MarketLine(stat, fb, 0.50, 0.50, "-110", "-110", round(_stat_hold, 4))
        dist = ps.stat_distributions[stat]
        if line is None:
            line = self._opt_line(dist)
        else:
            line = self._force_half_only(line)
        # Tail support: how many sims actually cleared the line. A probability
        # estimated from a handful of draws out of N_SIMS is noise, and pricing it
        # converts that noise into a four-figure payout. In 2026 a starting goalie
        # projected at exactly 0.000 saves was offered Over 0.5 at +8,554 and
        # recorded 11 — the distribution was all zeros, so the price was an
        # artefact of the sim floor, not an estimate.
        support = int(np.count_nonzero(dist > line))
        offerable, reason = True, ""
        if float(np.mean(dist)) <= 0.0:
            offerable, reason = False, "no playing-time signal (projection is zero)"
        elif support < MIN_SIM_SUPPORT:
            offerable, reason = False, f"insufficient tail support ({support} sims)"
        elif len(dist) - support < MIN_SIM_SUPPORT:
            offerable, reason = False, f"insufficient under support ({len(dist) - support} sims)"

        ov = float(support) / float(len(dist)) if len(dist) else 0.0
        # Clamp the priced probability into a band we can actually estimate, so a
        # thin tail cannot produce a five-figure price even when it is offerable.
        ov = min(max(ov, MIN_PRICE_PROB), 1.0 - MIN_PRICE_PROB)
        ov_adj, un_adj = self._hold(ov, 1.0 - ov, hold=_stat_hold)
        return MarketLine(
            stat=stat, line=line,
            fair_over_prob=round(ov, 4), fair_under_prob=round(1.0 - ov, 4),
            over_odds=self._am(ov_adj), under_odds=self._am(un_adj),
            juice=round((ov_adj + un_adj) - 1.0, 4),
            offerable=offerable, suppress_reason=reason,
        )

    def price_milestones(self, ps: PlayerSimulation, stat: str,
                         milestones: List[float]) -> List[MarketLine]:
        out = []
        for m in milestones:
            ml = self.price_prop(ps, stat, line=m - 0.5)
            ml.stat = f"{stat}_{int(m)}+"
            out.append(ml)
        return out

    def _hold(self, p1: float, p2: float,
              hold: Optional[float] = None) -> Tuple[float, float]:
        # hold=None preserves legacy behavior (uses the global self.hold_pct).
        hp = self.hold_pct if hold is None else hold
        total = p1 + p2
        if total <= 0:
            h = hp / 2
            return 0.50 + h, 0.50 + h
        t = 1.0 + hp
        a, b = (p1 / total) * t, (p2 / total) * t
        # A heavy favourite scaled by (1+hold) can pass 100% (shown as -99900).
        # Cap at 0.99 and carry the excess margin on the other side, so the
        # overround is unchanged and both prices stay real.
        cap = 0.99
        if a > cap:
            b, a = b + (a - cap), cap
        elif b > cap:
            a, b = a + (b - cap), cap
        return a, b

    def _am(self, prob: float) -> str:
        prob = min(max(prob, 0.001), 0.999)
        if prob >= 0.50:
            return str(int(-round((prob / (1.0 - prob)) * 100)))
        return "+" + str(int(round(((1.0 - prob) / prob) * 100)))

    def _opt_line(self, dist: np.ndarray, allow_negative: bool = False) -> float:
        """Return the most balanced no-push line, restricted to x.5 values.

        PLL totals, spreads, team totals, and player props are integer-scored
        outcomes, so a whole-number line can push.  Sportsbook-style display
        should therefore be 0.5, 1.5, 2.5, etc.  Spreads can be negative,
        but they still use .5 increments only.
        """
        if len(dist) == 0:
            return 0.5
        arr = np.asarray(dist, dtype=float)
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            return 0.5

        lo = float(np.percentile(arr, 1)) - (3.0 if allow_negative else 0.0)
        hi = float(np.percentile(arr, 99)) + 5.0
        if not allow_negative:
            lo = max(0.5, lo)

        cands = self._half_only_candidates(lo, hi)
        if cands.size == 0:
            return 0.5

        best, best_d = float(cands[0]), float("inf")
        for c in cands:
            d = abs(float(np.mean(arr > c)) - 0.50)
            if d < best_d:
                best_d, best = d, float(c)
        return round(float(best), 1)

    @staticmethod
    def _half_only_candidates(lo: float, hi: float) -> np.ndarray:
        """Candidates whose decimal part is always .5; excludes whole numbers."""
        if not np.isfinite(lo) or not np.isfinite(hi):
            return np.array([0.5])
        if hi < lo:
            lo, hi = hi, lo
        start = np.floor(lo) + 0.5
        if start < lo - 1e-9:
            start += 1.0
        end = np.ceil(hi) + 0.5
        return np.round(np.arange(start, end + 1e-9, 1.0), 1)

    def price_distribution(self, stat: str, dist: np.ndarray, line: Optional[float] = None,
                           allow_negative: bool = False) -> MarketLine:
        """Generic pricing helper for totals/spreads/team totals outside PlayerSimulation."""
        if line is None:
            line = self._opt_line(dist, allow_negative=allow_negative)
        else:
            line = self._force_half_only(line)
        arr = np.asarray(dist, dtype=float)
        arr = arr[np.isfinite(arr)]
        _stat_hold = self._hold_for(stat)
        if arr.size == 0:
            return MarketLine(stat, float(line), 0.50, 0.50, "-110", "-110", round(_stat_hold, 4))
        ov = float(np.mean(arr > line))
        ov_adj, un_adj = self._hold(max(ov, 1e-4), max(1.0 - ov, 1e-4), hold=_stat_hold)
        return MarketLine(
            stat=stat, line=round(float(line), 1),
            fair_over_prob=round(ov, 4), fair_under_prob=round(1.0 - ov, 4),
            over_odds=self._am(ov_adj), under_odds=self._am(un_adj),
            juice=round((ov_adj + un_adj) - 1.0, 4),
        )

    @staticmethod
    def _force_half_only(line: float) -> float:
        """Snap an arbitrary line to the nearest x.5 value, never x.0."""
        try:
            v = float(line)
        except Exception:
            return 0.5
        if not np.isfinite(v):
            return 0.5
        lower = np.floor(v) + 0.5
        upper = lower + (1.0 if lower < v else -1.0)
        candidates = [lower, upper]
        best = min(candidates, key=lambda c: abs(c - v))
        return round(float(best), 1)


# ---------------------------------------------------------------------------
# Class 8: Backtester
# ---------------------------------------------------------------------------

class Backtester:
    def __init__(self, loader: DataLoader, n_sims: int = 5_000):
        self.loader = loader
        self.n_sims = n_sims
        self.raw_rows: List[Dict] = []

    def run(self, val_seasons: Optional[List[int]] = None) -> BacktestResult:
        # Regular season only (loader default), so backtest numbers stay comparable
        # to every baseline recorded before the playoff bracket was ingested.
        tg = self.loader.load_team_games()
        current_season = int(tg["season"].max())
        if val_seasons is None:
            val_seasons = [s for s in sorted(tg["season"].unique()) if s >= 2023]

        rows = []
        self.raw_rows = []

        for _, grow in tg[tg["season"].isin(val_seasons)].drop_duplicates("game_id").iterrows():
            gid = grow["game_id"]
            gsea = int(grow["season"])
            gnum = int(grow["game_number"])

            train = tg[
                (tg["season"] < gsea) |
                ((tg["season"] == gsea) & (tg["game_number"] < gnum))
            ].copy()
            if len(train) < 30:
                continue

            game_rows = tg[tg["game_id"] == gid]
            if len(game_rows) != 2:
                continue

            home_r = game_rows[game_rows["is_home"] == 1]
            away_r = game_rows[game_rows["is_home"] == 0]
            if home_r.empty or away_r.empty:
                home_r = game_rows.iloc[[0]]
                away_r = game_rows.iloc[[1]]

            home_team = str(home_r.iloc[0]["team_id"])
            away_team = str(away_r.iloc[0]["team_id"])
            act_hg = float(home_r.iloc[0]["goals"])
            act_ag = float(away_r.iloc[0]["goals"])
            act_hs = float(home_r.iloc[0]["scores"])
            act_as = float(away_r.iloc[0]["scores"])
            act_home_win = 1 if act_hs > act_as else 0

            try:
                rb = RatingBuilder(train, pd.DataFrame())
                rb.build_team_ratings()
                tm = TeamModel()
                tm.fit(rb._tr)

                hf = rb.get_team_rating(home_team)
                af = rb.get_team_rating(away_team)
                if not hf or not af:
                    continue

                hp = tm.predict(hf, af)
                ap = tm.predict(af, hf)
                _assign_goalie_saves_team(hp, ap)
                _assign_goalie_saves_team(ap, hp)

                sim = GameSimulator(n_sims=self.n_sims, seed=42)
                gs = sim.simulate_game(hp, ap)

                row = {
                    "game_id": gid, "season": gsea,
                    "home_team": home_team, "away_team": away_team,
                    "pred_h_goals": hp.proj_goals, "pred_a_goals": ap.proj_goals,
                    "pred_total": hp.proj_goals + ap.proj_goals,
                    "pred_h_score": hp.proj_scores, "pred_a_score": ap.proj_scores,
                    "pred_total_scores": hp.proj_scores + ap.proj_scores,
                    "act_h_goals": act_hg, "act_a_goals": act_ag,
                    "act_total": act_hg + act_ag,
                    "act_h_score": act_hs, "act_a_score": act_as,
                    "act_total_scores": act_hs + act_as,
                    "pred_prob": gs.home_win_prob,
                    "actual": act_home_win,
                }
                rows.append(row)
                self.raw_rows.append({"pred_prob": gs.home_win_prob, "actual": act_home_win})
            except Exception as exc:
                logger.debug("Backtest %s failed: %s", gid, exc)

        if not rows:
            logger.warning("No backtest rows collected")
            return BacktestResult(0, 999, 999, 999, 999, 999, 0.0, 999, 999,
                                  pd.DataFrame(), [])

        df = pd.DataFrame(rows)
        mae_h = float(np.mean(np.abs(df["pred_h_goals"] - df["act_h_goals"])))
        mae_a = float(np.mean(np.abs(df["pred_a_goals"] - df["act_a_goals"])))
        mae_t = float(np.mean(np.abs(df["pred_total"] - df["act_total"])))
        rmse_t = float(np.sqrt(np.mean((df["pred_total"] - df["act_total"]) ** 2)))
        bias_t = float(np.mean(df["pred_total"] - df["act_total"]))
        mae_ts = float(np.mean(np.abs(df["pred_total_scores"] - df["act_total_scores"])))
        brier = float(np.mean((df["pred_prob"] - df["actual"]) ** 2))
        correct = float(np.mean((df["pred_prob"] > 0.5) == df["actual"].astype(bool)))

        df["prob_bucket"] = pd.cut(df["pred_prob"], bins=np.arange(0, 1.1, 0.1), right=False)
        cal_table = (
            df.groupby("prob_bucket", observed=True)
            .agg(n=("pred_prob", "count"),
                 mean_pred=("pred_prob", "mean"),
                 actual_rate=("actual", "mean"))
            .reset_index()
        )

        logger.info("Backtest: n=%d, MAE_total=%.2f, bias=%.2f, Brier=%.4f, correct=%.1f%%",
                    len(df), mae_t, bias_t, brier, correct * 100)

        return BacktestResult(
            n_games=len(df),
            mae_home_goals=round(mae_h, 3),
            mae_away_goals=round(mae_a, 3),
            mae_total_goals=round(mae_t, 3),
            rmse_total_goals=round(rmse_t, 3),
            brier_score=round(brier, 4),
            correct_winner_pct=round(correct, 4),
            mae_total_scores=round(mae_ts, 3),
            bias_total_goals=round(bias_t, 3),
            calibration_table=cal_table,
            raw_rows=self.raw_rows,
        )


# ---------------------------------------------------------------------------
# Class 9: ProjectionEngine
# ---------------------------------------------------------------------------

class ProjectionEngine:
    """Main orchestrator."""

    def __init__(self, db_path: Optional[str] = None, hold_pct: float = 0.045,
                 hold_by_stat: Optional[Dict[str, float]] = None,
                 include_postseason: bool = False):
        """include_postseason=False trains on regular-season games only — the
        default, and what every regular-season projection and backtest uses.
        Set it True to project a PLAYOFF game: ratings, the team model and the
        opponent-defense mart then also see completed postseason games.
        Two engines are cheaper than one switchable engine because ratings are
        built once at fit() time; the app caches one per value."""
        self.include_postseason = bool(include_postseason)
        self.loader = DataLoader(db_path=db_path)
        self.team_games: pd.DataFrame = pd.DataFrame()
        self.player_games: pd.DataFrame = pd.DataFrame()
        self.schedule: pd.DataFrame = pd.DataFrame()
        self.current_rosters: pd.DataFrame = pd.DataFrame()
        self.current_rosters_status: Dict[str, object] = {}
        self.team_defense: pd.DataFrame = pd.DataFrame()
        self.current_roster_filter: Optional[CurrentRosterFilter] = None
        self.rating_builder: Optional[RatingBuilder] = None
        self.team_model: Optional[TeamModel] = None
        self.player_model: Optional[PlayerModel] = None
        self.simulator = GameSimulator(n_sims=N_SIMS, seed=42)
        self.calibrator = Calibrator()
        self.pricing = PricingEngine(hold_pct=hold_pct, hold_by_stat=hold_by_stat)
        self._loaded = False
        self._fitted = False

    def _opp_defense_mult(self, opp_team_id: str, game_date: Optional[str] = None) -> float:
        """
        Compute a defensive multiplier for players facing opp_team_id.
        Uses goals_allowed_per_game vs league average from the current season.
        Credibility-weighted by games played: engages at >=4 games, full weight at 10.
        Returns a value near 1.0 — e.g. 0.92 = tough defense (8% suppression).
        Capped at ±20% to prevent early-season noise from dominating.
        """
        if self.team_defense.empty:
            return 1.0
        td = self.team_defense
        # Prefer current season; fall back to prior season if current < 4 games
        current_season = int(self.team_games["season"].max()) if not self.team_games.empty else date.today().year
        for season in [current_season, current_season - 1]:
            mask = (td["team_id"] == opp_team_id) & (td["season"] == season)
            row = td[mask]
            if row.empty:
                continue
            row = row.iloc[0]
            games = int(row.get("games", 0))
            if games < 4:
                continue
            goals_allowed_pg = float(row.get("goals_allowed_per_game", LG_GOALS))
            # League average from all teams this season
            season_rows = td[td["season"] == season]
            lg_avg = float(season_rows["goals_allowed_per_game"].mean()) if not season_rows.empty else LG_GOALS
            if lg_avg <= 0:
                return 1.0
            # Raw multiplier: tougher defense (lower goals allowed) → multiplier < 1
            raw_mult = goals_allowed_pg / lg_avg
            # Credibility: 4 games = 40%, 7 games = 70%, 10 games = 100%
            cred = min((games - 3) / 7.0, 1.0)
            # Blend toward 1.0 with credibility weight
            mult = 1.0 + cred * (raw_mult - 1.0)
            return float(np.clip(mult, 0.80, 1.20))
        return 1.0

    def load(self) -> None:
        logger.info(
            "Loading warehouse data (postseason %s)...",
            "included" if self.include_postseason else "excluded",
        )
        self.team_games = self.loader.load_team_games(self.include_postseason)
        self.player_games = self.loader.load_player_games(self.include_postseason)
        self.schedule = self.loader.load_schedule(include_completed=False)
        self.current_rosters, self.current_rosters_status = self.loader.load_current_rosters()
        self.team_defense = self.loader.load_team_defense(self.include_postseason)
        self._loaded = True
        logger.info("Loaded: %d team-game rows | %d player-game rows | %d upcoming games",
                    len(self.team_games), len(self.player_games), len(self.schedule))
        logger.info("Current roster cache: %s", self.current_rosters_status)

    def fit(self, run_backtest: bool = False) -> Optional[BacktestResult]:
        if not self._loaded:
            self.load()
        logger.info("Building ratings...")
        self.rating_builder = RatingBuilder(self.team_games, self.player_games)
        self.rating_builder.build_team_ratings()
        self.rating_builder.build_player_ratings()

        logger.info("Fitting team model...")
        tr = self.rating_builder._tr
        self.team_model = TeamModel()
        self.team_model.fit(tr if tr is not None else pd.DataFrame())

        current_team_map = self.loader.resolve_current_team(self.player_games)
        self.current_roster_filter = CurrentRosterFilter(self.current_rosters)
        # Preserve CSV load metadata while adding validation/match status.
        self.current_rosters_status = {
            **(self.current_rosters_status or {}),
            **self.current_roster_filter.status,
        }
        pr = self.rating_builder._pr
        self.player_model = PlayerModel(
            pr if pr is not None else pd.DataFrame(),
            current_team_map=current_team_map,
            current_roster_filter=self.current_roster_filter,
        )
        self._fitted = True
        logger.info("Models fitted.")

        bt_result = None
        if run_backtest:
            logger.info("Running backtest for calibration...")
            bt = Backtester(self.loader, n_sims=5_000)
            bt_result = bt.run()
            if bt.raw_rows:
                self.calibrator.fit(bt.raw_rows)
        return bt_result

    @staticmethod
    def _should_use_current_rosters(game_date: Optional[str]) -> bool:
        """Use official current roster cache for current/future game projections.

        A game counts as "current" if it is in the future OR within the last
        CURRENT_ROSTER_LOOKBACK_DAYS. The lookback is essential: PLL games are
        played across a Fri–Sun weekend, and the gameday roster scrape for that
        weekend must keep driving projections for the whole current window (and
        just-completed same-weekend games) instead of the engine flipping to a
        historical team-map the instant the game date ticks into the past. Only
        genuinely old games (backtests) fall through to historical rosters.
        """
        if not game_date:
            return True
        try:
            gd = pd.to_datetime(game_date, utc=True, errors="coerce")
            if pd.isna(gd):
                return True
            return gd.date() >= date.today() - timedelta(days=CURRENT_ROSTER_LOOKBACK_DAYS)
        except Exception:
            return True

    def project(
        self,
        home_team_id: Optional[str] = None,
        away_team_id: Optional[str] = None,
        game_date: Optional[str] = None,
        player_overrides: Optional[Dict] = None,
        active_players: Optional[Dict] = None,
        starter_goalies: Optional[Dict[str, str]] = None,
        team_adjustments: Optional[Dict[str, Dict]] = None,
        team_rating_overrides: Optional[Dict[str, Dict]] = None,
    ) -> ProjectionResult:
        """
        Parameters
        ----------
        starter_goalies       : {team_id: player_id}
        team_adjustments      : {team_id: {"off_mult": float, "def_mult_opp": float}}
        team_rating_overrides : {team_id: {rating_key: value}} — injects values directly
                                into the team rating dict before prediction, e.g.
                                {"ATL": {"goals_ewm": 13.5, "bayes_fo_pct": 0.62}}
                                Supports any key that RatingBuilder puts in the rating dict.
        """
        if not self._fitted:
            self.fit()

        # Copy one level down: setdefault(...)["active"] used to write into the
        # caller's nested dicts (session state), so flags leaked into later calls.
        overrides: Dict = {k: dict(v) for k, v in (player_overrides or {}).items()}
        for pid, is_active in (active_players or {}).items():
            overrides.setdefault(pid, {})["active"] = is_active

        if not home_team_id or not away_team_id:
            # Skip not-yet-seeded playoff games: they have no teams to fall back on.
            upcoming = [g for g in self.upcoming_games() if not g.get("teams_tbd")]
            if not upcoming:
                raise ValueError(
                    "No upcoming games with known teams — pass home_team_id and "
                    "away_team_id explicitly (playoff matchups are TBD until seeded)."
                )
            g = upcoming[0]
            home_team_id = home_team_id or g["home_team_id"]
            away_team_id = away_team_id or g["away_team_id"]

        logger.info("Projecting: %s vs %s", home_team_id, away_team_id)

        assert self.rating_builder is not None
        assert self.team_model is not None
        assert self.player_model is not None

        hf = self.rating_builder.get_team_rating(home_team_id, game_date)
        af = self.rating_builder.get_team_rating(away_team_id, game_date)

        # Apply direct rating overrides (user-adjusted values from UI)
        tro = team_rating_overrides or {}
        if home_team_id in tro:
            hf = {**hf, **tro[home_team_id]}
        if away_team_id in tro:
            af = {**af, **tro[away_team_id]}

        adj_map = team_adjustments or {}
        h_proj = self.team_model.predict(hf, af, adj_map.get(home_team_id))
        a_proj = self.team_model.predict(af, hf, adj_map.get(away_team_id))

        # Assign goalie stats using opponent's projected SOG
        _assign_goalie_saves_team(h_proj, a_proj)
        _assign_goalie_saves_team(a_proj, h_proj)

        starters = starter_goalies or {}
        use_current_rosters = self._should_use_current_rosters(game_date)

        # Build a gameday roster filter for this specific matchup.
        # GamedayRosterFilter matches strictly by home_team_id + away_team_id,
        # so it will only apply if a gameday CSV exists for THIS game's week
        # and contains rows for THIS specific matchup. Future-game projections
        # that have no gameday CSV yet will get available=False and fall through
        # to current_rosters.csv normally.
        gameday_filter: Optional[GamedayRosterFilter] = None
        if use_current_rosters and game_date:
            gameday_filter = GamedayRosterFilter(
                home_team_id=home_team_id,
                away_team_id=away_team_id,
                game_date=game_date,
                year=int(str(game_date)[:4]) if game_date and len(str(game_date)) >= 4 else date.today().year,
            )
            if gameday_filter.available:
                logger.info("Using gameday roster: %s", gameday_filter.status)
            else:
                logger.debug("Gameday roster not available (%s); using current_rosters.csv",
                             gameday_filter.status.get("reason"))
                gameday_filter = None

        def _team_ov(tid: str) -> Dict:
            # Overrides are keyed by player id, which is unique across teams, so the
            # whole dict can be passed: project_roster only looks up its own
            # players. (Filtering by historical team rows dropped the overrides of
            # players new to the team, so a scratched arrival still played.)
            return overrides

        def _effective_roster_filter(tid: str) -> Optional[CurrentRosterFilter]:
            """Return gameday filter for this team if available, else current_rosters filter."""
            if gameday_filter is not None:
                gd_flt = gameday_filter.get_filter_for_team(tid)
                if gd_flt is not None:
                    return gd_flt
            return self.current_roster_filter if use_current_rosters else None

        # Store gameday filter details on player_model so Depth Charts can display source
        if self.player_model is not None:
            for tid in [home_team_id, away_team_id]:
                eff = _effective_roster_filter(tid)
                if gameday_filter is not None and gameday_filter.get_filter_for_team(tid) is not None:
                    self.player_model.last_roster_filter_details[tid] = {
                        **gameday_filter.status,
                        "team_id": tid,
                        "reason": "gameday_roster_csv",
                        "applied": True,
                    }

        # Opponent defensive context multipliers (each team faces the other's defense)
        h_opp_def = self._opp_defense_mult(away_team_id, game_date)
        a_opp_def = self._opp_defense_mult(home_team_id, game_date)

        h_players = self.player_model.project_roster(
            home_team_id, h_proj, _team_ov(home_team_id),
            starter_goalie=starters.get(home_team_id),
            use_current_roster_filter=use_current_rosters,
            override_roster_filter=_effective_roster_filter(home_team_id),
            opp_def_mult=h_opp_def,
        )
        a_players = self.player_model.project_roster(
            away_team_id, a_proj, _team_ov(away_team_id),
            starter_goalie=starters.get(away_team_id),
            use_current_roster_filter=use_current_rosters,
            override_roster_filter=_effective_roster_filter(away_team_id),
            opp_def_mult=a_opp_def,
        )

        # ── Roster-aware FO correction ───────────────────────────────────────
        # If the active FO roster's win rate differs materially from the team
        # rating's bayes_fo_pct (e.g. elite FO player ruled out, weak backup in),
        # re-predict the team projection with the corrected FO% so the full
        # possession chain (FO → TOP → shots → goals) reflects the scratch.
        # Threshold: 3 percentage points — below that the effect is negligible.
        _FO_CORRECTION_THRESHOLD = 0.03

        def _apply_fo_correction(
            team_id: str,
            team_rating: Dict,
            team_proj: TeamProjection,
            players: List[PlayerProjection],
            opp_rating: Dict,
            adj: Optional[Dict],
        ):
            if "bayes_fo_pct" in (tro.get(team_id) or {}):
                return team_proj, players  # user set the team FO% explicitly — keep it
            eff_fo = _effective_fo_pct_from_roster(players)
            if eff_fo is None:
                return team_proj, players  # no active FO players — leave as-is
            model_fo = _nan(float(team_rating.get("bayes_fo_pct", LG_FO_PCT)), LG_FO_PCT)
            if abs(eff_fo - model_fo) < _FO_CORRECTION_THRESHOLD:
                return team_proj, players  # difference too small to matter
            logger.info(
                "FO correction for %s: model_fo=%.3f → roster_fo=%.3f (delta=%.3f)",
                team_id, model_fo, eff_fo, eff_fo - model_fo,
            )
            # Inject corrected FO% into team rating and re-predict
            corrected_rating = {**team_rating, "bayes_fo_pct": eff_fo}
            new_proj = self.team_model.predict(corrected_rating, opp_rating, adj)
            # Re-project the roster against the updated team totals so player
            # projections (goals, shots, etc.) are also updated.
            new_players = self.player_model.project_roster(
                team_id, new_proj, _team_ov(team_id),
                starter_goalie=starters.get(team_id),
                use_current_roster_filter=use_current_rosters,
                override_roster_filter=_effective_roster_filter(team_id),
                opp_def_mult=h_opp_def if team_id == home_team_id else a_opp_def,
            )
            return new_proj, new_players

        h_proj, h_players = _apply_fo_correction(
            home_team_id, hf, h_proj, h_players, af, adj_map.get(home_team_id)
        )
        a_proj, a_players = _apply_fo_correction(
            away_team_id, af, a_proj, a_players, hf, adj_map.get(away_team_id)
        )

        # Re-sync team-level goalie stats after FO correction may have changed SOG
        _assign_goalie_saves_team(h_proj, a_proj)
        _assign_goalie_saves_team(a_proj, h_proj)

        # Assign goalie saves using correct opponent SOG and designated starter
        _assign_player_goalie_saves(h_players, a_proj.proj_sog, starters.get(home_team_id))
        _assign_player_goalie_saves(a_players, h_proj.proj_sog, starters.get(away_team_id))

        # Player-driven faceoff wins: the specialist (not the team aggregate)
        # drives the projection, with a log5 opponent-matchup adjustment. Runs
        # after _reconcile so it isn't rescaled away.
        _assign_faceoff_from_specialist(h_players, a_players)
        _assign_faceoff_from_specialist(a_players, h_players)

        game_sim = self.simulator.simulate_game(h_proj, a_proj)

        # Blend simulation win probability with quality-model win probability.
        # The simulation captures current-game scoring projections; the quality
        # model captures longer-run team strength signals.
        #
        # Blend weight logic:
        # - Base: 50% simulation / 50% quality model (default, no overrides)
        # - When user has overridden team ratings: shift toward simulation because
        #   the user's explicit judgment should dominate the historical baseline.
        #   Each team with active overrides adds 15% weight to simulation (max 30%).
        # - Additionally scale by projected score margin: a large projected margin
        #   means the simulation has a strong signal; give it more weight.
        #   At 0 margin: no extra boost. At 3+ goals margin: +15% sim weight.
        if self.team_model is not None and WINPROB_BLEND == "legacy":
            q_home = self.team_model.quality_win_prob(hf, af)
            if q_home is not None:
                # Override penalty: how many teams have active user overrides?
                n_overridden = sum([
                    1 if (team_rating_overrides or {}).get(home_team_id) else 0,
                    1 if (team_rating_overrides or {}).get(away_team_id) else 0,
                ])
                override_sim_boost = n_overridden * 0.15   # 0, 0.15, or 0.30

                # Margin boost: projected score difference → sim carries more signal
                proj_margin = abs(h_proj.proj_scores - a_proj.proj_scores)
                margin_sim_boost = min(proj_margin / 3.0, 1.0) * 0.15

                # Final sim weight: base 0.50, boosted by overrides and margin
                sim_w = min(0.50 + override_sim_boost + margin_sim_boost, 0.90)
                qm_w  = 1.0 - sim_w

                q_away = 1.0 - q_home
                blended_h = sim_w * game_sim.home_win_prob + qm_w * q_home
                blended_a = sim_w * game_sim.away_win_prob + qm_w * q_away
                total = blended_h + blended_a
                game_sim.home_win_prob = float(blended_h / total)
                game_sim.away_win_prob = float(blended_a / total)

        # Pass each team's opposing goalie save% so player goal distributions
        # account for the specific goalie matchup they're facing.
        tot_goals = (np.asarray(game_sim.home_goals) + np.asarray(game_sim.away_goals)).astype(int)
        h_psims = self.simulator.simulate_players(
            h_players, game_sim.home_goals, h_proj.proj_goals,
            opp_save_pct=a_proj.proj_save_pct,
            player_games=self.player_games,
            game_total_goals=tot_goals,
        )
        a_psims = self.simulator.simulate_players(
            a_players, game_sim.away_goals, a_proj.proj_goals,
            opp_save_pct=h_proj.proj_save_pct,
            player_games=self.player_games,
            game_total_goals=tot_goals,
        )

        game_market = self.pricing.price_game(
            game_sim, self.calibrator if self.calibrator._fitted else None
        )
        player_markets = _price_players(h_psims + a_psims, self.pricing)

        game_id = f"{home_team_id}_vs_{away_team_id}_{game_date or 'latest'}".replace(" ", "_")
        return ProjectionResult(
            game_id=game_id,
            home_team=str(hf.get("team_name", home_team_id)),
            away_team=str(af.get("team_name", away_team_id)),
            home_proj=h_proj, away_proj=a_proj,
            home_players=h_players, away_players=a_players,
            game_sim=game_sim,
            home_player_sims=h_psims, away_player_sims=a_psims,
            game_market=game_market, player_markets=player_markets,
            generated_at=datetime.now(timezone.utc).isoformat(),
        )

    def upcoming_games(self) -> List[Dict]:
        return schedule_rows_to_games(self.schedule)

    def export(self, result: ProjectionResult, path: Optional[str] = None) -> str:
        if path is None:
            path = str(Path(__file__).parent / f"projection_{result.game_id}.json")

        def _pcts(arr: np.ndarray) -> Dict:
            return {k: float(v) for k, v in zip(
                ["p10", "p25", "p50", "p75", "p90", "mean"],
                [np.percentile(arr, p) for p in [10, 25, 50, 75, 90]] + [np.mean(arr)],
            )}

        def _default(obj):
            if isinstance(obj, np.ndarray):
                return _pcts(obj)
            if isinstance(obj, (np.integer,)):
                return int(obj)
            if isinstance(obj, (np.floating,)):
                return float(obj)
            if hasattr(obj, "__dataclass_fields__"):
                return asdict(obj)
            return str(obj)

        data = {
            "game_id": result.game_id,
            "home_team": result.home_team, "away_team": result.away_team,
            "generated_at": result.generated_at,
            "home_proj": asdict(result.home_proj), "away_proj": asdict(result.away_proj),
            "game_simulation": {
                "n_sims": result.game_sim.n_sims,
                "home_win_prob": result.game_sim.home_win_prob,
                "away_win_prob": result.game_sim.away_win_prob,
                "tie_prob": result.game_sim.tie_prob,
                "expected_total": result.game_sim.expected_total,
                "spread_home": result.game_sim.spread_home,
                "home_goals_dist": _pcts(result.game_sim.home_goals),
                "away_goals_dist": _pcts(result.game_sim.away_goals),
                "total_dist": _pcts(result.game_sim.total_distribution),
            },
            "game_market": asdict(result.game_market),
            "home_players": [asdict(p) for p in result.home_players],
            "away_players": [asdict(p) for p in result.away_players],
            "player_markets": result.player_markets,
        }
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, default=_default)
        logger.info("Exported: %s", path)
        return path

    def print_result(self, result: ProjectionResult) -> None:
        gs = result.game_sim
        gm = result.game_market
        hp, ap = result.home_proj, result.away_proj

        print("=" * 72)
        print(f"  {result.home_team} (home)  vs  {result.away_team} (away)")
        print("=" * 72)
        print(f"\n  {'TEAM PROJECTIONS':=<52}")
        print(f"  {'':14} {'Goals':>6} {'Score':>6} {'Shots':>7} {'SOG':>6} {'FO%':>6} {'2PT':>5} {'SavePct':>8}")
        print(f"  {'-'*62}")
        for nm, proj in [(result.home_team, hp), (result.away_team, ap)]:
            print(f"  {nm:<14} {proj.proj_goals:>6.1f} {proj.proj_scores:>6.1f} "
                  f"{proj.proj_shots:>7.1f} {proj.proj_sog:>6.1f} "
                  f"{proj.proj_faceoff_pct:>6.3f} {proj.proj_2pt_goals:>5.1f} "
                  f"{proj.proj_save_pct:>8.3f}")
        print(f"\n  {'SIMULATION':=<52}")
        print(f"  Home win: {gs.home_win_prob:.1%}  |  Away: {gs.away_win_prob:.1%}  |  Tie: {gs.tie_prob:.1%}")
        print(f"  Spread (home): {gs.spread_home:+.1f}  |  Expected total: {gs.expected_total:.1f}")
        print(f"\n  {'MARKET':=<52}")
        print(f"  ML  {result.home_team} {gm.home_ml}  /  {result.away_team} {gm.away_ml}")
        print(f"  Spread ({gs.spread_home:+.1f}) {gm.spread_home_odds}/{gm.spread_away_odds}  "
              f"|  Total {gm.total_line} O{gm.over_odds}/U{gm.under_odds}")

        for team_name, players in [(result.home_team, result.home_players),
                                    (result.away_team, result.away_players)]:
            active = [p for p in players if p.active]
            if not active:
                continue
            print(f"\n  {'PLAYERS -- ' + team_name:=<52}")
            print(f"  {'Name':<26} {'Pos':<5} {'G':>5} {'A':>5} {'Pts':>6} {'Sh':>5} {'SOG':>5} {'2PT':>5}")
            for pp in sorted(active, key=lambda x: x.proj_points, reverse=True)[:8]:
                print(f"  {(pp.full_name or pp.player_id):<26} {pp.position:<5} "
                      f"{pp.proj_goals:>5.2f} {pp.proj_assists:>5.2f} {pp.proj_points:>6.2f} "
                      f"{pp.proj_shots:>5.2f} {pp.proj_sog:>5.2f} {pp.proj_2pt_goals:>5.2f}")

        meaningful = sorted(
            [(pid, pm) for pid, pm in result.player_markets.items()
             if pm.get("proj_values", {}).get("points", 0) >= 0.5
             or pm.get("proj_values", {}).get("saves", 0) >= 3.0],
            key=lambda x: x[1].get("proj_values", {}).get("points", 0), reverse=True
        )[:6]
        if meaningful:
            print(f"\n  {'PROP MARKETS (sample)':=<52}")
            for pid, pm in meaningful:
                nm = pm.get("full_name", pid)
                for stat in ["goals", "assists", "points"]:
                    mkt = pm.get("markets", {}).get(stat)
                    if mkt:
                        print(f"  {nm:<26}  {stat} {mkt['line']}  "
                              f"O{mkt['over_odds']}/U{mkt['under_odds']}")
        print("\n" + "=" * 72)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _effective_fo_pct_from_roster(
    player_projs: List[PlayerProjection],
) -> Optional[float]:
    """
    Compute the effective team FO% from the active FO players on the roster.

    Returns the usage-weighted average of active FO players' proj_faceoff_pct,
    or None if there are no active FO players (caller should leave team rating as-is).

    Used to detect when deactivating an elite FO player materially changes the
    team's expected faceoff win rate, so the possession chain model can be
    re-run with the corrected rate rather than the stale season-average.
    """
    active_fo = [p for p in player_projs if p.active and p.position == "FO"]
    if not active_fo:
        return None
    total_wins = sum(p.proj_faceoff_wins for p in active_fo)
    if total_wins <= 0:
        # Fallback to simple average of rates
        rates = [p.proj_faceoff_pct for p in active_fo if p.proj_faceoff_pct > 0]
        return float(np.mean(rates)) if rates else None
    # Weighted average: players with more projected wins get more weight
    weighted = sum(p.proj_faceoff_pct * p.proj_faceoff_wins for p in active_fo)
    return float(weighted / total_wins)


def _assign_faceoff_from_specialist(
    player_projs: List[PlayerProjection],
    opp_player_projs: Optional[List[PlayerProjection]] = None,
) -> None:
    """Make faceoff wins player-driven (runs AFTER _reconcile, like goalie saves).

    ~92% of a team's faceoffs are taken by one specialist, so the specialist —
    not a team aggregate — should drive the faceoff win projection. _reconcile
    rescales FO players to the possession-chain team total (team_fo_pct × 26),
    which erases the specialist's own skill signal; this restores it.

    Two steps for the primary specialist (backups keep their _reconcile wins —
    they don't contest a full ~24-faceoff pool):

    1. Opponent (log5) matchup adjustment. Faceoffs are head-to-head, so the
       specialist's own rate `a` is blended with the log5 matchup rate vs the
       opposing primary specialist's rate `b`:
           log5 = a(1-b) / (a(1-b) + b(1-a))
           fo_pct = (1-w)·a + w·log5,  w = FO_MATCHUP_LOG5_WEIGHT
       Backtest: this lifts FO% corr 0.31 -> 0.42 and removes the +0.02 bias.
    2. Win count = fo_pct × specialist pool (~24) × usage.

    Possession/goals/shots are untouched — only faceoff wins change.
    """
    fo_active = [p for p in player_projs
                 if p.position == "FO" and p.active and p.proj_faceoff_pct > 0]
    if not fo_active:
        return
    # Primary specialist = most projected wins after _reconcile (reflects the
    # usage/volume the possession model expects this player to see).
    primary = max(fo_active, key=lambda p: p.proj_faceoff_wins)

    # log5 opponent adjustment using the opposing primary specialist's PRE-matchup
    # rate (_raw_fo_pct), so the result does not depend on which team is adjusted
    # first (the second team used to be matched against the first's adjusted rate).
    def _raw(p):
        r = getattr(p, "_raw_fo_pct", None)
        if r is None:
            r = float(p.proj_faceoff_pct)
            p._raw_fo_pct = r
        return r
    a = min(max(_raw(primary), 0.01), 0.99)
    if opp_player_projs:
        opp_fo = [p for p in opp_player_projs
                  if p.position == "FO" and p.active and p.proj_faceoff_pct > 0]
        if opp_fo:
            opp_primary = max(opp_fo, key=lambda p: p.proj_faceoff_wins)
            b = min(max(_raw(opp_primary), 0.01), 0.99)
            log5 = a * (1.0 - b) / (a * (1.0 - b) + b * (1.0 - a))
            a = (1.0 - FO_MATCHUP_LOG5_WEIGHT) * a + FO_MATCHUP_LOG5_WEIGHT * log5
            a = min(max(a, 0.25), 0.75)
            primary.proj_faceoff_pct = a

    usage = getattr(primary, "usage_multiplier", 1.0)
    try:
        usage = float(usage)
    except (TypeError, ValueError):
        usage = 1.0
    primary.proj_faceoff_wins = max(a * LG_SPECIALIST_FOS_PER_GAME * usage, 0.0)


def _assign_goalie_saves_team(team_proj: TeamProjection, opp_proj: TeamProjection) -> None:
    """Set team-level save projection using opponent's projected SOG.
    Uses team's Bayesian save_pct; falls back to league average if missing.
    """
    # Convert opponent OFFENSIVE SOG into the TEAM's total shots faced
    # (definitional SOG→save-denominator gap; see LG_TEAM_SF_PER_OPP_SOG).
    shots_faced = max(float(opp_proj.proj_sog) * LG_TEAM_SF_PER_OPP_SOG, 1.0)
    sv_pct = float(team_proj.proj_save_pct) if team_proj.proj_save_pct > 0.20 else LG_SAVE_PCT
    sv_pct = min(max(sv_pct, 0.35), 0.72)
    team_proj.proj_shots_faced = shots_faced
    team_proj.proj_saves = shots_faced * sv_pct
    team_proj.proj_save_pct = sv_pct


def _assign_player_goalie_saves(
    player_projs: List[PlayerProjection],
    opp_sog: float,
    starter_id: Optional[str] = None,
) -> None:
    """
    Assign goalie saves using correct denominator: opponent's SOG.

    Starter selection priority:
    1. Explicitly designated starter_id
    2. Goalie with most career game history (confidence), then save% as tiebreaker.
       Synthetic roster additions (confidence=0.40, no game history) are always
       ranked below any goalie with real game data.
    Falls back to any goalie (active or not) if all are inactive.
    Non-starters always get proj_saves=0 and usage_multiplier=0.
    """
    goalies = [p for p in player_projs if p.position == "G"]
    active_goalies = [g for g in goalies if g.active]
    pool = active_goalies if active_goalies else goalies
    if not pool:
        return

    # Pick starter
    if starter_id:
        named = [g for g in pool if g.player_id == starter_id]
        starter = named[0] if named else max(pool, key=lambda p: (p.confidence, p.proj_save_pct))
    else:
        # Sort by (confidence desc, save_pct desc): confidence reflects career game
        # count so synthetic/new players (confidence=0.40) never beat incumbents.
        starter = max(pool, key=lambda p: (p.confidence, p.proj_save_pct))

    sv_pct = max(starter.proj_save_pct, 0.35)
    sv_pct = min(sv_pct, 0.72)
    # Starter faces ~91.5% of opponent offensive SOG (see LG_STARTER_SF_PER_OPP_SOG).
    shots_faced = max(opp_sog * LG_STARTER_SF_PER_OPP_SOG, 1.0)
    starter.proj_saves = shots_faced * sv_pct
    starter.is_starter = True

    for g in pool:
        if g.player_id != starter.player_id:
            g.proj_saves = 0.0
            g.is_starter = False
            g.usage_multiplier = 0.0


def _price_players(sims: List[PlayerSimulation], pricing: PricingEngine) -> Dict[str, Dict]:
    markets: Dict[str, Dict] = {}
    for ps in sims:
        total_proj = sum(ps.proj_values.get(s, 0.0) for s in ["goals", "assists", "saves", "faceoff_wins"])
        if total_proj < 0.10:
            continue
        lines: Dict[str, Dict] = {}
        for stat in ["goals", "assists", "points", "shots", "shots_on_goal",
                     "two_pt_goals", "ground_balls", "saves", "faceoff_wins"]:
            if stat in ps.stat_distributions:
                lines[stat] = asdict(pricing.price_prop(ps, stat))
        if "goals" in ps.stat_distributions:
            for ml in pricing.price_milestones(ps, "goals", [1.0, 2.0, 3.0]):
                lines[ml.stat] = asdict(ml)
        if "assists" in ps.stat_distributions:
            for ml in pricing.price_milestones(ps, "assists", [1.0, 2.0]):
                lines[ml.stat] = asdict(ml)
        markets[ps.player_id] = {
            "player_id": ps.player_id, "full_name": ps.full_name,
            "proj_values": ps.proj_values, "prop_lines": ps.prop_lines,
            "markets": lines,
        }
    return markets


# ---------------------------------------------------------------------------
# Convenience entry point
# ---------------------------------------------------------------------------

def run_game(
    home_team_id: str,
    away_team_id: str,
    db_path: Optional[str] = None,
    game_date: Optional[str] = None,
    player_overrides: Optional[Dict] = None,
    active_players: Optional[Dict] = None,
    starter_goalies: Optional[Dict[str, str]] = None,
    team_adjustments: Optional[Dict[str, Dict]] = None,
    hold_pct: float = 0.045,
    print_output: bool = True,
    export: bool = False,
) -> ProjectionResult:
    engine = ProjectionEngine(db_path=db_path, hold_pct=hold_pct)
    engine.load()
    engine.fit(run_backtest=False)
    result = engine.project(
        home_team_id=home_team_id, away_team_id=away_team_id,
        game_date=game_date, player_overrides=player_overrides,
        active_players=active_players, starter_goalies=starter_goalies,
        team_adjustments=team_adjustments,
    )
    if print_output:
        engine.print_result(result)
    if export:
        engine.export(result)
    return result


# ---------------------------------------------------------------------------
# __main__
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    db_arg = sys.argv[1] if len(sys.argv) > 1 else None
    print("PLL Projection Engine v3 -- Smoke Test")
    print("=" * 72)
    engine = ProjectionEngine(db_path=db_arg)
    print("[1/3] Loading...")
    engine.load()
    print(f"  Team-game rows:   {len(engine.team_games):,}")
    print(f"  Player-game rows: {len(engine.player_games):,}")
    upcoming = engine.upcoming_games()
    print(f"  Upcoming games:   {len(upcoming)}")
    print("[2/3] Fitting...")
    engine.fit(run_backtest=False)
    print("[3/3] Projecting...")
    if upcoming:
        g = upcoming[0]
        hid, aid = g["home_team_id"], g["away_team_id"]
    else:
        teams = engine.team_games["team_id"].dropna().unique().tolist()
        hid, aid = teams[0], teams[1]
    result = engine.project(hid, aid)
    engine.print_result(result)
    print("Done.")
