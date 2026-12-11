"""Player ratings in one currency: Points Added per game above replacement (PAR), by position.

Two versions share the event values below:
  performance  (performance=True; the Analytics app) a record of what happened: every component at its
               actual per-game value, actual finishing, no shrinkage. The result of a shot on goal is split
               between shooter and goalie (SHOOTER_SHARE) so each goal counts once, and SAVE_DEF_SHARE of the
               goalie's part goes to the defence in front of him; a caused turnover is split between the
               defender and the player who lost the ball (CT_SHARE). Replacement = 20th percentile of regulars
               over this and the two previous seasons. Season = that season's games, career = all games.
               Team sums account for game margins at corr 0.93 (research/par_review/performance.py).
  predictive   (default; the Projections app's roster-change and off-season team adjustments, pll/season.py)
               each component shrunk toward the position mean by how much it repeats, finishing trusted only
               after enough shots (FINISH_K by position). Built to forecast, checked out of sample.

Everything a player is credited with in the box score is valued in scoreboard points, using the
season's points per possession V (play-by-play possessions, ~0.25):

    shot volume   each shot at its EXPECTED value (league points per shot that season, 2-pt attempts at the
                  2-pt rate) minus the possession it uses: a goal ends the possession; after a miss the offence
                  keeps the ball KEEP_AFTER_MISS of the time
    finishing     actual minus expected points on his shots (predictive: shrunk by n / (n + FINISH_K) shots,
                  since finishing barely repeats; performance: actual, shared with the goalie as above)
    assists       ASSIST_SHARE of an assisted goal's value above V (taken back from the team's shooters,
                  so a goal is never counted twice)
    ground balls  GB_SHARE x V, excluding ground balls off his own faceoff wins (those are the faceoff)
    caused TOs    + (V + TRANSITION);  turnovers  - (V + TRANSITION)   (performance: split, see above)
    faceoffs      FO_W x V per win above losses (a 50% specialist adds 0)
    goalies       points saved against a league-average save rate on the shots on goal he faced
                  (performance: SHOOTER_SHARE / SAVE_DEF_SHARE split, see above)
    penalties     - the league man-up conversion rate per penalty

Predictive only: per-game value is shrunk toward the position mean by games played (empirical Bayes, k per
position x component). Both versions are shown above the position's replacement level (20th percentile of
regulars), so every position is on one scale and a #1 at any position is a real claim, not a percentile.

Measured, not chosen: V, KEEP_AFTER_MISS, FO_WIN_GB, TRANSITION, the man-up value, FINISH_K.
Checked out of sample (research/ratings_eval.py, research/par_review/): FO_W (0.25; 2026-12 review), GB_SHARE and
ASSIST_SHARE (flat across 0.25-0.75 / 0.3-0.7, defaults kept). Performance splits (SHOOTER_SHARE, CT_SHARE) checked
against game margins; SAVE_DEF_SHARE from a goalie / defence / shooter model (research/par_review/README.md).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CUR = ROOT / "data" / "curated_data" / "all_requested_seasons"

GB_SHARE = 0.5
ASSIST_SHARE = 0.5
TRANSITION = 0.04              # opponent's possession after a turnover is worth ~0.04 more than average
KEEP_AFTER_MISS = 0.38         # offence keeps the ball after a missed shot (pbp 2021-26: 0.37-0.42)
FO_WIN_GB = 0.62               # faceoff winner picks up the ground ball himself (pbp 2021-26)
FO_W = 0.25                    # share of a possession a faceoff win is worth; see research/par_review/README.md
#   A single win is worth ~0.12 points until the next faceoff, but over a game or a season faceoff net barely
#   moves the margin (0.015-0.04 per net win): the opponent gets the ball back soon. 0.25 predicts game margins
#   and second-half results better than 0.5 in 89% of bootstrap resamples; 0.10-0.35 are statistically tied,
#   and absences of a team's main faceoff man (~1 goal/game) argue against going lower.
FINISH_K = 380                 # shots before finishing counts as half signal (predictive version)
FINISH_K_POS = {"A": 126, "M": 282}   # split-half finishing reliability by position (research/par_review/
#   midfield_variants.py): attackmen's finishing repeats (r 0.49), midfielders' much less; others keep 380
SHOOTER_SHARE = 0.5            # performance version: a shot on goal's result is split shooter / goalie, so a
#   goal is not booked twice (once as the shooter's finishing, again as the goalie's goal allowed). 50/50 accounts
#   for game margins best and puts goalie PAR at face value (research/par_review/performance.py)
SAVE_DEF_SHARE = 0.25          # performance version: share of the goalie's save credit that goes to the defence in
#   front of him (split equally among that game's D / LSM / SSDM). A save rate is partly the shots the defence
#   allows: a goalie / defence / shooter model of 12,983 shots on goal, bias-corrected by simulation, puts the
#   goalie's own share well under the full credit he had, and a goalie gap barely carries over when two goalies
#   share one defence (research/par_review/save_split*.py). 0.25 is the cautious end of what the data supports.
#   Team totals are unchanged, so the check against game margins is unaffected.
DEF_POS = ("D", "LSM", "SSDM")
CT_SHARE = 0.5                 # performance version: a caused turnover is one play, credited to the defender AND
#   charged to the player who lost the ball; counting both in full booked ~52% of turnovers twice (team PAR vs
#   margin corr 0.894 -> 0.933 when split). Split evenly, like a shot on goal. The box score doesn't say which of a
#   team's turnovers were caused, so each player's turnovers are discounted by the team's caused share that game.
POSITIONS = ["A", "M", "FO", "SSDM", "LSM", "D", "G"]
MIN_GAMES_RANKED = 4           # season boards
MIN_GAMES_CAREER = 10
REPLACEMENT_PCTL = 0.20
REPLACEMENT_SEASONS = 3        # performance season boards: replacement from this season's and the two previous
#   seasons' regulars. One season has only ~12 goalies / ~9 faceoff men, so its 20th percentile swung +/-0.2 a
#   game on sampling noise alone (goalies -0.54 in 2022, +0.02 in 2024); three seasons hold it within ~0.05.
#   The level matches what fill-ins actually produce (research/par_review/replacement_gfo.py).
COMPONENTS = {"c_shoot": "Shot volume", "c_finish": "Finishing", "c_assist": "Assists", "c_gb": "Ground balls",
              "c_ct": "Caused TOs", "c_to": "Turnovers", "c_fo": "Faceoffs", "c_goalie": "Saves", "c_pen": "Penalties",
              "c_def": "Team defence"}


def _num(s):
    return pd.to_numeric(s, errors="coerce").fillna(0.0)


def _faceoff_gbs() -> pd.Series:
    """Ground balls a player picked up off faceoffs, by (game_slug, player_id); .attrs['seasons'] lists
    the seasons play-by-play covers."""
    f = CUR / "pbp_faceoffs.parquet"
    if not f.exists():
        return pd.Series(dtype=float)
    d = pd.read_parquet(f, columns=["season", "game_slug", "gb_player_id"]).dropna(subset=["gb_player_id"])
    s = d.groupby(["game_slug", "gb_player_id"]).size()
    s.index = pd.MultiIndex.from_tuples([(str(a), str(b)) for a, b in s.index])
    s.attrs["seasons"] = sorted(int(x) for x in d.season.unique())
    return s


def possession_value() -> pd.Series:
    """Points per possession by season (play-by-play from 2021)."""
    f = CUR / "pbp_possessions.parquet"
    if not f.exists():
        return pd.Series(dtype=float)
    p = pd.read_parquet(f, columns=["season", "points"])
    return p.groupby("season").points.sum() / p.groupby("season").size()


def manup_value() -> float:
    """Expected extra points from one opponent penalty: league man-up conversion."""
    try:
        T = pd.read_parquet(CUR / "team_game_stats_all.parquet", columns=["power_play_goals", "times_man_up"])
        n = _num(T.times_man_up).sum()
        if n > 0:
            return float(_num(T.power_play_goals).sum() / n)
    except Exception:
        pass
    return 0.3


def player_games(P: pd.DataFrame | None = None) -> pd.DataFrame:
    """Points added per player-game, by component (finishing is added at aggregation, shrunk)."""
    if P is None:
        P = pd.read_parquet(CUR / "player_game_stats_all.parquet")
    P = P.copy()
    pos = P.position.astype("string").replace("", pd.NA)
    mode = pos.groupby(P.player_id).agg(lambda x: x.dropna().mode().iat[0] if x.notna().any() else pd.NA)
    P["position"] = pos.fillna(P.player_id.map(mode)).fillna("M").astype(str)
    V = possession_value()
    P["V"] = P.season.map(V).fillna(float(V.mean()) if len(V) else 0.25)
    g1, g2 = _num(P.one_point_goals), _num(P.two_point_goals)
    goals, pts, sh, ast = g1 + g2, g1 + 2 * g2, _num(P.shots), _num(P.assists)

    # assists: share of a typical goal's value above V (season points per goal)
    ppg = (pts.groupby(P.season).sum() / goals.groupby(P.season).sum()).reindex(P.season).to_numpy()
    P["c_assist"] = ASSIST_SHARE * ast * (np.nan_to_num(ppg) - P.V)
    team_ast = P.groupby(["game_id", "team_id"]).c_assist.transform("sum")
    team_goals = goals.groupby([P.game_id, P.team_id]).transform("sum").replace(0, np.nan)
    give_back = (team_ast * goals / team_goals).fillna(0)

    # shot volume at expected value, minus the possessions used
    lg_pps = np.nan_to_num((pts.groupby(P.season).sum() / sh.groupby(P.season).sum()).reindex(P.season).to_numpy())
    lg_gps = np.nan_to_num((goals.groupby(P.season).sum() / sh.groupby(P.season).sum()).reindex(P.season).to_numpy())
    xg = sh * lg_gps
    # shot type: a 2-pt attempt is worth more than a 1-pt attempt (pooled points per shot by type, scaled to the
    # season's average); without this, outside shooters' expected value was booked as "finishing"
    sh2 = np.minimum(_num(P.two_point_shots) if "two_point_shots" in P else 0.0 * sh, sh)
    all_pps = pts.sum() / max(sh.sum(), 1)
    r2 = (2 * g2.sum() / sh2.sum() / all_pps) if sh2.sum() > 0 else 1.0
    r1 = (g1.sum() / max((sh - sh2).sum(), 1) / all_pps) if sh2.sum() > 0 else 1.0
    shot_ev = lg_pps * (r2 * sh2 + r1 * (sh - sh2))
    P["c_shoot"] = shot_ev - P.V * (xg + (1 - KEEP_AFTER_MISS) * (sh - xg)) - give_back
    P["finish"] = pts - shot_ev
    # finishing = accuracy (shots on goal above the expected number, shooter only) + conversion on target
    # (shared with the goalie in the performance version; see SHOOTER_SHARE)
    sog = np.minimum(_num(P.shots_on_goal), sh)
    lg_pp_sog = np.nan_to_num((pts.groupby(P.season).sum() / sog.groupby(P.season).sum()).reindex(P.season).to_numpy())
    P["finish_conv"] = pts - sog * lg_pp_sog * (shot_ev / (sh * lg_pps).where(sh * lg_pps > 0, 1)).where(sh > 0, 1)
    P["finish_acc"] = P.finish - P.finish_conv
    P["shots_n"] = sh

    # ground balls, minus those off his own faceoff wins
    fgb = _faceoff_gbs()
    seasons = set(fgb.attrs.get("seasons", []))
    fo_gb = np.array([fgb.get((str(gs), str(pid)), 0) if s_ in seasons else np.nan
                      for gs, pid, s_ in zip(P.game_slug, P.player_id, P.season)], dtype=float)
    fo_gb = np.where(np.isnan(fo_gb), FO_WIN_GB * _num(P.faceoffs_won), fo_gb)
    gb = _num(P.ground_balls)
    P["c_gb"] = GB_SHARE * P.V * (gb - np.minimum(fo_gb, gb))
    P["c_ct"] = (P.V + TRANSITION) * _num(P.caused_turnovers)
    P["c_to"] = -(P.V + TRANSITION) * _num(P.turnovers)
    P["c_fo"] = FO_W * P.V * (_num(P.faceoffs_won) - _num(P.faceoffs_lost))
    P["c_pen"] = -manup_value() * _num(P.num_penalties)

    # goalies: points saved vs a league-average save rate on the shots on goal faced (2-pt goals count 2)
    is_g = P.position.eq("G").to_numpy()
    sv, ga, ga2 = _num(P.saves), _num(P.goals_against), _num(P.two_point_goals_against)
    sog = sv + ga
    lg = pd.DataFrame({"sv": sv, "sog": sog, "season": P.season})[is_g].groupby("season")[["sv", "sog"]].sum()
    lg_ga_rate = np.nan_to_num(1 - (lg.sv / lg.sog).reindex(P.season).to_numpy())
    pts_per_ga = np.where(ga > 0, (ga + ga2) / ga.where(ga > 0, 1), 1.0)
    P["c_goalie"] = np.where(is_g, (sog * lg_ga_rate - ga) * pts_per_ga, 0.0)

    P["par"] = P[["c_shoot", "c_assist", "c_gb", "c_ct", "c_to", "c_fo", "c_pen", "c_goalie"]].sum(axis=1)
    return P


GAME_COMPONENTS = ["c_shoot", "c_assist", "c_gb", "c_ct", "c_to", "c_fo", "c_pen", "c_goalie"]


PERF_COMPONENTS = GAME_COMPONENTS + ["c_finish", "c_def"]


def game_values(pg: pd.DataFrame) -> pd.DataFrame:
    """Performance PAR per player-game (before replacement). The shot-on-goal result is split shooter / goalie
    (SHOOTER_SHARE), then SAVE_DEF_SHARE of the goalie's share goes to that game's D / LSM / SSDM equally
    (c_def). Caused turnovers are split with the player who lost the ball (CT_SHARE). Adds c_finish and c_def;
    par = the sum of PERF_COMPONENTS."""
    d = pg.copy()
    d["c_finish"] = d.finish_acc + SHOOTER_SHARE * d.finish_conv
    keys = [d.game_id, d.team_id]
    # caused turnovers: split between the defender and the player who lost the ball
    ct = _num(d.caused_turnovers).groupby(keys).sum().rename("ct_opp").reset_index()
    ct = ct.rename(columns={"team_id": "opponent_team_id"})
    opp_ct = d[["game_id", "opponent_team_id"]].merge(ct, on=["game_id", "opponent_team_id"], how="left").ct_opp
    team_to = _num(d.turnovers).groupby(keys).transform("sum")
    caused_frac = (opp_ct.fillna(0).to_numpy() / team_to.where(team_to > 0, np.nan)).clip(0, 1).fillna(0)
    d["c_ct"] = d.c_ct * CT_SHARE
    d["c_to"] = d.c_to * (1 - (1 - CT_SHARE) * caused_frac)
    g = d.c_goalie * (1 - SHOOTER_SHARE)
    is_def = d.position.isin(DEF_POS)
    n_def = is_def.groupby(keys).transform("sum")
    moved = SAVE_DEF_SHARE * g.where(n_def > 0, 0.0)
    team_moved = moved.groupby(keys).transform("sum")
    d["c_goalie"] = g - moved
    d["c_def"] = np.where(is_def, team_moved / n_def.where(n_def > 0, 1), 0.0)
    d["par"] = d[PERF_COMPONENTS].sum(axis=1)
    return d


def _eb_k(df: pd.DataFrame, col: str = "par", season_grain: bool = True) -> float:
    """Shrinkage strength for one component: within-player game variance / between-player variance of
    true means (player-seasons). k games of evidence = half signal."""
    keys = ["player_id", "season"] if season_grain else ["player_id"]
    g = df.groupby(keys)[col]
    n, m = g.size(), g.mean()
    within = (g.var(ddof=1) * (n - 1)).sum() / max((n - 1).sum(), 1)
    keep = n >= 3
    between = m[keep].var(ddof=1) - (within / n[keep]).mean()
    if not np.isfinite(between) or between <= 1e-9:
        return 200.0
    return float(np.clip(within / between, 0.5, 200.0))


def _k_split_half(df: pd.DataFrame, col: str, min_games: int = 8) -> float:
    """k from odd/even split-half reliability of season means (players with min_games+ games):
    k = games per half x (1 - r) / r."""
    d = df.sort_values(["player_id", "season", "game_date_utc"])
    h = d.groupby(["player_id", "season"]).cumcount() % 2
    n = d.groupby(["player_id", "season"]).size()
    m = d.assign(h=h).groupby(["player_id", "season", "h"])[col].mean().unstack()
    m = m[n.reindex(m.index) >= min_games].dropna()
    if len(m) < 15 or m[0].std() < 1e-9 or m[1].std() < 1e-9:
        return 200.0
    r = float(np.corrcoef(m[0], m[1])[0, 1])
    return float(np.clip((n.reindex(m.index) / 2).mean() * (1 - r) / r, 0.5, 200.0)) if r > 0.02 else 200.0


# Cells where k comes from split-half reliability instead of _eb_k. SSDM offence is concentrated in a few two-way
# players among many pure defenders; the variance-based estimate called it noise (k 16 / 24 games) though it
# repeats like real skill (split-half points r 0.49, year to year 0.48), so it shrank two-way SSDMs' offence
# away. Out of sample the swap is neutral (research/par_review/ssdm_targeted.py); it credits two-way play.
SPLIT_HALF_K = [("SSDM", "c_shoot"), ("SSDM", "c_assist")]


def shrinkage(pg: pd.DataFrame) -> pd.DataFrame:
    """k (games for half signal) per position x component, from all seasons."""
    k = pd.DataFrame({c: {p_: _eb_k(pg[pg.position == p_], c) for p_ in pg.position.unique()}
                      for c in GAME_COMPONENTS})
    for p_, c in SPLIT_HALF_K:
        if p_ in k.index:
            k.at[p_, c] = _k_split_half(pg[pg.position == p_], c)
    return k


def ratings(pg: pd.DataFrame, by: list[str], min_games: int = MIN_GAMES_RANKED,
            k: pd.DataFrame | None = None, performance: bool = False) -> pd.DataFrame:
    """Ratings at the `by` grain: ['season'] for season boards, [] for career.

    predictive (default): each component is shrunk toward its position mean by its own reliability (k per
    position x component), so evidence that repeats (faceoff rate, assists, shot volume) is trusted quickly and
    evidence that is mostly luck (save rate, finishing) slowly.
    performance=True: no shrinkage and actual finishing in full, so a player's PAR is what his games were
    worth. Replacement level comes from regulars only (at least MIN_GAMES_RANKED games), so short stints
    don't move it."""
    keys = by + ["player_id"]
    if performance:
        pg = game_values(pg)
    else:
        k = shrinkage(pg) if k is None else k
    comps = PERF_COMPONENTS if performance else GAME_COMPONENTS
    pos = pg.groupby(keys).position.agg(lambda x: x.mode().iat[0])
    agg = pg.groupby(keys).agg(games=("game_id", "nunique"), name=("full_name", "last"), team=("team_id", "last"),
                               shots=("shots_n", "sum"), finish_sum=("finish", "sum"),
                               acc_sum=("finish_acc", "sum"), conv_sum=("finish_conv", "sum"),
                               **{c: (c, "mean") for c in comps})
    agg["pos"] = pos
    fin_g = agg.finish_sum / agg.games.clip(lower=1)
    if not performance:
        fk = agg.pos.map(FINISH_K_POS).fillna(FINISH_K)
        agg["c_finish"] = fin_g * agg.shots / (agg.shots + fk)
    value_cols = PERF_COMPONENTS if performance else GAME_COMPONENTS + ["c_finish"]
    agg["raw_par"] = agg[value_cols].sum(axis=1)
    out = []
    for p_, d in agg.groupby("pos"):
        d = d.copy()
        if performance:
            d["k"] = 0.0
        else:
            for c in GAME_COMPONENTS:
                kc = float(k.at[p_, c]) if p_ in k.index else 50.0
                prior = np.average(d[c], weights=d.games)
                d[c] = (d.games * d[c] + kc * prior) / (d.games + kc)
            d["k"] = float(np.average([k.at[p_, c] for c in GAME_COMPONENTS])) if p_ in k.index else np.nan
        d["par_g"] = d[value_cols].sum(axis=1)
        regs = d[d.games >= (max(min_games, MIN_GAMES_RANKED) if performance else min_games)]
        if performance and "season" in by and len(regs) >= 5:
            rs, ds = regs.index.get_level_values("season"), d.index.get_level_values("season")
            lvl = {se: regs.par_g[(rs <= se) & (rs > se - REPLACEMENT_SEASONS)].quantile(REPLACEMENT_PCTL)
                   for se in ds.unique()}
            d["replacement"] = ds.map(lvl).to_numpy()
        else:
            d["replacement"] = (regs if len(regs) >= 5 else d).par_g.quantile(REPLACEMENT_PCTL)
        repl = d.replacement
        d["par_rep"] = d.par_g - repl
        d["par_total"] = d.par_rep * d.games
        out.append(d)
    r = pd.concat(out).reset_index()
    r["ranked"] = r.games >= min_games
    grp = by + ["pos"]
    r["pos_rank"] = r[r.ranked].groupby(grp).par_rep.rank(ascending=False, method="min")
    rk = r[r.ranked].groupby(by).par_rep if by else r[r.ranked].par_rep
    r["overall_rank"] = rk.rank(ascending=False, method="min")
    return r
