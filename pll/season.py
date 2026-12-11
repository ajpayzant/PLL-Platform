"""Season projections: rest-of-season (in season) or the whole next season (off season).

Teams. Every remaining regular-season game is projected with the game model (expected home / away scores
from the dressed lineups), then the season is simulated N times. Each simulated season draws a
team-strength shock per team (sd TAU_PRE goals of margin before the season, TAU_MID by mid-season; measured
on 2022-26 forecasts, research note below) so the spread of final records reflects how uncertain team
strength really is, not just game-to-game luck. Standings: wins, then score differential. Playoffs follow
the 2025+ PLL format: the top three in each conference qualify, the 1 seed has a bye, 2 hosts 3 in the
quarterfinal, the 1 seed hosts that winner in the semifinal, conference champions meet at a neutral site.

Players. Season total = actual stats so far + the sum of per-game projections over each remaining game
for his team (the default lineup each game). Off season the lineup is a depth chart from the current
rosters in the usual game-day shape (POS_SHAPE), best projected players first.

Off season there is no published schedule, so next season's games are the latest season's regular-season
matchups (home/away kept), which keeps each team's opponents and home count.

Measured (research/season_tau.py idea, run 2026-12-09): preseason forecasts of team margin correlate only
0.10 with what happened (0.33 from mid-season); true-strength error sd ~1.14 goals/game preseason and
~0.97 at mid-season after removing game noise (sigma 4.4).
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from pll import live as L
from pll import model as M

TAU_PRE, TAU_MID = 1.14, 0.97
POS_SHAPE = {"A": 3, "M": 5, "FO": 1, "SSDM": 3, "LSM": 2, "D": 3, "G": 1}
CONFERENCES_SINCE = 2025
N_SEASONS = 10000
PLAYER_STATS = ["points", "goals", "assists", "two_point_goals", "shots", "shots_on_goal", "ground_balls",
                "caused_turnovers", "turnovers", "faceoffs_won", "saves"]


@dataclass
class SeasonProjection:
    season: int
    as_of: str
    mode: str                         # "rest of season" | "full season (schedule template)" | "complete"
    played: pd.DataFrame              # finished regular-season games used
    remaining: pd.DataFrame           # remaining games with mu_h / mu_a
    teams: pd.DataFrame               # per-team summary
    seeds: pd.DataFrame               # team x seed probability (1..8)
    players: pd.DataFrame             # season totals: actual + projected
    conf: dict = field(default_factory=dict)
    wins_dist: pd.DataFrame = field(default_factory=pd.DataFrame)
    n_sims: int = 0
    sigma: float = 4.4
    levers: dict = field(default_factory=dict)
    overrides: dict = field(default_factory=dict)
    lineups: dict = field(default_factory=dict)
    roster_shift: dict = field(default_factory=dict)  # goals/game from your roster overrides (PAR)
    offseason: dict = field(default_factory=dict)     # goals/game from roster turnover since last season


# ---------------------------------------------------------------- schedule

def season_schedule(as_of: str) -> tuple[int, str, pd.DataFrame, pd.DataFrame]:
    """(season, mode, played regular-season games, remaining regular-season games) as of a date."""
    s = L.schedule()
    reg = s[s.competition_type == "regular"]
    cur = int(reg[reg.date <= as_of].season.max()) if (reg.date <= as_of).any() else int(reg.season.min())
    this = reg[reg.season == cur]
    rem = this[(this.date >= as_of) | ~this.final]
    if len(rem):
        return cur, "rest of season", this[(this.date < as_of) & this.final], rem
    nxt = reg[reg.season > cur]
    if len(nxt):                                        # next season's schedule is published
        y = int(nxt.season.min())
        return y, "rest of season", nxt.iloc[0:0], reg[reg.season == y]
    tmpl = this.copy()
    tmpl["season"] = cur + 1
    tmpl["game_id"] = [f"template_{cur + 1}_{i}" for i in range(len(tmpl))]
    tmpl["final"] = False
    tmpl[["home_score", "away_score"]] = np.nan
    return cur + 1, "full season (schedule template)", tmpl.iloc[0:0], tmpl


def conferences(season: int) -> dict:
    st = pd.read_parquet(M.DATA / "standings.parquet")
    st = st[st.segment == "regular"]
    yr = st[st.season <= season].season.max()
    c = st[st.season == yr]
    return dict(zip(c.team_id, c.conference.fillna("")))


# ---------------------------------------------------------------- lineups

def depth_chart(model: M.PLLModel, team: str, tbl: pd.DataFrame | None = None) -> list[str]:
    """Off-season lineup: healthy current-roster players in the POS_SHAPE, best projected first."""
    tbl = L.player_table(model) if tbl is None else tbl
    roster = tbl[(tbl.current_team == team) & ~tbl.injury.isin(sorted(L.OUT_STATUSES))]
    st = model._pstate
    score = {}
    for p, pos in zip(roster.player_id, roster.pos):
        if p in st.index:
            r = st.loc[p]
            key = {"G": "saves", "FO": "faceoffs_won"}.get(pos, "points" if pos in ("A", "M") else "ground_balls")
            v = r.get(f"{key}_e")
            score[p] = (1, float(v) if pd.notna(v) else 0.0, float(r.n))
        else:
            score[p] = (0, 0.0, 0.0)
    out = []
    short = 0
    for pos, k in POS_SHAPE.items():
        cand = sorted(roster[roster.pos == pos].player_id.tolist(), key=lambda p: score[p], reverse=True)[:k]
        out += cand
        if pos != "G":
            short += k - len(cand)
    if short:   # a position is thin (e.g. one healthy LSM): fill with the best spare skaters
        spare = roster[(roster.pos != "G") & ~roster.player_id.isin(out)].player_id.tolist()
        out += sorted(spare, key=lambda p: score[p], reverse=True)[:short]
    return out


# ---------------------------------------------------------------- saved season overrides
# One record per season in the lineup store (gist on the cloud, a file locally), key "season|<year>|all".
# No "date" field, so the store's pruning of old game lineups never drops it.

def load_overrides(season_: int) -> dict:
    from pll import store
    return dict(store.get(f"season|{season_}", "all") or {})


def save_overrides(season_: int, ov: dict | None) -> None:
    from pll import store
    ov = {k: v for k, v in (ov or {}).items() if v}
    store.put(f"season|{season_}", "all", ov or None)


_PAR_CACHE: dict = {}


def player_value(model: M.PLLModel) -> dict:
    """player_id -> predictive career PAR per game (pll/ratings, default predictive version: shrunk by how much
    each component repeats; the Analytics app shows the separate performance version).
    Used to move team strength when the roster changes. Cached per model."""
    k = id(model)
    if k not in _PAR_CACHE:
        from pll import ratings as R
        P = model.P
        pg = R.player_games(P[P.date < model.as_of] if hasattr(model, "as_of") else P)
        r = R.ratings(pg, [], min_games=1)
        _PAR_CACHE.clear()
        _PAR_CACHE[k] = dict(zip(r.player_id.astype(str), r.par_rep.clip(lower=-0.3)))
    return _PAR_CACHE[k]


# ---------------------------------------------------------------- simulation

def _standings_sim(teams: list[str], base_w: np.ndarray, base_d: np.ndarray, rem: pd.DataFrame,
                   sig_m: float, shock: np.ndarray, rng) -> tuple[np.ndarray, np.ndarray]:
    """Simulated final wins and score differential, arrays (n, teams). shock: (n, teams) strength draws."""
    idx = {t: i for i, t in enumerate(teams)}
    n = shock.shape[0]
    W = np.tile(base_w, (n, 1)).astype(float)
    D = np.tile(base_d, (n, 1)).astype(float)
    if len(rem):
        hi = rem.home_team_id.map(idx).to_numpy()
        ai = rem.away_team_id.map(idx).to_numpy()
        mh, ma = rem.mu_h.to_numpy(), rem.mu_a.to_numpy()
        margin = (mh - ma)[None, :] + shock[:, hi] - shock[:, ai] + rng.normal(0, sig_m, (n, len(rem)))
        margin = np.round(margin)
        tie = margin == 0
        p_home = (mh / (mh + ma))[None, :]
        margin = np.where(tie, np.where(rng.random(margin.shape) < p_home, 1, -1), margin)
        hw = margin > 0
        for j in range(len(rem)):
            W[:, hi[j]] += hw[:, j]
            W[:, ai[j]] += ~hw[:, j]
            D[:, hi[j]] += margin[:, j]
            D[:, ai[j]] -= margin[:, j]
    return W, D


def _rank(W: np.ndarray, D: np.ndarray, rng) -> np.ndarray:
    """Order of teams per sim (best first): wins, then differential, then a coin flip."""
    key = W * 1e4 + D * 10 + rng.random(W.shape)
    return np.argsort(-key, axis=1)


def default_lineups(model: M.PLLModel, as_of: str | None = None, moves: dict | None = None) -> dict:
    """{team: [player_ids]} the season projection uses before user depth-chart overrides."""
    as_of = as_of or str(dt.date.today())
    yr, mode, played, rem = season_schedule(as_of)
    teams = sorted(set(rem.home_team_id) | set(rem.away_team_id) | set(played.home_team_id) | set(played.away_team_id))
    tbl = _roster_table(model, moves)
    if mode.startswith("full"):
        return {t: depth_chart(model, t, tbl) for t in teams}
    out = {}
    for t in teams:
        ids = L.default_lineup(model, None, t).players
        ids = [p for p in ids if (moves or {}).get(p, t) == t]            # moved away / removed
        ids += [p for p, to in (moves or {}).items() if to == t and p not in ids]
        out[t] = ids
    return out


OFFSEASON_DAMP = 0.6     # share of the roster-turnover value credited (the rest: last season's results stand)


def _offseason_shift(model: M.PLLModel, teams: list, lineups: dict, par: dict) -> dict:
    """Goals of margin per game from roster turnover since last season, league-relative and damped."""
    P = model._P
    last = int(P.season.max()) if len(P) else 0
    P = P[P.season == last]
    raw = {}
    for t in teams:
        x = P[P.team_id == t]
        ng = x.game_id.nunique()
        if not ng:
            continue
        share = x.groupby("player_id").game_id.nunique() / ng
        was = sum(par.get(str(p), 0.0) * s for p, s in share.items()) * 18 / max(share.sum(), 1)
        now = sum(par.get(p, 0.0) for p in lineups.get(t, []))
        raw[t] = now - was
    if not raw:
        return {}
    avg = float(np.mean(list(raw.values())))
    return {t: OFFSEASON_DAMP * (v - avg) for t, v in raw.items()}


def _roster_table(model: M.PLLModel, moves: dict | None, positions: dict | None = None) -> pd.DataFrame:
    tbl = L.player_table(model).drop_duplicates("player_id").copy()
    for p, to in (moves or {}).items():
        tbl.loc[tbl.player_id == p, "current_team"] = to or "—"
    for p, pos in (positions or {}).items():       # position changes (never goalie <-> skater)
        cur = tbl.loc[tbl.player_id == p, "pos"]
        if len(cur) and (cur.iloc[0] == "G") == (pos == "G"):
            tbl.loc[tbl.player_id == p, "pos"] = pos
    return tbl


def season(model: M.PLLModel, as_of: str | None = None, n: int = N_SEASONS, seed: int = 7,
           lineups: dict | None = None, levers: dict | None = None, overrides: dict | None = None) -> SeasonProjection:
    """Project the regular season and playoffs as of `as_of` (default today). `model` must be fitted on
    games before as_of.

    overrides (Season overrides, all optional):
      team:   {team: {"margin": goals/game in remaining regular-season games, "playoff": extra goals/game in
               playoff games}}
      moves:  {player_id: team_id, or "" = removed for the season (retired, season-ending injury)}
      depth:  {team: [player_ids]} who dresses every remaining game (else the default lineup / depth chart)
      games:  {player_id: share of his team's remaining games he plays, 0-1}
      rating: {player_id: multiplier on his projection}
      starts: {team: {goalie_id: share of remaining starts}} (default: the dressed goalie starts every game)
      ratings: {player_id: {rating: value}} the model's player inputs (per-game rates vs an average opponent,
               fo_pct, sv_pct), replaced for the season; the matchup and context still apply per game
      team_ratings: {team: {attack, defence}} goals vs an average team
      positions: {player_id: position} he plays this season (a midfielder at attack, an LSM at close D)
    lineups / levers: older arguments, same as depth / team margin."""
    ov = dict(overrides or {})
    team_ov = {t: dict(v) for t, v in (ov.get("team") or {}).items()}
    for t, v in (levers or {}).items():
        team_ov.setdefault(t, {})["margin"] = team_ov.get(t, {}).get("margin", 0.0) + float(v)
    moves = ov.get("moves") or {}
    games_f = {p: float(np.clip(v, 0, 1)) for p, v in (ov.get("games") or {}).items()}
    rating = {p: float(v) for p, v in (ov.get("rating") or {}).items() if v != 1}
    p_ratings = {p: {k: float(x) for k, x in v.items()} for p, v in (ov.get("ratings") or {}).items() if v}
    t_ratings = {t: {k: float(x) for k, x in v.items()} for t, v in (ov.get("team_ratings") or {}).items() if v}
    pos_ov = {p: str(v) for p, v in (ov.get("positions") or {}).items() if v}
    as_of = as_of or str(dt.date.today())
    yr, mode, played, rem = season_schedule(as_of)
    conf = conferences(yr)
    teams = sorted(set(rem.home_team_id) | set(rem.away_team_id) | set(played.home_team_id) | set(played.away_team_id))
    tbl = _roster_table(model, moves, pos_ov)
    off = mode.startswith("full")
    lu = default_lineups(model, as_of, moves)
    lu.update({t: list(v) for t, v in (ov.get("depth") or {}).items() if t in lu})
    lu.update({t: list(v) for t, v in (lineups or {}).items()})
    for t in lu:                                       # removed / moved players never dress for the old team
        lu[t] = [p for p in lu[t] if moves.get(p, t) == t]
    for t in (ov.get("depth") or {}):                 # a signing made after a custom depth chart still dresses
        if t in lu:
            lu[t] += [p for p, to in moves.items() if to == t and p not in lu[t]]

    # project each remaining game (means only) and collect per-game player means
    proj_date = max(as_of, str(rem.date.min())) if len(rem) else as_of
    rows, pmeans = [], []
    cache = {}

    # goalie starts: {team: {goalie: share}}. Each game is projected once per starting-goalie pair and the
    # results blended by share, so a split moves both the goalies' saves and the goals the team allows.
    starts = {}
    pos_of_all = dict(zip(tbl.player_id, tbl.pos))
    for t, sp_ in (ov.get("starts") or {}).items():
        sp_ = {g: float(v) for g, v in (sp_ or {}).items() if float(v) > 0 and moves.get(g, t) == t}
        tot = sum(sp_.values())
        if t in lu and tot > 0:
            starts[t] = {g: v / tot for g, v in sp_.items()}
            lu[t] = [p for p in lu[t] if pos_of_all.get(p) != "G" or p in starts[t]] + \
                [g for g in starts[t] if g not in lu[t]]

    def _proj1(h, a, d, hp, ap, hg, ag):
        gp = model.project(h, a, d, home_players=hp, away_players=ap, home_goalie=hg, away_goalie=ag, sims=False,
                           player_adj=rating, ratings=p_ratings, team_ratings=t_ratings, positions=pos_ov)
        return gp.home_scores, gp.away_scores, [(p.player_id, p.team_id, p.pos, dict(p.mean)) for p in gp.players]

    def _proj(h, a, d, hp, ap):
        hs = list(starts.get(h, {None: 1.0}).items())
        as_ = list(starts.get(a, {None: 1.0}).items())
        if len(hs) == 1 and len(as_) == 1:
            return _proj1(h, a, d, hp, ap, hs[0][0], as_[0][0])
        mh = ma = 0.0
        acc: dict = {}
        for hg, wh in hs:
            for ag, wa in as_:
                w = wh * wa
                sh, sa, pl = _proj1(h, a, d, hp, ap, hg, ag)
                mh, ma = mh + w * sh, ma + w * sa
                for pid, tid, pos, mean in pl:
                    k = (pid, tid, pos)
                    cur = acc.setdefault(k, {})
                    for s, v in mean.items():
                        cur[s] = cur.get(s, 0.0) + w * v
        return mh, ma, [(pid, tid, pos, m_) for (pid, tid, pos), m_ in acc.items()]

    for r in rem.itertuples():
        key = (r.home_team_id, r.away_team_id)
        if key not in cache:
            h, a = r.home_team_id, r.away_team_id
            d = proj_date if off else r.date
            cache[key] = _proj(h, a, d, lu[h], lu[a])
        mh, ma, pl = cache[key]
        rows.append((r.game_id, r.date, r.home_team_id, r.away_team_id, mh, ma))
        pmeans += [(pid, tid, pos, {s: v * games_f.get(pid, 1.0) for s, v in m.items()}) for pid, tid, pos, m in pl]
    remd = pd.DataFrame(rows, columns=["game_id", "date", "home_team_id", "away_team_id", "mu_h", "mu_a"])
    levers = {t: v.get("margin", 0.0) for t, v in team_ov.items() if v.get("margin")}
    # roster changes against the default lineups move team strength by the players' PAR (points added per game
    # above replacement): the game model's team ratings are built from results, so they don't see a trade
    base_lu = default_lineups(model, as_of, None)
    par = player_value(model)
    roster_shift = {}
    pos_of = dict(zip(tbl.player_id, tbl.pos))
    for t in teams:
        now = {p: games_f.get(p, 1.0) for p in lu.get(t, [])}
        was = {p: 1.0 for p in base_lu.get(t, [])}
        shift = sum(par.get(p, 0.0) * f for p, f in now.items()) - sum(par.get(p, 0.0) * f for p, f in was.items())
        # games a part-time player misses go to the best healthy bench player at his position
        bench = tbl[(tbl.current_team == t) & ~tbl.player_id.isin(lu.get(t, [])) &
                    ~tbl.injury.isin(sorted(L.OUT_STATUSES))]
        for p, f in now.items():
            if f < 1.0:
                sub = bench[bench.pos == pos_of.get(p)].player_id
                shift += (1 - f) * max([par.get(s, 0.0) for s in sub], default=0.0)
        if abs(shift) > 1e-6:
            roster_shift[t] = shift
            levers[t] = levers.get(t, 0.0) + shift
    # off season: team ratings come from last season's results, but players have left and joined since. Value
    # the projected depth chart against who actually played last season (games-weighted PAR), relative to
    # the league (the depth chart's best-18 always beats a season of injuries and rotation), damped.
    offseason = {}
    if off:
        offseason = _offseason_shift(model, teams, base_lu, par)
        for t, v in offseason.items():
            levers[t] = levers.get(t, 0.0) + v
    playoff_adj = {t: v.get("playoff", 0.0) for t, v in team_ov.items()}
    for t, v in levers.items():
        h, a = remd.home_team_id == t, remd.away_team_id == t
        remd.loc[h, "mu_h"] += v / 2
        remd.loc[h, "mu_a"] -= v / 2
        remd.loc[a, "mu_a"] += v / 2
        remd.loc[a, "mu_h"] -= v / 2
    remd[["mu_h", "mu_a"]] = remd[["mu_h", "mu_a"]].clip(lower=1.0)

    # base standings from finished games
    base = {t: [0, 0, 0] for t in teams}           # wins, losses, diff
    for r in played.itertuples():
        h, a = int(r.home_score), int(r.away_score)
        base[r.home_team_id][0 if h > a else 1] += 1
        base[r.away_team_id][0 if a > h else 1] += 1
        base[r.home_team_id][2] += h - a
        base[r.away_team_id][2] += a - h
    bw = np.array([base[t][0] for t in teams])
    bd = np.array([base[t][2] for t in teams])
    frac_left = len(remd) / max(len(remd) + len(played), 1)
    tau = TAU_MID + (TAU_PRE - TAU_MID) * frac_left if frac_left > 0.5 else TAU_MID * (frac_left / 0.5) ** 0.5
    rng = np.random.default_rng(seed)
    sig_m = float(model._margin_sigma)
    shock = rng.normal(0, tau, (n, len(teams)))
    W, D = _standings_sim(teams, bw, bd, remd, sig_m, shock, rng)
    order = _rank(W, D, rng)

    # playoffs
    T = len(teams)
    seed_overall = np.empty_like(order)
    seed_overall[np.arange(n)[:, None], order] = np.arange(T)[None, :]
    use_conf = yr >= CONFERENCES_SINCE and all(conf.get(t) for t in teams)
    made = np.zeros((n, T), bool)
    bye = np.zeros((n, T), bool)
    semis = np.zeros((n, T), bool)
    final = np.zeros((n, T), bool)
    champ = np.zeros((n, T), bool)
    confs = sorted({conf.get(t, "") for t in teams}) if use_conf else [""]
    rating = np.zeros(T)
    for i, t in enumerate(teams):                     # model margin vs an average team, neutral site
        g = remd[(remd.home_team_id == t) | (remd.away_team_id == t)]
        if len(g):
            m_ = np.where(g.home_team_id == t, g.mu_h - g.mu_a - M.HOME_EDGE, g.mu_a - g.mu_h + M.HOME_EDGE)
            rating[i] = float(np.mean(m_))
        else:
            rating[i] = float(bd[i] / max(base[t][0] + base[t][1], 1)) + levers.get(t, 0.0)
    rating_po = rating + np.array([playoff_adj.get(t, 0.0) for t in teams])
    tot_avg = float((remd.mu_h + remd.mu_a).mean()) if len(remd) else 24.0

    def play(h: np.ndarray, a: np.ndarray, neutral: bool = False) -> np.ndarray:
        """Vectorised: winner index for each sim given home/away team indices."""
        rows_ = np.arange(n)
        # same per-sim strength shock as the regular season: a team that over-performed keeps it
        mh = rating_po[h] - rating_po[a] + shock[rows_, h] - shock[rows_, a] + (0 if neutral else M.HOME_EDGE)
        x = mh + rng.normal(0, sig_m, n)
        home_win = np.where(np.round(x) == 0, rng.random(n) < 0.5 + mh / (2 * tot_avg), x > 0)
        return np.where(home_win, h, a)

    conf_champs = []
    tidx = np.array([conf.get(t, "") for t in teams])
    for c in confs:
        members = np.where(tidx == c)[0] if use_conf else np.arange(T)
        # conference order per sim
        sub = order[np.isin(order, members)].reshape(n, -1)
        if use_conf:
            s1, s2, s3 = sub[:, 0], sub[:, 1], sub[:, 2]
            for s_ in (s1, s2, s3):
                made[np.arange(n), s_] = True
            bye[np.arange(n), s1] = True
            qf = play(s2, s3)
            semis[np.arange(n), s1] = True
            semis[np.arange(n), qf] = True
            sf = play(s1, qf)
            final[np.arange(n), sf] = True
            conf_champs.append(sf)
        else:                                          # pre-2025: top 6 overall; 1,2 byes; 3v6, 4v5; reseed
            top = sub[:, :6]
            made[np.arange(n)[:, None], top] = True
            bye[np.arange(n)[:, None], top[:, :2]] = True
            q1, q2 = play(top[:, 2], top[:, 5]), play(top[:, 3], top[:, 4])
            for x in (top[:, 0], top[:, 1], q1, q2):
                semis[np.arange(n), x] = True
            low = np.where(seed_overall[np.arange(n), q1] > seed_overall[np.arange(n), q2], q1, q2)
            high = np.where(low == q1, q2, q1)
            f1, f2 = play(top[:, 0], low), play(top[:, 1], high)
            final[np.arange(n), f1] = True
            final[np.arange(n), f2] = True
            conf_champs = [f1, f2]
    if len(conf_champs) == 2:
        ch = play(conf_champs[0], conf_champs[1], neutral=True)
        champ[np.arange(n), ch] = True

    # team summary
    left = {t: int(((remd.home_team_id == t) | (remd.away_team_id == t)).sum()) for t in teams}
    losses = np.array([base[t][1] for t in teams])
    games_total = bw + losses + np.array([left[t] for t in teams])
    out = pd.DataFrame({
        "team": teams, "conference": [conf.get(t, "") for t in teams],
        "w": bw, "l": losses, "diff": bd, "left": [left[t] for t in teams],
        "proj_w": W.mean(0), "proj_l": games_total - W.mean(0), "proj_diff": D.mean(0),
        "w_p10": np.percentile(W, 10, axis=0), "w_p90": np.percentile(W, 90, axis=0),
        "rating": rating, "playoffs": made.mean(0), "bye": bye.mean(0), "semis": semis.mean(0),
        "final": final.mean(0), "champion": champ.mean(0),
        "first_overall": (order[:, 0][:, None] == np.arange(T)[None, :]).mean(0),
        "last_overall": (order[:, -1][:, None] == np.arange(T)[None, :]).mean(0)})
    if use_conf:
        cw = np.zeros(T)
        for c in confs:
            members = np.where(tidx == c)[0]
            sub = order[np.isin(order, members)].reshape(n, -1)
            cw[members] = [(sub[:, 0] == m).mean() for m in members]
        out["conf_first"] = cw
    out = out.sort_values(["proj_w", "proj_diff"], ascending=False).reset_index(drop=True)
    seeds = pd.DataFrame((seed_overall[:, :, None] == np.arange(T)[None, None, :]).mean(0),
                         index=teams, columns=[f"{k + 1}" for k in range(T)])
    wins = pd.DataFrame({t: np.bincount(W[:, i].astype(int), minlength=int(W.max()) + 1) / n
                         for i, t in enumerate(teams)})

    # players: actual + projected remaining
    P = model.P
    act = P[(P.season == yr) & (P.competition_type == "regular") & (P.date < pd.Timestamp(as_of))] \
        if "competition_type" in P else P[(P.season == yr) & (P.date < pd.Timestamp(as_of))]
    a = act.groupby("player_id").agg(gp=("game_id", "nunique"), **{f"a_{s}": (s, "sum") for s in PLAYER_STATS if s in act})
    pm = pd.DataFrame([(pid, tid, pos, s, v) for pid, tid, pos, m in pmeans for s, v in m.items()],
                      columns=["player_id", "team", "pos", "stat", "v"])
    if len(pm):
        pr = pm.pivot_table(index=["player_id"], columns="stat", values="v", aggfunc="sum").add_prefix("r_")
        g_left = pm.drop_duplicates(["player_id", "team"]).groupby("player_id").team.first()
        st_share = {g: v for sp_ in starts.values() for g, v in sp_.items()}
        pr["games_left"] = pd.Series({p: left.get(t, 0) * games_f.get(p, 1.0) * st_share.get(p, 1.0)
                                      for p, t in g_left.items()})
        pr["team"] = g_left
        pr["pos"] = pm.drop_duplicates("player_id").set_index("player_id").pos
    else:
        pr = pd.DataFrame(columns=["games_left", "team", "pos"])
    pl = a.join(pr, how="outer")
    nm = dict(zip(tbl.player_id, tbl.name))
    cur = dict(zip(tbl.player_id, tbl.current_team))
    pos0 = dict(zip(tbl.player_id, tbl.pos))
    pl["name"] = pl.index.map(lambda p: nm.get(p, p))
    pl["team"] = pl.team.fillna(pd.Series(pl.index.map(lambda p: cur.get(p, "")), index=pl.index))
    pl["pos"] = pl.pos.fillna(pd.Series(pl.index.map(lambda p: pos0.get(p, "")), index=pl.index))
    pl["gp"] = pl.gp.fillna(0).astype(int)
    pl["games_left"] = pl.games_left.fillna(0).round(1)
    for s in PLAYER_STATS:
        a_, r_ = pl.get(f"a_{s}", 0), pl.get(f"r_{s}", 0)
        pl[f"a_{s}"] = pd.Series(a_, index=pl.index).fillna(0) if not np.isscalar(a_) else 0.0
        pl[f"r_{s}"] = pd.Series(r_, index=pl.index).fillna(0) if not np.isscalar(r_) else 0.0
        pl[s] = pl[f"a_{s}"] + pl[f"r_{s}"]
    pl = pl.reset_index().rename(columns={"index": "player_id"})
    return SeasonProjection(yr, as_of, mode if len(remd) else "complete", played, remd, out, seeds, pl,
                            conf=conf, wins_dist=wins, n_sims=n, sigma=sig_m, levers=dict(levers), overrides=ov, lineups=lu,
                            roster_shift=roster_shift, offseason=offseason)


def leader_probs(sp: SeasonProjection, stat: str, top: int = 15, n: int = 4000, seed: int = 3) -> pd.DataFrame:
    """P(each player leads the league in `stat`) by simulating remaining production: per-game Poisson
    totals with a season-level player shock (role / health uncertainty, sd 25%)."""
    p = sp.players
    p = p[(p[stat] > 0)].nlargest(40, stat)
    if p.empty:
        return p
    rng = np.random.default_rng(seed)
    lam = p[f"r_{stat}"].to_numpy()
    shock = rng.lognormal(-0.5 * 0.25 ** 2, 0.25, (n, len(p)))
    tot = p[f"a_{stat}"].to_numpy()[None, :] + rng.poisson(lam[None, :] * shock)
    best = tot.max(1, keepdims=True)
    lead = (tot == best) / (tot == best).sum(1, keepdims=True)
    out = p[["player_id", "name", "team", "pos", "gp", "games_left", f"a_{stat}", stat]].copy()
    out["p_lead"] = lead.mean(0)
    out["p10"], out["p90"] = np.percentile(tot, 10, axis=0), np.percentile(tot, 90, axis=0)
    return out.sort_values(["p_lead", stat], ascending=False).head(top)
