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
    for pos, k in POS_SHAPE.items():
        cand = roster[roster.pos == pos].player_id.tolist()
        out += sorted(cand, key=lambda p: score[p], reverse=True)[:k]
    return out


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


def season(model: M.PLLModel, as_of: str | None = None, n: int = N_SEASONS, seed: int = 7,
           lineups: dict | None = None, levers: dict | None = None) -> SeasonProjection:
    """Project the regular season and playoffs as of `as_of` (default today). `model` must be fitted on
    games before as_of. lineups: {team: [player_ids]} to override who plays every remaining game.
    levers: {team: goals of margin per game} user strength tweaks (half added to the team's expected score,
    half taken off its opponents'), applied to remaining and playoff games."""
    as_of = as_of or str(dt.date.today())
    yr, mode, played, rem = season_schedule(as_of)
    conf = conferences(yr)
    teams = sorted(set(rem.home_team_id) | set(rem.away_team_id) | set(played.home_team_id) | set(played.away_team_id))
    tbl = L.player_table(model)
    off = mode.startswith("full")
    lu = dict(lineups or {})
    for t in teams:
        if t not in lu:
            lu[t] = depth_chart(model, t, tbl) if off else L.default_lineup(model, None, t).players

    # project each remaining game (means only) and collect per-game player means
    proj_date = max(as_of, str(rem.date.min())) if len(rem) else as_of
    rows, pmeans = [], []
    cache = {}
    for r in rem.itertuples():
        key = (r.home_team_id, r.away_team_id)
        if key not in cache:
            gp = model.project(r.home_team_id, r.away_team_id, proj_date if off else r.date,
                               home_players=lu[r.home_team_id], away_players=lu[r.away_team_id], sims=False)
            cache[key] = (gp.home_scores, gp.away_scores, [(p.player_id, p.team_id, p.pos, dict(p.mean))
                                                           for p in gp.players])
        mh, ma, pl = cache[key]
        rows.append((r.game_id, r.date, r.home_team_id, r.away_team_id, mh, ma))
        pmeans += [(pid, tid, pos, m) for pid, tid, pos, m in pl]
    remd = pd.DataFrame(rows, columns=["game_id", "date", "home_team_id", "away_team_id", "mu_h", "mu_a"])
    for t, v in (levers or {}).items():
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
            rating[i] = float(bd[i] / max(base[t][0] + base[t][1], 1)) + (levers or {}).get(t, 0.0)
    tot_avg = float((remd.mu_h + remd.mu_a).mean()) if len(remd) else 24.0

    def play(h: np.ndarray, a: np.ndarray, neutral: bool = False) -> np.ndarray:
        """Vectorised: winner index for each sim given home/away team indices."""
        rows_ = np.arange(n)
        # same per-sim strength shock as the regular season: a team that over-performed keeps it
        mh = rating[h] - rating[a] + shock[rows_, h] - shock[rows_, a] + (0 if neutral else M.HOME_EDGE)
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
        n_left = pm[pm.stat == pm.stat.iloc[0]].groupby("player_id").size() if False else \
            pd.Series({p: left.get(t, 0) for p, t in g_left.items()})
        pr["games_left"] = n_left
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
    pl["games_left"] = pl.games_left.fillna(0).astype(int)
    for s in PLAYER_STATS:
        a_, r_ = pl.get(f"a_{s}", 0), pl.get(f"r_{s}", 0)
        pl[f"a_{s}"] = pd.Series(a_, index=pl.index).fillna(0) if not np.isscalar(a_) else 0.0
        pl[f"r_{s}"] = pd.Series(r_, index=pl.index).fillna(0) if not np.isscalar(r_) else 0.0
        pl[s] = pl[f"a_{s}"] + pl[f"r_{s}"]
    pl = pl.reset_index().rename(columns={"index": "player_id"})
    return SeasonProjection(yr, as_of, mode if len(remd) else "complete", played, remd, out, seeds, pl,
                            conf=conf, wins_dist=wins, n_sims=n, sigma=sig_m, levers=dict(levers or {}))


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
