"""Trends for a slate: form, streaks, hit rates, matchups, milestones, team form. Context only, computed
from games strictly before the slate date; none of it feeds the projection (the model already weights
recent games, and short-run form adds nothing on top in the backtest), so every table shows the model's
number next to the trend.

PLL seasons are 10-12 games, so "recent" is FORM_N = 4 games and "usual" is the player's previous
BASE_N games before those (this season and last).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FORM_N = 4
BASE_N = 16
MIN_BASE = 6
STREAK_STATS = {"points": "Point streak", "goals": "Goal streak", "assists": "Assist streak"}
DROUGHT_MIN = {"points": 2.0, "goals": 1.2}       # usual per-game rate before a drought counts
MILESTONES = {"points": 50, "goals": 50, "assists": 50, "ground_balls": 100, "caused_turnovers": 25,
              "saves": 250, "faceoffs_won": 250, "games": 50}
REGULAR_PTS = 1.0                                  # usual points a game to show in Hot & cold by default


def _num(x):
    return pd.to_numeric(x, errors="coerce").fillna(0.0)


def history(P: pd.DataFrame, day: str) -> pd.DataFrame:
    """Player-game rows before `day` (regular season and playoffs), newest last."""
    h = P[P.date < pd.Timestamp(day)].copy()
    h["season"] = pd.to_numeric(h.season, errors="coerce").fillna(0).astype(int)
    for c in ("position", "team_id", "opponent_team_id", "player_id"):
        if c in h:
            h[c] = h[c].astype(object).where(h[c].notna(), "").astype(str)
    for c in ("points", "goals", "assists", "two_point_goals", "shots", "shots_on_goal", "ground_balls",
              "caused_turnovers", "turnovers", "saves", "faceoffs_won", "faceoffs_lost", "goals_against"):
        if c in h:
            h[c] = _num(h[c])
    return h.sort_values(["player_id", "date", "game_id"])


def form(h: pd.DataFrame, players: pd.DataFrame) -> pd.DataFrame:
    """Last FORM_N games vs the BASE_N before them, for tonight's skaters. players: Slate projection rows
    (player_id, Player, Team, Pos, points, goals, shots...)."""
    ids = set(players.player_id)
    x = h[h.player_id.isin(ids) & (h.position != "G")]
    if x.empty:
        return pd.DataFrame()
    x = x.assign(k=x.groupby("player_id").cumcount(ascending=False))
    rec, base = x[x.k < FORM_N], x[(x.k >= FORM_N) & (x.k < FORM_N + BASE_N)]
    cols = ["points", "goals", "assists", "shots", "shots_on_goal", "ground_balls"]
    r = rec.groupby("player_id")[cols].mean().add_prefix("r_").join(rec.groupby("player_id").size().rename("gp_r"))
    b = base.groupby("player_id")[cols].mean().add_prefix("b_").join(base.groupby("player_id").size().rename("gp_b"))
    d = r.join(b, how="inner")
    d = d[(d.gp_r >= 3) & (d.gp_b >= MIN_BASE)]
    if d.empty:
        return pd.DataFrame()
    # heat: points and shots vs usual, in Poisson standard errors over the recent games
    se_p = np.sqrt(d.b_points.clip(lower=0.3) / d.gp_r)
    se_s = np.sqrt(d.b_shots.clip(lower=0.5) / d.gp_r)
    d["heat"] = 0.6 * (d.r_points - d.b_points) / se_p + 0.4 * (d.r_shots - d.b_shots) / se_s
    d["sh_r"] = d.r_goals / d.r_shots.replace(0, np.nan)
    d["sh_b"] = d.b_goals / d.b_shots.replace(0, np.nan)
    d["driver"] = [_driver(r_) for r_ in d.itertuples()]
    last = rec.sort_values("date").groupby("player_id").tail(FORM_N)
    d["log"] = last.groupby("player_id").points.apply(lambda s: " ".join(str(int(v)) for v in s))
    pj = players.set_index("player_id")
    d = d.join(pj[["Player", "Team", "Pos", "points", "goals", "shots"]].rename(
        columns={"points": "proj_pts", "goals": "proj_g", "shots": "proj_shots"}), how="inner")
    return d.reset_index()


def _driver(r) -> str:
    bits = []
    if r.b_shots > 0 and abs(r.r_shots - r.b_shots) >= max(1.5, 0.3 * r.b_shots):
        bits.append(f"{'more' if r.r_shots > r.b_shots else 'fewer'} shots ({r.r_shots:.1f} vs {r.b_shots:.1f})")
    if pd.notna(r.sh_r) and pd.notna(r.sh_b) and r.r_shots >= 2 and abs(r.sh_r - r.sh_b) >= 0.10:
        bits.append(f"shooting {r.sh_r:.0%} (usually {r.sh_b:.0%})")
    if abs(r.r_assists - r.b_assists) >= 1.0:
        bits.append(f"{'more' if r.r_assists > r.b_assists else 'fewer'} assists ({r.r_assists:.1f} vs {r.b_assists:.1f})")
    return "; ".join(bits) or "spread across the box score"


def streaks(h: pd.DataFrame, players: pd.DataFrame, season: int) -> pd.DataFrame:
    """Active streaks this season (consecutive games played) and droughts for usual producers."""
    ids = set(players.player_id)
    x = h[h.player_id.isin(ids) & (h.season == season) & (h.position != "G")]
    rows = []
    pj = players.set_index("player_id")
    for pid, g in x.groupby("player_id"):
        g = g.sort_values("date")
        for s, lab in STREAK_STATS.items():
            v = (g[s] > 0).to_numpy()[::-1]
            run = int(np.argmin(v)) if not v.all() else len(v)
            if run >= 3:
                rows.append({"player_id": pid, "kind": "Hot", "streak": lab, "games": run,
                             "during": f"{int(g[s].tail(run).sum())} {s.replace('_', ' ')}", "stat": s,
                             "since": g.date.iloc[-run]})
        for s, rate in DROUGHT_MIN.items():
            prev = h[(h.player_id == pid) & (h.date < g.date.iloc[0])].tail(BASE_N)
            usual = pd.concat([prev[s], g[s]]).mean() if len(prev) + len(g) >= MIN_BASE else 0
            v = (g[s] == 0).to_numpy()[::-1]
            run = int(np.argmin(v)) if not v.all() else len(v)
            if usual >= rate and run >= 2:
                rows.append({"player_id": pid, "kind": "Cold", "streak": f"No {s.rstrip('s')}" if s == "goals" else
                             "No points", "games": run, "during": f"usually {usual:.1f} a game", "stat": s,
                             "since": g.date.iloc[-run]})
    if not rows:
        return pd.DataFrame()
    d = pd.DataFrame(rows)
    return d.join(pj[["Player", "Team", "Pos"]], on="player_id")


def hit_rates(h: pd.DataFrame, players: pd.DataFrame, stat: str, k: int, n: int | None, season: int) -> pd.DataFrame:
    """How often each player reached k+ of `stat` in his last n games (n None = this season)."""
    ids = set(players.player_id)
    x = h[h.player_id.isin(ids)]
    if n is None:
        x = x[x.season == season]
    else:
        x = x.groupby("player_id").tail(n)
    if x.empty or stat not in x:
        return pd.DataFrame()
    hit = x[stat] >= k
    g = x.assign(hit=hit).groupby("player_id")
    d = pd.DataFrame({"gp": g.size(), "hits": g.hit.sum()})
    d["rate"] = d.hits / d.gp
    d["run"] = g.hit.apply(lambda s: int(np.argmin(s.to_numpy()[::-1])) if not s.all() else len(s))
    ss = h[h.player_id.isin(ids) & (h.season == season)]
    d["season_rate"] = (ss[stat] >= k).groupby(ss.player_id).mean()
    return d.join(players.set_index("player_id")[["Player", "Team", "Pos"]], how="inner").reset_index()


def matchups(h: pd.DataFrame, players: pd.DataFrame, opp: dict, min_gp: int = 3) -> pd.DataFrame:
    """Each player's points per game against tonight's opponent vs against everyone else (all seasons)."""
    pj = players.set_index("player_id")
    x = h[h.player_id.isin(pj.index) & (h.position != "G")]
    if x.empty:
        return pd.DataFrame()
    x = x.assign(tonight=x.player_id.map(lambda p: opp.get(pj.at[p, "Team"], ("",))[0] if p in pj.index else ""))
    vs = x[x.opponent_team_id == x.tonight]
    oth = x[x.opponent_team_id != x.tonight]
    a = vs.groupby("player_id").agg(gp_vs=("game_id", "size"), pts_vs=("points", "sum"), g_vs=("goals", "sum"),
                                    last=("date", "max"))
    b = oth.groupby("player_id").agg(gp_o=("game_id", "size"), pts_o=("points", "mean"))
    d = a.join(b, how="inner")
    d = d[d.gp_vs >= min_gp]
    if d.empty:
        return d
    d["ppg_vs"] = d.pts_vs / d.gp_vs
    d["score"] = (d.ppg_vs - d.pts_o) * d.gp_vs / (d.gp_vs + 4)        # shrunk gap
    d = d.join(pj[["Player", "Team", "Pos", "points"]], how="inner")
    d["opp"] = d.Team.map(lambda t: opp.get(t, ("",))[0])
    return d.reset_index()


def _plain(T: pd.DataFrame) -> pd.DataFrame:
    T = T.copy()
    for c in ("scores", "opp_scores", "shots", "opp_shots", "faceoffs_won", "faceoffs", "saves", "opp_goals", "is_home"):
        if c in T:
            T[c] = pd.to_numeric(T[c], errors="coerce").astype(float).fillna(0.0)
    for c in ("team_id", "opp_id"):
        T[c] = T[c].astype(str)
    return T


def head_to_head(T: pd.DataFrame, home: str, away: str, day: str, n: int = 8) -> pd.DataFrame:
    """Last n meetings, from the home team's side."""
    T = _plain(T)
    m = T[(T.team_id == home) & (T.opp_id == away) & (T.date < pd.Timestamp(day))]
    return m.sort_values("date", ascending=False).head(n)


def team_form(T: pd.DataFrame, teams, day: str, n: int) -> pd.DataFrame:
    T = _plain(T)
    x = T[(T.team_id.isin(teams)) & (T.date < pd.Timestamp(day))].sort_values("date")
    x = x.groupby("team_id").tail(n)
    g = x.groupby("team_id")
    d = pd.DataFrame({"gp": g.size(), "w": g.apply(lambda d: int((d.scores > d.opp_scores).sum()), include_groups=False),
                      "sf": g.scores.mean(), "sa": g.opp_scores.mean(),
                      "shot_share": g.shots.sum() / (g.shots.sum() + g.opp_shots.sum()),
                      "fo": g.faceoffs_won.sum() / g.faceoffs.sum().replace(0, np.nan),
                      "sv": g.saves.sum() / (g.saves.sum() + g.opp_goals.sum()),
                      "last": g.apply(lambda d: "".join("W" if a > b else "L" for a, b in zip(d.scores, d.opp_scores)),
                                      include_groups=False)})
    d["l"] = d.gp - d.w
    return d.reset_index()


def milestones(h_all: pd.DataFrame, players: pd.DataFrame, reach: float = 1.0) -> pd.DataFrame:
    """Career totals (box scores since 2019) within reach tonight: needs <= max(2, reach x projection)."""
    pj = players.set_index("player_id")
    x = h_all[h_all.player_id.isin(pj.index)]
    if x.empty:
        return pd.DataFrame()
    tot = x.groupby("player_id").agg(points=("points", "sum"), goals=("goals", "sum"), assists=("assists", "sum"),
                                     ground_balls=("ground_balls", "sum"), caused_turnovers=("caused_turnovers", "sum"),
                                     saves=("saves", "sum"), faceoffs_won=("faceoffs_won", "sum"),
                                     games=("game_id", "nunique"))
    rows = []
    for pid, r in tot.iterrows():
        for s, every in MILESTONES.items():
            v = int(r[s])
            nxt = (v // every + 1) * every
            need = nxt - v
            proj = 1.0 if s == "games" else float(pj.at[pid, s]) if s in pj.columns and pd.notna(pj.at[pid, s]) else 0.0
            if proj <= 0:
                continue
            if (s == "games" and need == 1) or (s != "games" and need <= max(2, reach * proj) and v >= every * 0.6):
                rows.append({"player_id": pid, "stat": s, "now": v, "target": nxt, "needs": need, "proj": proj})
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).join(pj[["Player", "Team", "Pos"]], on="player_id")
