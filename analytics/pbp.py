"""Cached loaders for the play-by-play and rating pages (Game centre, Possessions & shooting, Assist
network, Player ratings). Play-by-play covers 2021 onward; box-score tables go back to 2019.

Everything is read straight from the curated parquet (the warehouse has no pbp marts), cached on the
file's mtime so a data refresh shows up without a restart.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from pll import ratings as R

CUR = R.CUR


def _mtime(name: str) -> float:
    f = CUR / f"{name}.parquet"
    return f.stat().st_mtime if f.exists() else 0.0


@st.cache_data(show_spinner=False, max_entries=24)
def _read(name: str, mtime: float, columns: tuple | None = None) -> pd.DataFrame:
    f = CUR / f"{name}.parquet"
    if not f.exists():
        return pd.DataFrame()
    return pd.read_parquet(f, columns=list(columns) if columns else None)


def read(name: str, columns: list[str] | None = None) -> pd.DataFrame:
    return _read(name, _mtime(name), tuple(columns) if columns else None)


def has_pbp() -> bool:
    return _mtime("pbp_shots") > 0


def names() -> pd.Series:
    """player_id -> most recent full name."""
    p = read("player_game_stats_all", ["player_id", "full_name", "game_date_utc"])
    return p.sort_values("game_date_utc").groupby("player_id").full_name.last()


def team_names() -> dict:
    t = read("team_directory")
    return dict(zip(t.team_id, t.team_name)) if len(t) else {}


def schedule() -> pd.DataFrame:
    s = read("game_schedule_all")
    s = s.copy()
    s["final"] = s.event_status_label.eq("final")
    s["date"] = pd.to_datetime(s.game_date_guess, utc=True, errors="coerce")
    return s.sort_values("date")


# ---------------------------------------------------------------- ratings

@st.cache_data(show_spinner="Rating players...", max_entries=4)
def _ratings(mtime: float):
    # Performance PAR: what each player's games were actually worth (no shrinkage, actual finishing). The
    # predictive version lives in the Projections app (pll/season.player_value).
    pg = R.player_games()
    season = R.ratings(pg, ["season"], min_games=1, performance=True)
    career = R.ratings(pg, [], min_games=R.MIN_GAMES_CAREER, performance=True)
    games = R.game_values(pg)[["season", "game_id", "game_date_utc", "player_id", "full_name", "team_id",
                               "opponent_team_id", "position", "par", "c_finish"] + R.GAME_COMPONENTS].copy()
    return season, career, games


def _code_version() -> float:
    """Changes whenever pll/ratings.py changes, so a formula change is never served from a cache built by the
    old code (st.cache_data outlives a redeploy on Streamlit Cloud)."""
    import hashlib
    h = hashlib.md5(Path(R.__file__).read_bytes()).hexdigest()
    return int(h[:8], 16) / 1e3


def ratings():
    """(season performance ratings at min_games=1, career ratings, per-game values with components)."""
    return _ratings(_mtime("player_game_stats_all") + _code_version())


def ranked(season_df: pd.DataFrame, min_games: int) -> pd.DataFrame:
    """Re-rank a season board at a different minimum-games threshold (ranks within season)."""
    d = season_df.copy()
    d["ranked"] = d.games >= min_games
    d["overall_rank"] = d[d.ranked].groupby("season").par_rep.rank(ascending=False, method="min")
    d["pos_rank"] = d[d.ranked].groupby(["season", "pos"]).par_rep.rank(ascending=False, method="min")
    return d


# ---------------------------------------------------------------- game centre

def game_events(slug: str) -> pd.DataFrame:
    e = read("pbp_events_clean")
    return e[e.game_slug == slug].sort_values("event_index")


def game_shots(slug: str) -> pd.DataFrame:
    s = read("pbp_shots")
    return s[s.game_slug == slug]


def scoring(events: pd.DataFrame) -> pd.DataFrame:
    """One row per goal: team, points (from the running score), and the score after it."""
    g = events[events.eventType == "goal"][["elapsed_seconds", "period", "teamId", "run_home_score", "run_away_score",
                                            "description"]].copy()
    h, a = g.run_home_score.astype(float), g.run_away_score.astype(float)
    g["points"] = (h.diff().fillna(h) + a.diff().fillna(a)).clip(lower=1)
    return g


def runs(goals: pd.DataFrame) -> pd.DataFrame:
    """Unanswered scoring runs (in points) from `scoring()`, longest first."""
    key = (goals.teamId != goals.teamId.shift()).cumsum()
    d = goals.groupby(key).agg(team=("teamId", "first"), points=("points", "sum"), goals=("points", "size"),
                               from_s=("elapsed_seconds", "first"), to_s=("elapsed_seconds", "last"))
    return d.sort_values(["points", "goals"], ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------- possessions & shooting

@st.cache_data(show_spinner=False, max_entries=4)
def _team_possessions(mtime: float) -> pd.DataFrame:
    p = read("pbp_possessions")
    sched = read("game_schedule_all", ["slug", "home_team_id", "away_team_id", "competition_type"])
    p = p.merge(sched, left_on="game_slug", right_on="slug", how="left")
    p["opp"] = p.home_team_id.where(p.team_id != p.home_team_id, p.away_team_id)
    p["regular"] = p.competition_type.ne("post")
    off = p.groupby(["season", "team_id", "regular"]).agg(
        games=("game_slug", "nunique"), poss=("points", "size"), pts=("points", "sum"),
        secs=("duration_seconds", "mean"), shots=("n_shots", "sum"),
        goal=("end_type", lambda x: (x == "goal").mean()), turnover=("end_type", lambda x: (x == "turnover").mean()),
        shot_clock=("end_type", lambda x: (x == "shotclockexpired").mean()),
        change=("end_type", lambda x: (x == "change").mean()))
    dfn = p.groupby(["season", "opp", "regular"]).agg(opp_poss=("points", "size"), opp_pts=("points", "sum"),
                                                       opp_secs=("duration_seconds", "mean"))
    dfn.index = dfn.index.set_names(["season", "team_id", "regular"])
    t = off.join(dfn).reset_index()
    t["poss_g"] = t.poss / t.games
    t["ppp"] = t.pts / t.poss
    t["opp_ppp"] = t.opp_pts / t.opp_poss
    t["net_ppp"] = t.ppp - t.opp_ppp
    t["shots_poss"] = t.shots / t.poss
    return t


def team_possessions() -> pd.DataFrame:
    return _team_possessions(_mtime("pbp_possessions"))


def shots_situational() -> pd.DataFrame:
    """Shots with situation labels: type, score state for the shooting team, late & close, garbage time."""
    s = read("pbp_shots").copy()
    sched = read("game_schedule_all", ["slug", "home_team_id", "competition_type"])
    s = s.merge(sched, left_on="game_slug", right_on="slug", how="left")
    margin = s.pre_margin_home.where(s.team_id == s.home_team_id, -s.pre_margin_home)
    s["state"] = pd.cut(margin, [-99, -3.5, -0.5, 0.5, 3.5, 99],
                        labels=["Trailing 4+", "Trailing 1-3", "Tied", "Leading 1-3", "Leading 4+"])
    s["kind"] = s.shotType.map({"1_PT": "1-point", "2_PT": "2-point", "MU": "Man-up", "MU_2_PT": "Man-up 2-pt"})
    s["late_close"] = (s.period >= 4) & (margin.abs() <= 2)
    s["regular"] = s.competition_type.ne("post")
    return s
