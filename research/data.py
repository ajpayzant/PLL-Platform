"""Shared data layer for the model research.

Everything here is leak-free by construction: every feature attached to a game row is computed only from
games played strictly before that game's date (shift(1) after sorting by date; same-day games never see
each other). The walk-forward scripts additionally refit any fitted model on games before each test weekend.

Tables
    games()     one row per game: ids, date, season, comp type, weekend id, home/away, final scores/goals
    team_rows() one row per team-game (both sides) with box stats + opponent box stats
    player_rows() one row per player-game with box stats, team/opponent result, position group
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data" / "curated_data" / "all_requested_seasons"
OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)

# Each team's home market for the city-based era (2024+). Games in that city are a "true home" game.
HOME_CITY = {"ARC": ["Salt Lake City"], "ATL": ["Long Island", "Albany", "New York", "Harrison", "New Jersey"],
             "CAN": ["Boston", "Rhode Island"], "CHA": ["Charlotte"], "OUT": ["Denver"],
             "RED": ["San Diego"], "WAT": ["Philadelphia"], "WHP": ["Baltimore"]}

POS_GROUP = {"A": "A", "M": "M", "SSDM": "SSDM", "LSM": "LSM", "D": "D", "G": "G", "FO": "FO"}


def _num(s):
    return pd.to_numeric(s, errors="coerce")


@lru_cache(maxsize=1)
def games() -> pd.DataFrame:
    m = pd.read_parquet(D / "game_manifest_all.parquet")
    t = pd.read_parquet(D / "team_game_stats_all.parquet")
    h = t[t.is_home == 1].set_index("game_id")
    a = t[t.is_home == 0].set_index("game_id")
    g = m[["game_id", "season", "competition_type", "game_date_utc", "start_time_utc", "location",
           "home_team_id", "away_team_id"]].copy()
    g["date"] = pd.to_datetime(g.game_date_utc)
    g["start"] = pd.to_datetime(g.start_time_utc, utc=True, errors="coerce")
    for side, src in (("h", h), ("a", a)):
        for c in ["scores", "goals", "two_point_goals", "shots", "shots_on_goal", "faceoffs_won", "faceoffs",
                  "saves", "ground_balls", "turnovers", "caused_turnovers", "times_man_up", "power_play_goals",
                  "two_point_shots", "assists", "total_possessions", "time_in_possession", "clears", "clear_attempts"]:
            g[f"{side}_{c}"] = _num(g.game_id.map(src[c])) if c in src else np.nan
    g = g.dropna(subset=["h_scores", "a_scores"]).sort_values(["date", "start", "game_id"]).reset_index(drop=True)
    g["home_win"] = (g.h_scores > g.a_scores).astype(int)
    g["total"] = g.h_scores + g.a_scores
    g["margin"] = g.h_scores - g.a_scores
    g["is_post"] = (g.competition_type == "post").astype(int)
    loc = g.location.fillna("")
    g["true_home"] = [int(any(c in l for c in HOME_CITY.get(ht, []))) if s >= 2024 else 0
                      for l, ht, s in zip(loc, g.home_team_id, g.season)]
    g["true_away"] = [int(any(c in l for c in HOME_CITY.get(at, []))) if s >= 2024 else 0
                      for l, at, s in zip(loc, g.away_team_id, g.season)]
    g["altitude"] = loc.str.contains("Denver|Salt Lake").astype(int)
    # weekend id: games within 3 days of the first game of the group
    wk, cur, start = [], -1, None
    for d in g.date:
        if start is None or (d - start).days > 3:
            cur, start = cur + 1, d
        wk.append(cur)
    g["weekend"] = wk
    # game index within season for each team (for rest / games-played)
    return g


@lru_cache(maxsize=1)
def team_rows() -> pd.DataFrame:
    g = games()
    rows = []
    for side, opp in (("h", "a"), ("a", "h")):
        r = pd.DataFrame({"game_id": g.game_id, "season": g.season, "date": g.date, "weekend": g.weekend,
                          "is_post": g.is_post, "is_home": int(side == "h"),
                          "team_id": g[f"{'home' if side == 'h' else 'away'}_team_id"],
                          "opp_id": g[f"{'away' if side == 'h' else 'home'}_team_id"]})
        for c in [c[2:] for c in g.columns if c.startswith("h_")]:
            r[c] = g[f"{side}_{c}"].to_numpy()
            r[f"opp_{c}"] = g[f"{opp}_{c}"].to_numpy()
        rows.append(r)
    t = pd.concat(rows, ignore_index=True).sort_values(["date", "game_id", "is_home"]).reset_index(drop=True)
    t["win"] = (t.scores > t.opp_scores).astype(int)
    return t


@lru_cache(maxsize=1)
def player_rows() -> pd.DataFrame:
    p = pd.read_parquet(D / "player_game_stats_all.parquet")
    g = games()[["game_id", "date", "weekend", "is_post", "h_scores", "a_scores", "h_goals", "a_goals",
                 "home_team_id"]]
    p = p.merge(g, on="game_id", how="inner")
    p["player_id"] = p.player_id.astype(str)
    p["pos"] = p.position.map(POS_GROUP).fillna("M")
    home = p.team_id == p.home_team_id
    p["team_goals"] = np.where(home, p.h_goals, p.a_goals)
    p["team_scores"] = np.where(home, p.h_scores, p.a_scores)
    p["opp_goals"] = np.where(home, p.a_goals, p.h_goals)
    for c in ["goals", "assists", "points", "shots", "shots_on_goal", "two_point_goals", "one_point_goals",
              "two_point_shots", "ground_balls", "saves", "faceoffs_won", "faceoffs", "turnovers",
              "caused_turnovers", "goals_against", "touches", "assist_opportunities"]:
        p[c] = _num(p[c])
    p = p.sort_values(["date", "game_id", "player_id"]).reset_index(drop=True)
    return p


def weekend_splits(test_seasons, min_train_season=2019):
    """Yield (weekend_id, train_mask_fn) for each test weekend in order."""
    g = games()
    for w in sorted(g[g.season.isin(test_seasons)].weekend.unique()):
        yield w, g[g.weekend == w].date.min()
