"""Saved projections and how they did (replaces the old Google Sheets snapshots).

The refresh workflow calls `snapshot()` for every upcoming game in the window; the latest snapshot
before a game starts is the one graded. `grade()` joins finished games' box scores. Both files live
under data/history/ and travel in the data release, so the History page needs no credentials.

    data/history/games.parquet     one row per (game, snapshot): teams, projected scores/total/win prob
    data/history/players.parquet   one row per (game, snapshot, player, stat): mean, P(X>=k) k=1..6, line
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd

from pll import fits
from pll import live as L
from pll import model as M
from pll import pricing as PR

ROOT = Path(__file__).resolve().parents[1]
HIST = ROOT / "data" / "history"
GAMES, PLAYERS = HIST / "games.parquet", HIST / "players.parquet"
STATS = ["points", "goals", "assists", "shots", "shots_on_goal", "two_point_goals", "ground_balls",
         "caused_turnovers", "saves", "faceoffs_won"]
KMAX = 6


def _append(path: Path, new: pd.DataFrame) -> None:
    HIST.mkdir(parents=True, exist_ok=True)
    if path.exists():
        new = pd.concat([pd.read_parquet(path), new], ignore_index=True)
    new.to_parquet(path, index=False)


def snapshot(days: int = 8, n_sims: int = 10000, today: dt.date | None = None) -> int:
    """Project every unplayed game in the next `days` days with its current default/override lineup."""
    up = L.upcoming(days, today)
    if up.empty:
        print("history: no upcoming games")
        return 0
    taken = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%MZ")
    data = M.load_data()
    fits.clear()
    gr, pr = [], []
    for g in up.itertuples():
        m = fits.get(g.date, data, n_sims)     # fits and saves the date once (the app loads the saved fit)
        h = L.lineup(m, g.game_id, g.home_team_id, g.date)
        a = L.lineup(m, g.game_id, g.away_team_id, g.date)
        gp = L.project(m, h, a, g.date, playoff=g.competition_type == "post")
        gr.append(dict(game_id=g.game_id, taken_at=taken, date=g.date, start=g.start, home=g.home_team_id,
                       away=g.away_team_id, proj_home=gp.home_scores, proj_away=gp.away_scores, proj_total=gp.total,
                       p_home=gp.home_win_prob, home_source=h.source, away_source=a.source))
        nm = L.names(m)
        for p in gp.players:
            for s in STATS:
                d = p.dist.get(s)
                if d is None:
                    continue
                lad = PR.ladder(d, KMAX)
                r = dict(game_id=g.game_id, taken_at=taken, player_id=p.player_id, name=nm.get(p.player_id, p.name),
                         team_id=p.team_id, pos=p.pos, stat=s, mean=float(p.mean[s]),
                         line=PR.balanced_line(PR.ladder(d, PR.ladder_len(d))))
                r.update({f"ge{k}": lad[k - 1] for k in range(1, KMAX + 1)})
                pr.append(r)
    _append(GAMES, pd.DataFrame(gr))
    _append(PLAYERS, pd.DataFrame(pr))
    print(f"history: saved {len(gr)} games, {len(pr)} player-stat rows ({taken})")
    return len(gr)


def latest_pregame() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Last snapshot taken before each game started."""
    if not GAMES.exists():
        return pd.DataFrame(), pd.DataFrame()
    g = pd.read_parquet(GAMES)
    g = g[pd.to_datetime(g.taken_at, utc=True) < pd.to_datetime(g.start, utc=True)]
    g = g.sort_values("taken_at").groupby("game_id").tail(1)
    p = pd.read_parquet(PLAYERS).merge(g[["game_id", "taken_at"]], on=["game_id", "taken_at"])
    return g, p


def graded() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pre-game snapshots joined to final results (games) and box scores (players)."""
    g, p = latest_pregame()
    if g.empty:
        return g, p
    s = L.schedule()
    s = s[s.final][["game_id", "home_score", "away_score"]]
    g = g.merge(s, on="game_id")
    g["home_win"] = (g.home_score > g.away_score).astype(int)
    g["total"] = g.home_score + g.away_score
    _, _, P = M.load_data()
    box = P[["game_id", "player_id"] + STATS].melt(["game_id", "player_id"], var_name="stat", value_name="actual")
    p = p.merge(box.dropna(), on=["game_id", "player_id", "stat"])
    p["over"] = (p.actual > p.line).astype(int)
    p["p_over"] = [r[f"ge{int(np.floor(r.line)) + 1}"] if np.floor(r.line) + 1 <= KMAX else np.nan
                   for r in p.itertuples()]
    return g, p
