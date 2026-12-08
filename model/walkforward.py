"""Walk-forward backtest of the full engine path (ProjectionEngine.project), the one the app uses.

    python model/walkforward.py --tag baseline                 # 2025 + 2026 regular season
    python model/walkforward.py --tag x --seasons 2026 --sims 3000

For every game week of the test seasons a fresh engine is fitted on games played BEFORE that week
(regular season, from FIRST_TRAIN on), then each game of the week is projected with exactly the
players who dressed (from the box score) active and everyone else inactive. Outputs, per game:
win probability, projected scores / goals / 2-pointers per team, and per player the projected mean
and P(X >= k) for the prop stats. Scored against the actual result and against two naive baselines:
a coin flip / league-average total for games, and each player's own exponentially weighted average
(half-life 8 games, all prior games) for player stats.

Writes model/backtests/<tag>_games.parquet, <tag>_players.parquet and prints a summary.
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)

import importlib, os
E = importlib.import_module(os.environ.get("PLL_ENGINE", "engine"))

OUT = HERE / "backtests"
FIRST_TRAIN = 2022
PROP_STATS = {"goals": "goals", "assists": "assists", "points": "points", "shots": "shots",
              "shots_on_goal": "shots_on_goal", "two_pt_goals": "two_point_goals",
              "ground_balls": "ground_balls", "saves": "saves", "faceoff_wins": "faceoffs_won"}
KMAX = 25


def fitted_engine(base: E.ProjectionEngine, tg_train: pd.DataFrame, pg_train: pd.DataFrame,
                  td: pd.DataFrame) -> E.ProjectionEngine:
    eng = E.ProjectionEngine.__new__(E.ProjectionEngine)
    eng.__dict__.update({k: v for k, v in base.__dict__.items()})
    eng.team_games, eng.player_games = tg_train.copy(), pg_train.copy()
    eng.team_defense = td
    eng.schedule = pd.DataFrame()
    eng._loaded, eng._fitted = True, False
    eng.fit()
    return eng


def defense_mart_asof(tg_train: pd.DataFrame) -> pd.DataFrame:
    """Per-season goals allowed per game from the training games only (the engine's opponent-defence
    multiplier otherwise reads the full-season mart, which contains the game being projected)."""
    t = tg_train.copy()
    t["goals_allowed"] = pd.to_numeric(t.get("goals_against"), errors="coerce")
    g = t.groupby(["season", "team_id"]).agg(games=("game_id", "nunique"),
                                              goals_allowed=("goals_allowed", "sum")).reset_index()
    g["goals_allowed_per_game"] = g.goals_allowed / g.games
    return g


def ewm_baseline(pg: pd.DataFrame, col: str, hl: float = 8.0) -> pd.Series:
    """Each player's EWM of `col` over his previous games (all seasons), keyed by row index."""
    s = pg.sort_values(["season", "game_number"])
    v = pd.to_numeric(s[col], errors="coerce")
    out = v.groupby(s["player_id"]).transform(lambda x: x.shift(1).ewm(halflife=hl, min_periods=1).mean())
    return out.reindex(pg.index)


def run(seasons, n_sims, tag, limit_weeks=None):
    base = E.ProjectionEngine()
    base.load()
    base.simulator = E.GameSimulator(n_sims=n_sims, seed=42)
    tg_all = base.team_games[base.team_games.season >= FIRST_TRAIN].copy()
    pg_all = base.player_games[base.player_games.season >= FIRST_TRAIN].copy()
    tg_all["gd"] = pd.to_datetime(tg_all.game_date_utc, utc=True, errors="coerce")
    pg_all["gd"] = pd.to_datetime(pg_all.game_date_utc, utc=True, errors="coerce")
    for c in PROP_STATS.values():
        pg_all[f"ewm_{c}"] = ewm_baseline(pg_all, c)

    games, players = [], []
    t0 = time.time()
    for ssn in seasons:
        sg = tg_all[tg_all.season == ssn]
        weeks = sorted(sg.week.dropna().unique()) if sg.week.notna().all() else None
        # Group by calendar weekend (games within 3 days of the first game of the group).
        dates = sg.drop_duplicates("game_id").sort_values("gd")[["game_id", "gd"]]
        groups, cur, start = [], [], None
        for r in dates.itertuples():
            if start is None or (r.gd - start).days > 3:
                if cur:
                    groups.append(cur)
                cur, start = [], r.gd
            cur.append(r.game_id)
        if cur:
            groups.append(cur)
        if limit_weeks:
            groups = groups[:limit_weeks]
        for gi, gids in enumerate(groups):
            first = sg[sg.game_id.isin(gids)].gd.min()
            tr = tg_all[tg_all.gd < first]
            trp = pg_all[pg_all.gd < first]
            if tr.season.eq(ssn).sum() == 0 and ssn == seasons[0] and gi == 0:
                pass
            eng = fitted_engine(base, tr, trp, defense_mart_asof(tr))
            for gid in gids:
                gr = sg[sg.game_id == gid]
                if len(gr) != 2:
                    continue
                h = gr[gr.is_home == 1].iloc[0]
                a = gr[gr.is_home == 0].iloc[0]
                gp = pg_all[pg_all.game_id == gid]
                dressed = set(gp.player_id.astype(str))
                pr = eng.rating_builder._pr
                known = set(pr[pr.team_id.isin([h.team_id, a.team_id])].player_id.astype(str))
                active = {p: (p in dressed) for p in known}
                gdate = str(h.gd.date())
                try:
                    res = eng.project(str(h.team_id), str(a.team_id), game_date=gdate, active_players=active)
                except Exception as ex:  # record and move on
                    print("ERR", gid, repr(ex)[:200])
                    continue
                gs = res.game_sim
                games.append(dict(
                    season=ssn, game_id=gid, date=gdate, home=h.team_id, away=a.team_id,
                    p_home=gs.home_win_prob, p_home_sim=float(np.mean(gs.home_scores > gs.away_scores)),
                    ps_h=res.home_proj.proj_scores, ps_a=res.away_proj.proj_scores,
                    pg_h=res.home_proj.proj_goals, pg_a=res.away_proj.proj_goals,
                    p2_h=res.home_proj.proj_2pt_goals, p2_a=res.away_proj.proj_2pt_goals,
                    sim_tot_mean=float(np.mean(gs.home_scores + gs.away_scores)),
                    sim_mar_mean=float(np.mean(gs.home_scores - gs.away_scores)),
                    p_over_line=float(np.mean(gs.home_scores + gs.away_scores > (h.scores + a.scores))),
                    as_h=float(h.scores), as_a=float(a.scores), ag_h=float(h.goals), ag_a=float(a.goals),
                    a2_h=float(h.two_point_goals), a2_a=float(a.two_point_goals),
                    win=int(h.scores > a.scores),
                    pl_sum_pts_h=sum(p.proj_1pt_goals + 2 * p.proj_2pt_goals for p in res.home_players if p.active),
                    pl_sum_pts_a=sum(p.proj_1pt_goals + 2 * p.proj_2pt_goals for p in res.away_players if p.active),
                    pl_sum_g_h=sum(p.proj_goals for p in res.home_players if p.active),
                    pl_sum_2_h=sum(p.proj_2pt_goals for p in res.home_players if p.active),
                ))
                act = gp.set_index(gp.player_id.astype(str))
                for ps in res.home_player_sims + res.away_player_sims:
                    if ps.player_id not in act.index:
                        continue
                    row = act.loc[ps.player_id]
                    if isinstance(row, pd.DataFrame):
                        row = row.iloc[0]
                    for st, col in PROP_STATS.items():
                        d = ps.stat_distributions.get(st)
                        if d is None:
                            continue
                        d = np.asarray(d)
                        rec = dict(season=ssn, game_id=gid, player_id=ps.player_id, team=row.team_id,
                                   pos=row.position_norm, stat=st, mean=float(d.mean()),
                                   actual=float(pd.to_numeric(row[col], errors="coerce") or 0),
                                   ewm=float(row[f"ewm_{col}"]) if pd.notna(row[f"ewm_{col}"]) else np.nan)
                        cnt = np.bincount(np.clip(d.astype(int), 0, KMAX), minlength=KMAX + 1) / len(d)
                        ge = 1 - np.concatenate([[0], np.cumsum(cnt)[:-1]])
                        for k in range(1, KMAX + 1):
                            rec[f"ge{k}"] = float(ge[k])
                        players.append(rec)
            print(f"  {ssn} weekend {gi + 1}/{len(groups)}: {len(gids)} games  ({time.time() - t0:.0f}s)", flush=True)
    OUT.mkdir(exist_ok=True)
    G, P = pd.DataFrame(games), pd.DataFrame(players)
    G.to_parquet(OUT / f"{tag}_games.parquet", index=False)
    P.to_parquet(OUT / f"{tag}_players.parquet", index=False)
    summarize(G, P, tag)
    return G, P


def _ll(p, y):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def summarize(G: pd.DataFrame, P: pd.DataFrame, tag: str) -> pd.DataFrame:
    rows = []
    y = G.win.to_numpy()
    lg_total = (G.as_h + G.as_a).mean()
    rows.append(("game", "win prob Brier", np.mean((G.p_home - y) ** 2), 0.25))
    rows.append(("game", "win prob log loss", _ll(G.p_home.to_numpy(), y), np.log(2)))
    rows.append(("game", "total scores MAE", np.mean(np.abs(G.ps_h + G.ps_a - G.as_h - G.as_a)),
                 np.mean(np.abs(lg_total - G.as_h - G.as_a))))
    rows.append(("game", "total scores bias", np.mean(G.ps_h + G.ps_a - G.as_h - G.as_a), 0.0))
    rows.append(("game", "margin MAE", np.mean(np.abs(G.ps_h - G.ps_a - (G.as_h - G.as_a))),
                 np.mean(np.abs(G.as_h - G.as_a))))
    rows.append(("game", "team 2pt bias", np.mean(np.r_[G.p2_h - G.a2_h, G.p2_a - G.a2_a]), 0.0))
    rows.append(("game", "player goal-pts sum / team pts", np.mean(G.pl_sum_pts_h / G.ps_h), 1.0))
    for st, g in P.groupby("stat"):
        g = g[g["ewm"].notna()]
        if g.empty:
            continue
        rows.append((st, "MAE", np.mean(np.abs(g["mean"] - g.actual)), np.mean(np.abs(g["ewm"] - g.actual))))
        rows.append((st, "bias", np.mean(g["mean"] - g.actual), np.mean(g["ewm"] - g.actual)))
        # main-line Brier: line = nearest .5 to the model mean, k = ceil(line)
        k = np.clip(np.floor(g["mean"]).astype(int) + 1, 1, KMAX)
        pk = g.to_numpy()[np.arange(len(g)), [g.columns.get_loc(f"ge{x}") for x in k]].astype(float)
        hit = (g.actual.to_numpy() >= k).astype(float)
        rows.append((st, "main-line Brier", np.mean((pk - hit) ** 2), np.mean((hit.mean() - hit) ** 2)))
        rows.append((st, "main-line pred vs hit", pk.mean(), hit.mean()))
    S = pd.DataFrame(rows, columns=["stat", "metric", "model", "baseline"])
    print(f"\n== {tag}: {len(G)} games, {P.player_id.nunique() if len(P) else 0} players ==")
    print(S.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    S.to_csv(OUT / f"{tag}_summary.csv", index=False)
    return S


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="run")
    ap.add_argument("--seasons", default="2025,2026")
    ap.add_argument("--sims", type=int, default=3000)
    ap.add_argument("--limit-weeks", type=int, default=None)
    a = ap.parse_args()
    run([int(s) for s in a.seasons.split(",")], a.sims, a.tag, a.limit_weeks)
