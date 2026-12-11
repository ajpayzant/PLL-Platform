"""PAR review, part 18: the performance (Analytics) version. Does a player's actual PAR account for the score?

Each team-game: sum of its players' actual per-game PAR minus the opponent's, against the goal margin.
A goal is the shooter's finishing above expectation AND the opposing goalie's goal allowed, so counting both
in full books it twice. Variants split the result of a shot on goal between shooter and goalie
(shooter keeps full credit for accuracy, i.e. getting it on target):
  share s   shooter gets s of the conversion-on-target result, goalie gets 1 - s of his goals saved
Tests: (A) game margin on the team PAR difference: slope (1.0 = face value) and correlation; per-position
slopes; (B) season: team PAR total difference vs season goal differential.

    python research/par_review/performance.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from pll import ratings as R  # noqa: E402

GROUPS = ["A", "M", "FO", "SSDM", "LSM", "D", "G"]
pg = R.player_games()
pg = pg[pg.season >= 2021].copy()
tg = pd.read_parquet(R.CUR / "team_game_stats_all.parquet")[["game_id", "team_id", "scores"]]
opp = tg.rename(columns={"team_id": "opp", "scores": "opp_scores"})
tg = tg.merge(opp, on="game_id").query("team_id != opp")
tg["margin"] = tg.scores - tg.opp_scores
season_of = pg.groupby("game_id").season.first()


def slope(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    return float(np.polyfit(x, y, 1)[0]), float(np.corrcoef(x, y)[0, 1])


def ols(X, y):
    Xc = np.column_stack([np.ones(len(X)), X.to_numpy(float)])
    return pd.Series(np.linalg.lstsq(Xc, y.to_numpy(float), rcond=None)[0][1:], index=X.columns)


rows, pos_rows = [], {}
for s in [1.0, 0.75, 0.5, 0.25]:
    v = pg[R.GAME_COMPONENTS].sum(axis=1) - pg.c_goalie * s + pg.finish_acc + s * pg.finish_conv
    d = pg.assign(v=v)
    by = d.groupby(["game_id", "team_id"]).v.sum().rename("t").reset_index()
    m = tg.merge(by, on=["game_id", "team_id"]).merge(by.rename(columns={"team_id": "opp", "t": "t_o"}),
                                                      on=["game_id", "opp"])
    b, r = slope(m.t - m.t_o, m.margin)
    m["season"] = m.game_id.map(season_of)
    ss = m.groupby(["season", "team_id"])[["t", "t_o", "margin"]].sum()
    bs, rs = slope(ss.t - ss.t_o, ss.margin)
    rows.append(dict(shooter_share=s, game_slope=b, game_corr=r, season_slope=bs, season_corr=rs))
    pv = d.pivot_table(index=["game_id", "team_id"], columns="position", values="v", aggfunc="sum")
    pv = pv.reindex(columns=GROUPS).fillna(0).reset_index()
    o = pv.rename(columns={"team_id": "opp", **{g: g + "_o" for g in GROUPS}})
    mm = tg.merge(pv, on=["game_id", "team_id"]).merge(o, on=["game_id", "opp"])
    pos_rows[s] = ols(pd.DataFrame({g: mm[g] - mm[g + "_o"] for g in GROUPS}), mm.margin)
print("== Team PAR difference vs actual margin (2021-26). slope 1.0 = PAR is worth its face value ==")
print(pd.DataFrame(rows).round(3).to_string(index=False))
print("\n== Per-position slopes (margin on each position group's PAR difference) ==")
print(pd.DataFrame(pos_rows).T.round(2).to_string())
