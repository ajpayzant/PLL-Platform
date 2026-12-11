"""PAR review, part 12: a team-defence share for defensive players (SSDM, LSM, D).

Box scores show only GB / CT / penalties for defenders, so their main job (keeping the opponent from getting
shots) is invisible. Candidate component c_def: each team-game, the expected points the opponent did NOT get
relative to the league (league opp shots per game - opp shots this game) x league points per shot, net of the
opponent's caused-turnover credit already given, split equally among the team's SSDM / LSM / D who played,
times weight W. Scored with the usual out-of-sample tests and the absence test (count -> PAR consistency).

    python research/par_review/team_defense.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research"))
from pll import ratings as R  # noqa: E402
import ratings_eval as RE  # noqa: E402

_orig = R.player_games
DEF = ["SSDM", "LSM", "D"]


def with_def(W: float, groups=DEF):
    def f(P=None):
        d = _orig(P)
        sh = R._num(d.shots)
        g1, g2 = R._num(d.one_point_goals), R._num(d.two_point_goals)
        pts = g1 + 2 * g2
        tm = pd.DataFrame({"season": d.season, "game_id": d.game_id, "team_id": d.team_id, "sh": sh, "pts": pts}) \
            .groupby(["season", "game_id", "team_id"])[["sh", "pts"]].sum().reset_index()
        opp = tm.rename(columns={"team_id": "opp", "sh": "opp_sh", "pts": "opp_pts"})
        tm = tm.merge(opp, on=["season", "game_id"]).query("team_id != opp")
        lg_sh = tm.groupby("season").opp_sh.transform("mean")
        lg_pps = (tm.groupby("season").opp_pts.transform("sum") / tm.groupby("season").opp_sh.transform("sum"))
        tm["def_val"] = (lg_sh - tm.opp_sh) * lg_pps
        isdef = d.position.isin(groups)
        n = isdef.groupby([d.game_id, d.team_id]).transform("sum").replace(0, np.nan)
        val = d.set_index(["game_id", "team_id"]).index.map(tm.set_index(["game_id", "team_id"]).def_val)
        d["c_pen"] = d.c_pen + np.where(isdef, W * np.asarray(val, dtype=float) / n, 0.0)   # carried in c_pen slot
        d["c_pen"] = d.c_pen.fillna(0)
        d["par"] = d[R.GAME_COMPONENTS].sum(axis=1)
        return d
    return f


rows = []
for W in [0.0, 0.25, 0.5, 0.75]:
    R.player_games = with_def(W)
    pg = RE.build(R.player_games())
    gt = RE.game_test(pg).loc["PAR"]
    hs = RE.half_season(pg).loc["PAR (shipped, season-shrunk)"]
    s = R.ratings(R.player_games(), ["season"])
    b = s[(s.season == 2026) & s.ranked].sort_values("par_rep", ascending=False)
    t = b.head(25).pos.value_counts()
    mean_reg = s[(s.season >= 2021) & s.ranked].groupby("pos").par_rep.mean()
    rows.append(dict(W=W, game_corr=gt["corr"], winners=gt["winners"], half=hs["corr_with_2nd_half_margin"],
                     **{f"avg_{p}": mean_reg.get(p) for p in ["A", "M", "SSDM", "LSM", "D", "G"]},
                     **{f"t25_{p}": int(t.get(p, 0)) for p in R.POSITIONS}))
    if W == 0.5:
        top = b.head(25)[["name", "pos", "par_rep"]]
R.player_games = _orig
pd.set_option("display.width", 260)
print(pd.DataFrame(rows).round(3).to_string(index=False))
print("\nW=0.5 top 25 of 2026:")
print(top.round(2).to_string(index=False))
