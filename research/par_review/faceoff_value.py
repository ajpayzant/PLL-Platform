"""PAR review, part 4: what is a faceoff win worth on the scoreboard, net of team strength?

Each faceoff opens a "segment" that runs to the next faceoff (a goal always triggers one). From the home side:
    y = home goals-points minus away goals-points inside the segment, x = +1 home won / -1 away won.
Naive slope vs slope with team-season fixed effects (strong teams win faceoffs AND score more, which inflates
the naive number), excluding garbage time. Then the same thing rolled up to games, to reconcile with the
near-zero team-level relation between faceoff net and margin.

    python research/par_review/faceoff_value.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from pll import ratings as R  # noqa: E402

E = pd.read_parquet(R.CUR / "pbp_events_clean.parquet").sort_values(["game_slug", "event_index"]).reset_index(drop=True)
E["pts"] = np.where(E.eventType.eq("goal"), np.where(E.shotType.astype(str).str.contains("2"), 2, 1), 0)
E["seg"] = E.eventType.eq("faceoff").groupby(E.game_slug).cumsum()
fo = E[E.eventType.eq("faceoff")][["season", "game_slug", "seg", "teamId", "home_team", "away_team",
                                    "is_garbage_time", "pre_margin_home", "period"]]
g = E[E.pts > 0].groupby(["game_slug", "seg", "teamId"]).pts.sum().unstack(fill_value=0)
fo = fo.join(g, on=["game_slug", "seg"])
fo["y"] = [r[r.home_team] - r[r.away_team] if isinstance(r.home_team, str) and r.home_team in r and r.away_team in r
           else np.nan for _, r in fo.fillna({}).iterrows()]
fo["y"] = fo.y.fillna(0)
fo = fo[fo.teamId.isin(fo.home_team) | fo.teamId.isin(fo.away_team)]
fo["x"] = np.where(fo.teamId == fo.home_team, 1.0, -1.0)
fo["hts"] = fo.season.astype(str) + fo.home_team.astype(str)
fo["ats"] = fo.season.astype(str) + fo.away_team.astype(str)


def slope(d: pd.DataFrame, fe: bool) -> tuple[float, float]:
    X = [d.x.to_numpy()[:, None]]
    if fe:
        X += [pd.get_dummies(d.hts, drop_first=True).to_numpy(float),
              -pd.get_dummies(d.ats, drop_first=True).to_numpy(float)]
    X = np.column_stack([np.ones(len(d))] + X)
    b, *_ = np.linalg.lstsq(X, d.y.to_numpy(float), rcond=None)
    r = d.y.to_numpy(float) - X @ b
    se = np.sqrt(r @ r / (len(d) - X.shape[1]) * np.linalg.pinv(X.T @ X)[1, 1])
    return b[1], se


live = fo[~fo.is_garbage_time.astype(bool)]
print(f"faceoffs: {len(fo)} (non-garbage {len(live)})")
for lab, d, fe in [("naive, all", fo, False), ("naive, non-garbage", live, False),
                   ("team-season FE, non-garbage", live, True)]:
    b, se = slope(d, fe)
    print(f"  {lab:30s} net points per faceoff won (vs lost)/2 = {b:.3f} (se {se:.3f})")
print(f"PAR credits FO_W x V = {R.FO_W * R.possession_value().mean():.3f} per unit of (wins - losses)")

# game roll-up: margin vs pbp faceoff net, with the same FE
gm = fo.groupby(["game_slug", "hts", "ats"]).agg(margin=("y", "sum"), x=("x", "sum")).reset_index()
gm = gm.rename(columns={"margin": "y"})
for fe in (False, True):
    b, se = slope(gm, fe)
    print(f"game level{' + team-season FE' if fe else ''}: margin per unit faceoff net = {b:.3f} (se {se:.3f})  n={len(gm)}")
