"""PAR review, part 11: does PAR price absences right, position by position?

For every game, each team's "missing PAR" = sum of season PAR/g (shrunk, above replacement) of its regulars
(players with 4+ games that season for the team) who did NOT play. Regress the game margin on own missing PAR
minus opponent missing PAR, by position group, with team-season fixed effects (within-team comparison).
Coefficient 1 = losing a point of PAR costs a point of margin; above 1 = PAR under-rates the position.
Season PAR includes the game itself, a small leak that cannot favour absent players.

    python research/par_review/absences.py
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
s = R.ratings(pg, ["season"])
B = pd.read_parquet(R.CUR / "player_game_stats_all.parquet")
B = B[B.season >= 2021]
reg = B.groupby(["season", "team_id", "player_id"]).game_id.nunique().rename("gp").reset_index()
reg = reg[reg.gp >= 4].merge(s[["season", "player_id", "pos", "par_rep"]], on=["season", "player_id"])
games = B.groupby(["season", "team_id", "game_id"]).size().reset_index()[["season", "team_id", "game_id"]]
played = set(zip(B.game_id, B.player_id))
x = games.merge(reg, on=["season", "team_id"])
x = x[[(g, p) not in played for g, p in zip(x.game_id, x.player_id)]]
miss = x.pivot_table(index=["game_id", "team_id"], columns="pos", values="par_rep", aggfunc="sum").reindex(
    columns=GROUPS).fillna(0)
cnt = x.groupby("pos").size()
T = pd.read_parquet(R.CUR / "team_game_stats_all.parquet")[["season", "game_id", "team_id", "scores"]]
T = T[T.season >= 2021]
o = T[["game_id", "team_id", "scores"]].rename(columns={"team_id": "opp", "scores": "sa"})
T = T.merge(o, on="game_id").query("team_id != opp")
T["margin"] = T.scores - T.sa
T = T.join(miss, on=["game_id", "team_id"]).join(miss.add_suffix("_o"), on=["game_id", "opp"]).fillna(0)
X = pd.DataFrame({g: T[g] - T[g + "_o"] for g in GROUPS})
# team-season fixed effects for both sides (demean within team-season of the team, opponent effect as dummies)
fe = pd.get_dummies(T.season.astype(str) + T.team_id, drop_first=True).astype(float) - \
     pd.get_dummies(T.season.astype(str) + T.opp, drop_first=True).astype(float).reindex(
         columns=pd.get_dummies(T.season.astype(str) + T.team_id, drop_first=True).columns, fill_value=0)
M = np.column_stack([np.ones(len(T)), X.to_numpy(float), fe.to_numpy(float)])
b, *_ = np.linalg.lstsq(M, T.margin.to_numpy(float), rcond=None)
r = T.margin.to_numpy(float) - M @ b
cov = r @ r / (len(T) - M.shape[1]) * np.linalg.pinv(M.T @ M)
out = pd.DataFrame({"coef": b[1:1 + len(GROUPS)], "se": np.sqrt(np.diag(cov))[1:1 + len(GROUPS)]}, index=GROUPS)
out["player_games_missed"] = cnt.reindex(GROUPS).fillna(0).astype(int)
out["missing_PAR_per_absence"] = (x.groupby("pos").par_rep.mean()).reindex(GROUPS)
print("== Margin cost of missing regulars, per point of their PAR (team-season fixed effects, 2021-26) ==")
print("coef 1 = PAR priced right; >1 under-rated; <1 over-rated. Wide se = few absences.")
print(out.round(2).to_string())
tot = X.sum(axis=1)
M2 = np.column_stack([np.ones(len(T)), tot.to_numpy(float), fe.to_numpy(float)])
b2, *_ = np.linalg.lstsq(M2, T.margin.to_numpy(float), rcond=None)
r2 = T.margin.to_numpy(float) - M2 @ b2
se2 = np.sqrt(r2 @ r2 / (len(T) - M2.shape[1]) * np.linalg.pinv(M2.T @ M2)[1, 1])
print(f"\nall positions together: coef {b2[1]:.2f} (se {se2:.2f})")


# ---- robustness: count-based version (how many regulars missing, by position) and leave-one-season-out ----
xc = x.assign(one=1).pivot_table(index=["game_id", "team_id"], columns="pos", values="one", aggfunc="sum").reindex(
    columns=GROUPS).fillna(0)
Tc = T[["season", "game_id", "team_id", "opp", "margin"]].join(xc, on=["game_id", "team_id"]).join(
    xc.add_suffix("_o"), on=["game_id", "opp"]).fillna(0)
Xc = pd.DataFrame({g: Tc[g] - Tc[g + "_o"] for g in GROUPS})


def fit(Xm, y, fe_):
    Mm = np.column_stack([np.ones(len(y)), Xm.to_numpy(float), fe_.to_numpy(float)])
    bb, *_ = np.linalg.lstsq(Mm, y.to_numpy(float), rcond=None)
    rr = y.to_numpy(float) - Mm @ bb
    cv = rr @ rr / (len(y) - Mm.shape[1]) * np.linalg.pinv(Mm.T @ Mm)
    k = Xm.shape[1]
    return pd.DataFrame({"coef": bb[1:1 + k], "se": np.sqrt(np.diag(cv))[1:1 + k]}, index=Xm.columns)


print("\n== Goals of margin per missing regular (count, not PAR), team-season FE ==")
print(fit(Xc, Tc.margin, fe).round(2).to_string())
print("\n== PAR-based coefficient, leaving one season out ==")
loso = {}
for yr in sorted(T.season.unique()):
    m_ = T.season != yr
    loso[yr] = fit(X[m_], T.margin[m_], fe[m_].loc[:, fe[m_].abs().sum() > 0]).coef
print(pd.DataFrame(loso).round(1).to_string())
