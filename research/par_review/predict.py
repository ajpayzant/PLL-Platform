"""PAR review, part 3: which positions' pre-game ratings predict game margins, and by how much?

Walk-forward (research/ratings_eval.py's running ratings: each player's PAR from earlier games only, shrunk
with the shipped k). For each game, (home - away) summed running PAR by position group; regress the margin on
the groups. If PAR were perfectly scaled across positions every coefficient would be equal. Also: faceoff
double counting (wing ground balls off faceoffs credited to both the wing and the faceoff win).

    python research/par_review/predict.py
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
from par_review.positions import ols, GROUPS  # noqa: E402,F401

pg = R.player_games()
pg["date"] = pd.to_datetime(pg.game_date_utc)
k = R.shrinkage(pg)
pg["run"] = sum(RE.running(pg, c, k[c].to_dict()) for c in R.GAME_COMPONENTS)
tg = pd.read_parquet(R.CUR / "team_game_stats_all.parquet")[["game_id", "team_id", "scores"]]
T = pg.pivot_table(index=["game_id", "team_id"], columns="position", values="run", aggfunc="sum").reindex(
    columns=GROUPS).fillna(0).reset_index()
meta = pg.groupby(["game_id", "team_id"]).agg(is_home=("is_home", "first"), date=("date", "first"),
                                              season=("season", "first")).reset_index()
T = T.merge(meta, on=["game_id", "team_id"]).merge(tg, on=["game_id", "team_id"])
h, a = T[T.is_home == 1].set_index("game_id"), T[T.is_home == 0].set_index("game_id")
G = h.join(a, lsuffix="_h", rsuffix="_a", how="inner")
G["margin"] = G.scores_h - G.scores_a
first = G.groupby("season_h").date_h.transform("min")
G = G[(G.season_h >= 2020) & (G.date_h > first + pd.Timedelta(days=6))]
X = pd.DataFrame({g: G[f"{g}_h"] - G[f"{g}_a"] for g in GROUPS})
print(f"== Margin on pre-game PAR difference by position group ({len(G)} games, 2020-26) ==")
print("equal coefficients = PAR scaled right across positions")
res = ols(X, G.margin)
res["vs_all"] = res.coef / ols(X.sum(axis=1).to_frame("all"), G.margin).coef.iat[0]
print(res.round(2).to_string())
print(f"corr of plain PAR sum: {np.corrcoef(X.sum(axis=1), G.margin)[0, 1]:.3f}")
fit = (X * res.coef).sum(axis=1)
print(f"corr with fitted group weights (in-sample, optimistic): {np.corrcoef(fit, G.margin)[0, 1]:.3f}")

# leave-one-season-out: fit weights on other seasons, predict this one
pred = pd.Series(index=G.index, dtype=float)
for s in G.season_h.unique():
    tr, te = G.season_h != s, G.season_h == s
    b = ols(X[tr], G.margin[tr]).coef
    pred[te] = (X[te] * b).sum(axis=1)
print(f"corr with group weights, leave-one-season-out: {np.corrcoef(pred, G.margin)[0, 1]:.3f}")

# ---- faceoff wing ground balls: credited twice? ----
f = pd.read_parquet(R.CUR / "pbp_faceoffs.parquet")
f = f.dropna(subset=["gb_player_id"])
own = (f.gb_player_id == f.winner_player_id).mean()
print(f"\nFaceoff ground balls picked up by the faceoff man himself: {own:.2f}; by a teammate/wing: {1 - own:.2f}")
print("Those wing ground balls count toward the faceoff WIN (credited to the FO man) and are also credited to the"
      " wing as a ground ball.")
