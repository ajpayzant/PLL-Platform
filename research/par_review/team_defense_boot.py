"""Bootstrap the team-defence share (W 0.5) vs shipped: how often it predicts game margins better."""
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
from par_review.team_defense import with_def, _orig  # noqa: E402

tg = pd.read_parquet(R.CUR / "team_game_stats_all.parquet")[["game_id", "team_id", "scores"]]


def frame(fn):
    R.player_games = fn
    pg = RE.build(R.player_games())
    T = pg.groupby(["game_id", "team_id"]).agg(is_home=("is_home", "first"), date=("date", "first"),
                                               season=("season", "first"), par=("PAR", "sum")).reset_index()
    T = T.merge(tg, on=["game_id", "team_id"])
    h, a = T[T.is_home == 1].set_index("game_id"), T[T.is_home == 0].set_index("game_id")
    G = h.join(a, lsuffix="_h", rsuffix="_a", how="inner")
    first = G.groupby("season_h").date_h.transform("min")
    G = G[(G.season_h >= 2021) & (G.date_h > first + pd.Timedelta(days=6))]
    return pd.DataFrame({"x": G.par_h - G.par_a, "y": G.scores_h - G.scores_a, "s": G.season_h})


a, b = frame(_orig), frame(with_def(0.5))
R.player_games = _orig
rng = np.random.default_rng(3)
d = []
for _ in range(2000):
    i = rng.integers(0, len(a), len(a))
    d.append(np.corrcoef(b.x.to_numpy()[i], b.y.to_numpy()[i])[0, 1] - np.corrcoef(a.x.to_numpy()[i], a.y.to_numpy()[i])[0, 1])
d = np.array(d)
print(f"gain {d.mean():+.3f} [90%: {np.percentile(d, 5):+.3f}, {np.percentile(d, 95):+.3f}], better in {(d > 0).mean():.0%}")
print(pd.DataFrame({"shipped": a.groupby("s").apply(lambda g: np.corrcoef(g.x, g.y)[0, 1]),
                    "team_def": b.groupby("s").apply(lambda g: np.corrcoef(g.x, g.y)[0, 1])}).round(3).to_string())
