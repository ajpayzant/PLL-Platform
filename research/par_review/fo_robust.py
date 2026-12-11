"""PAR review, part 8: is the lower faceoff weight an over-correction? Robustness checks.

1. Bootstrap (2,000 resamples of games): how often each faceoff weight gives the best pre-game PAR -> margin
   correlation, and the spread of the difference vs the shipped 0.5.
2. Season by season: which weight predicts margins best within each season.
3. Absence test: games where a team's main faceoff man (most faceoffs that season) sat out. Team FO% and
   margin with vs without him, against the same opponents' average (team-season fixed effect via
   within-team-season comparison). Implied goals per net faceoff win = margin drop / net-win drop.

    python research/par_review/fo_robust.py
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

WEIGHTS = [0.5, 0.35, 0.25, 0.15, 0.1]
tg = pd.read_parquet(R.CUR / "team_game_stats_all.parquet")[["game_id", "team_id", "scores"]]


def game_frame(w: float) -> pd.DataFrame:
    R.FO_W = w
    pg = RE.build(R.player_games())
    T = pg.groupby(["game_id", "team_id"]).agg(is_home=("is_home", "first"), date=("date", "first"),
                                               season=("season", "first"), par=("PAR", "sum")).reset_index()
    T = T.merge(tg, on=["game_id", "team_id"])
    h, a = T[T.is_home == 1].set_index("game_id"), T[T.is_home == 0].set_index("game_id")
    G = h.join(a, lsuffix="_h", rsuffix="_a", how="inner")
    first = G.groupby("season_h").date_h.transform("min")
    G = G[(G.season_h >= 2021) & (G.date_h > first + pd.Timedelta(days=6))]
    return pd.DataFrame({"x": G.par_h - G.par_a, "margin": G.scores_h - G.scores_a, "season": G.season_h})


frames = {w: game_frame(w) for w in WEIGHTS}
R.FO_W = 0.5
idx = frames[0.5].index
X = pd.DataFrame({w: frames[w].x.reindex(idx) for w in WEIGHTS})
y, season = frames[0.5].margin, frames[0.5].season

print(f"== 1. Bootstrap over {len(idx)} games ==")
rng = np.random.default_rng(7)
wins = {w: 0 for w in WEIGHTS}
diffs = {w: [] for w in WEIGHTS}
for _ in range(2000):
    s = rng.integers(0, len(idx), len(idx))
    c = {w: np.corrcoef(X[w].to_numpy()[s], y.to_numpy()[s])[0, 1] for w in WEIGHTS}
    wins[max(c, key=c.get)] += 1
    for w in WEIGHTS:
        diffs[w].append(c[w] - c[0.5])
print(" weight  corr   best-in-resamples  corr gain vs 0.5 [90% range]   P(better than 0.5)")
for w in WEIGHTS:
    d = np.array(diffs[w])
    print(f"  {w:<5} {np.corrcoef(X[w], y)[0, 1]:.3f}   {wins[w] / 20:5.1f}%            "
          f"{d.mean():+.3f} [{np.percentile(d, 5):+.3f}, {np.percentile(d, 95):+.3f}]       {(d > 0).mean():.0%}")

print("\n== 2. Season by season (corr of pre-game PAR difference with margin) ==")
print(pd.DataFrame({w: X[w].groupby(season).apply(lambda v: np.corrcoef(v, y[v.index])[0, 1]) for w in WEIGHTS}).round(3)
      .assign(games=season.value_counts().sort_index()).to_string())

# ---- 3. absence test ----
print("\n== 3. When the team's main faceoff man sat out ==")
pg = R.player_games()
T = pd.read_parquet(R.CUR / "team_game_stats_all.parquet")
T = T[["season", "game_id", "team_id", "scores", "faceoffs_won", "faceoffs_lost"]]
o = T[["game_id", "team_id", "scores"]].rename(columns={"team_id": "opp", "scores": "sa"})
T = T.merge(o, on="game_id").query("team_id != opp")
T["margin"] = T.scores - T.sa
T["fo_net"] = T.faceoffs_won - T.faceoffs_lost
fa = pg.assign(fa=R._num(pg.faceoffs_won) + R._num(pg.faceoffs_lost))
main = fa.groupby(["season", "team_id", "player_id"]).fa.sum().reset_index().sort_values("fa").groupby(
    ["season", "team_id"]).tail(1)
T = T.merge(main[["season", "team_id", "player_id"]], on=["season", "team_id"])
played = set(zip(pg.game_id, pg.player_id))
T["main_in"] = [(g, p) in played for g, p in zip(T.game_id, T.player_id)]
# only team-seasons with games both with and without him
grp = T.groupby(["season", "team_id"]).main_in
T = T[grp.transform("any") & ~grp.transform("all")]
# within team-season differences, weighted by games without him
rows = []
for (s_, t_), d in T.groupby(["season", "team_id"]):
    w_, wo = d[d.main_in], d[~d.main_in]
    rows.append(dict(n_out=len(wo), d_fonet=wo.fo_net.mean() - w_.fo_net.mean(),
                     d_margin=wo.margin.mean() - w_.margin.mean()))
r = pd.DataFrame(rows)
wts = r.n_out
d_fo, d_m = np.average(r.d_fonet, weights=wts), np.average(r.d_margin, weights=wts)
# bootstrap over team-seasons
bs = []
for _ in range(4000):
    s = rng.integers(0, len(r), len(r))
    rr = r.iloc[s]
    bs.append(np.average(rr.d_margin, weights=rr.n_out))
lo, hi = np.percentile(bs, [5, 95])
print(f"team-seasons with absences: {len(r)}, games without the main FO man: {int(wts.sum())}")
print(f"net faceoff wins per game change: {d_fo:+.1f};  margin change: {d_m:+.2f} goals [90% range {lo:+.2f}, {hi:+.2f}]")
for w in WEIGHTS:
    print(f"  FO_W {w:<4}: PAR predicts a margin change of {d_fo * w * 0.251:+.2f}")
