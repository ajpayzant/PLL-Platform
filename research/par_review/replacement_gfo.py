"""PAR review, part 19: a steadier replacement level for goalies and faceoff men (performance PAR).

Options per position (per-game value before replacement, par_g):
  season_p20   shipped: 20th percentile of that season's regulars (4+ games)   ~13 goalies / ~11 FO a season
  pooled_p20   20th percentile of regulars pooled over 2021-26 (one level, ~75 goalie-seasons)
  rolling_p20  20th percentile of regulars in this season and the two before
  average      games-weighted average of the season's regulars (PAR = above average)
Benchmarks for what a team really gets without its regular:
  fill-in      actual per-game value of whoever played when the team's main goalie / faceoff man (most games
               for the team that season, 4+ games) was out, pooled 2019-26 with a bootstrap interval
  margin cost  goal margin lost in those games (team-season fixed effects): the scoreboard cost of losing him,
               to be compared with the regular's PAR above replacement under each option
Also the same levels for the other positions, so the scale stays consistent.

    python research/par_review/replacement_gfo.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from pll import ratings as R  # noqa: E402

pd.set_option("display.width", 220)
rng = np.random.default_rng(7)
pg = R.player_games()
gv = R.game_values(pg)
s = R.ratings(pg, ["season"], min_games=R.MIN_GAMES_RANKED, performance=True)
regs = s[s.ranked]

# ---- 1. levels and stability -------------------------------------------------------------------------
rows = []
for p_, d in regs.groupby("pos"):
    d21 = d[d.season >= 2021]
    pooled = d21.par_g.quantile(R.REPLACEMENT_PCTL)
    for season, ds in d21.groupby("season"):
        roll = d[(d.season <= season) & (d.season >= season - 2)].par_g.quantile(R.REPLACEMENT_PCTL)
        boot = [ds.par_g.sample(len(ds), replace=True, random_state=int(rng.integers(1e9))).quantile(.2)
                for _ in range(300)]
        rows.append(dict(pos=p_, season=season, n=len(ds), season_p20=ds.par_g.quantile(.2), boot_sd=np.std(boot),
                         pooled_p20=pooled, rolling_p20=roll, average=np.average(ds.par_g, weights=ds.games)))
L = pd.DataFrame(rows)
print("== 1. Replacement level per game by option (2021-26) ==")
print(L[L.pos.isin(["G", "FO"])].round(2).to_string(index=False))
summ = L.groupby("pos").agg(n=("n", "mean"), season_p20=("season_p20", "mean"), season_sd=("season_p20", "std"),
                            within_season_sd=("boot_sd", "mean"), pooled_p20=("pooled_p20", "first"),
                            rolling_sd=("rolling_p20", "std"), average=("average", "mean"))
print("\nsummary (season_sd = swing between seasons; within_season_sd = sampling noise inside one season)")
print(summ.round(2).to_string())

# ---- 2. what teams actually get without the regular ----------------------------------------------------
B = gv[gv.season >= 2019]
tg = pd.read_parquet(R.CUR / "team_game_stats_all.parquet")[["game_id", "team_id", "scores"]]
o = tg.rename(columns={"team_id": "opp", "scores": "os"})
tg = tg.merge(o, on="game_id").query("team_id != opp")
tg["margin"] = tg.scores - tg.os
out = {}
for p_, key in (("G", "saves"), ("FO", "faceoffs_won")):
    d = B[B.position == p_]
    gp = d.groupby(["season", "team_id", "player_id"]).game_id.nunique().rename("gp").reset_index()
    main = gp.sort_values("gp").groupby(["season", "team_id"]).tail(1)
    main = main[main.gp >= 4]
    games = B.groupby(["season", "team_id", "game_id"]).size().reset_index()[["season", "team_id", "game_id"]]
    games = games.merge(main, on=["season", "team_id"])
    played = set(zip(d.game_id, d.player_id))
    games["missing"] = [(g, p) not in played for g, p in zip(games.game_id, games.player_id)]
    miss = games[games.missing]
    fill = d.merge(miss[["game_id", "team_id"]], on=["game_id", "team_id"])
    fill_g = fill.groupby(["game_id", "team_id"]).par.sum()           # all who played the role that game
    boot = [fill_g.sample(len(fill_g), replace=True, random_state=int(rng.integers(1e9))).mean() for _ in range(2000)]
    # margin cost with team-season fixed effects
    m = games.merge(tg, on=["game_id", "team_id"])
    m["dm"] = m.margin - m.groupby(["season", "team_id"]).margin.transform("mean")
    m["dx"] = m.missing - m.groupby(["season", "team_id"]).missing.transform("mean")
    b = (m.dx * m.dm).sum() / (m.dx ** 2).sum()
    bb = []
    for _ in range(2000):
        x = m.sample(len(m), replace=True, random_state=int(rng.integers(1e9)))
        bb.append((x.dx * x.dm).sum() / (x.dx ** 2).sum())
    # the regulars who were missing: their season par_g
    mp = miss.merge(s[["season", "player_id", "par_g"]], on=["season", "player_id"])
    out[p_] = dict(missing_games=len(miss), fillin_value=fill_g.mean(), fillin_lo=np.percentile(boot, 5),
                   fillin_hi=np.percentile(boot, 95), margin_cost=b, cost_lo=np.percentile(bb, 5),
                   cost_hi=np.percentile(bb, 95), missing_regular_par_g=mp.par_g.mean(),
                   implied_repl=mp.par_g.mean() + b)
print("\n== 2. Games without the team's main goalie / faceoff man (2019-26) ==")
print("fill-in value = what the replacements actually produced per game; implied_repl = missing regular's value "
      "minus the goals the team actually lost")
print(pd.DataFrame(out).T.round(2).to_string())
