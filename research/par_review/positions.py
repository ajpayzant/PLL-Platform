"""PAR review, part 2: does each position's PAR show up in team results at face value?

A. Accounting test (game level, 2021-26): regress team goal margin on the summed raw PAR of each position
   group. A coefficient of 1 means a point of PAR at that position is a point on the scoreboard; above 1 =
   under-credited, below 1 = over-credited.
B. Predictive test: each team's first-half PAR by position group vs its second-half margin (multiple regression),
   so positions whose PAR is mostly noise get small weights.
C. Replacement level: the shipped rule (20th percentile of the position's regulars) vs a starter-based rule
   (the player just outside the league's starting jobs at that position: 8 teams x starters per team).

    python research/par_review/positions.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from pll import ratings as R  # noqa: E402

pd.set_option("display.width", 200)
GROUPS = ["A", "M", "FO", "SSDM", "LSM", "D", "G"]


def ols(X: pd.DataFrame, y: pd.Series):
    Xc = np.column_stack([np.ones(len(X)), X.to_numpy(float)])
    b, *_ = np.linalg.lstsq(Xc, y.to_numpy(float), rcond=None)
    resid = y.to_numpy(float) - Xc @ b
    s2 = resid @ resid / (len(y) - Xc.shape[1])
    se = np.sqrt(np.diag(s2 * np.linalg.inv(Xc.T @ Xc)))
    return pd.DataFrame({"coef": b[1:], "se": se[1:]}, index=X.columns)


pg = R.player_games()
pg = pg[pg.season >= 2021].copy()
pg["par_raw"] = pg[R.GAME_COMPONENTS].sum(axis=1) + pg.finish          # actual finishing in-game
tg = pd.read_parquet(R.CUR / "team_game_stats_all.parquet")[["game_id", "team_id", "scores"]]
opp = tg.rename(columns={"team_id": "opp", "scores": "opp_scores"})
tg = tg.merge(opp, on="game_id").query("team_id != opp")
tg["margin"] = tg.scores - tg.opp_scores

# ---- A. accounting -----------------------------------------------------------------------------------
# team PAR by group minus the opponent's (so the regression is on the difference, like the margin)
by = pg.pivot_table(index=["game_id", "team_id"], columns="position", values="par_raw", aggfunc="sum").fillna(0)
by = by.reindex(columns=GROUPS, fill_value=0).reset_index()
o = by.rename(columns={"team_id": "opp", **{g: g + "_o" for g in GROUPS}})
d = tg.merge(by, on=["game_id", "team_id"]).merge(o, on=["game_id", "opp"])
X = pd.DataFrame({g: d[g] - d[g + "_o"] for g in GROUPS})
print("== A. Goal margin on PAR difference by position group (game level, 2021-26) ==")
print(f"games x2 = {len(d)};  1.0 = PAR at that position is worth its face value on the scoreboard")
print(ols(X, d.margin).round(2).to_string())
tot = X.sum(axis=1)
print(f"single PAR total: coef {ols(tot.to_frame('PAR'), d.margin).coef.iat[0]:.2f}, "
      f"corr {np.corrcoef(tot, d.margin)[0, 1]:.2f}")

# components instead of positions
comp = pg.groupby(["game_id", "team_id"])[R.GAME_COMPONENTS + ["finish"]].sum().reset_index()
oc = comp.rename(columns={"team_id": "opp", **{c: c + "_o" for c in R.GAME_COMPONENTS + ["finish"]}})
dc = tg.merge(comp, on=["game_id", "team_id"]).merge(oc, on=["game_id", "opp"])
Xc = pd.DataFrame({c: dc[c] - dc[c + "_o"] for c in R.GAME_COMPONENTS + ["finish"] if c != "c_goalie"})
Xc["c_goalie"] = dc["c_goalie"] - dc["c_goalie_o"]
print("\n== A2. Goal margin on PAR components (same games) ==")
print(ols(Xc, dc.margin).round(2).to_string())

# ---- B. predictive -----------------------------------------------------------------------------------
pg["date"] = pd.to_datetime(pg.game_date_utc)
order = pg.groupby(["season", "team_id", "game_id"]).date.first().reset_index().sort_values("date")
order["gno"] = order.groupby(["season", "team_id"]).cumcount()
n = order.groupby(["season", "team_id"]).gno.transform("max") + 1
order["half"] = np.where(order.gno < n // 2, 1, 2)
pgh = pg.merge(order[["season", "team_id", "game_id", "half"]], on=["season", "team_id", "game_id"])
first = pgh[pgh.half == 1]
r = R.ratings(first, ["season"], min_games=1)
gp = first.groupby(["season", "team_id", "player_id"]).game_id.nunique().rename("gp").reset_index()
tgames = first.groupby(["season", "team_id"]).game_id.nunique().rename("tg").reset_index()
gp = gp.merge(tgames, on=["season", "team_id"]).merge(r[["season", "player_id", "pos", "par_g"]],
                                                       on=["season", "player_id"])
gp["v"] = gp.par_g * gp.gp / gp.tg
Xb = gp.pivot_table(index=["season", "team_id"], columns="pos", values="v", aggfunc="sum").reindex(columns=GROUPS).fillna(0)
y2 = order[order.half == 2].merge(tg, on=["game_id", "team_id"]).groupby(["season", "team_id"]).margin.mean()
db = Xb.join(y2.rename("y"), how="inner")
print(f"\n== B. Second-half margin on first-half PAR by group ({len(db)} team-seasons; noisy, read the signs) ==")
print(ols(db[GROUPS], db.y).round(2).to_string())
print(f"single total: corr {np.corrcoef(db[GROUPS].sum(axis=1), db.y)[0, 1]:.2f}")

# ---- C. replacement level --------------------------------------------------------------------------
s = R.ratings(R.player_games(), ["season"])
s = s[(s.season >= 2021) & s.ranked]
starters = pg.groupby(["game_id", "team_id", "position"]).size().groupby("position").mean()
rows = []
for p_, d_ in s.groupby("pos"):
    for season, ds in d_.groupby("season"):
        jobs = int(round(starters.get(p_, 1) * 8))
        srt = ds.par_g.sort_values(ascending=False).to_numpy()
        repl_start = srt[jobs:jobs + 4].mean() if len(srt) > jobs else srt[-1]
        rows.append(dict(pos=p_, season=season, n=len(ds), jobs=jobs, repl_shipped=ds.replacement.iat[0],
                         repl_starter=repl_start, top=srt[0]))
rep = pd.DataFrame(rows).groupby("pos")[["n", "jobs", "repl_shipped", "repl_starter", "top"]].mean()
rep["top_above_shipped"] = rep.top - rep.repl_shipped
rep["top_above_starter"] = rep.top - rep.repl_starter
print("\n== C. Replacement level per game (season averages 2021-26) ==")
print(rep.round(2).to_string())
