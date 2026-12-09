"""Segment review part 2 of model v2 (walk-forward 2020-2026): the cuts research/segments.py did not cover.

    python research/segments2.py

Every segment is defined from information available BEFORE the game (except the "persistent players" table,
which is a hindsight list of who the model kept missing, and the "final career" star definition reused from
segments.py).
    A  by team (player's own team) and by opponent, A/M points + goals, D/LSM/SSDM GB, all stats bias
    B  team-level game bias: each team's projected vs actual scores / against / win rate
    C  home vs away, regular season vs playoffs, season, week of season
    D  career points before the game (cumulative), and points-per-game x history grid
    E  team change: first season with a new team, games 1-5 with a new team
    F  form: last-3-game points vs the player's own EWM (hot / cold streaks)
    G  game script: projected favourite / underdog, projected team total buckets
    H  projection-size calibration: bias by projected-mean decile, per stat
    I  line calibration: predicted vs actual P(X >= k) for several k per stat
    J  persistent misses: players with 20+ backtest games and the largest |bias| (points, goals, GB, saves, FO)
Writes research/results/seg2_*.csv and research/results/segments2.log (via tee).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as D  # noqa: E402
from segments import summ, COLS, KM  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BT = ROOT / "model" / "backtests"
OUT = ROOT / "research" / "results"
SHOW = ["n", "actual", "proj", "bias", "bias_pct", "mae", "skill", "line_brier", "pred_hit", "act_hit"]


def load():
    import os
    tag = os.environ.get("SEG_TAG")   # e.g. final_cal; default = the original v2 early+final runs
    if tag:
        B, G = pd.read_parquet(BT / f"v2_{tag}_players.parquet"), pd.read_parquet(BT / f"v2_{tag}_games.parquet")
    else:
        B = pd.concat([pd.read_parquet(BT / "v2_early_players.parquet"), pd.read_parquet(BT / "v2_final_players.parquet")])
        G = pd.concat([pd.read_parquet(BT / "v2_early_games.parquet"), pd.read_parquet(BT / "v2_final_games.parquet")])
    B["player_id"] = B.player_id.astype(str)
    P = D.player_rows().sort_values(["player_id", "date", "game_id"]).copy()
    P["player_id"] = P.player_id.astype(str)
    gp = P.groupby("player_id")
    P["career_gp"] = gp.cumcount()
    P["career_pts"] = gp.points.transform(lambda s: s.shift(1).fillna(0).cumsum())
    P["cpg"] = gp.points.transform(lambda s: s.shift(1).expanding().mean())
    P["last3"] = gp.points.transform(lambda s: s.shift(1).rolling(3, min_periods=3).mean())
    P["ewm10"] = gp.points.transform(lambda s: s.shift(1).ewm(halflife=10, min_periods=5).mean())
    # team change: player's previous game was for a different team (career, any gap)
    P["prev_team"] = gp.team_id.shift(1)
    P["new_team_flag"] = P.prev_team.notna() & (P.prev_team != P.team_id)
    P["stint"] = P.new_team_flag.astype(int).groupby(P.player_id).cumsum()
    P["stint_gp"] = P.groupby(["player_id", "stint"]).cumcount()
    P["moved"] = P.stint > 0
    # week of season (weekend ordinal within the season)
    wk = P[["season", "weekend"]].drop_duplicates().sort_values(["season", "weekend"])
    wk["wk_of_season"] = wk.groupby("season").cumcount() + 1
    P = P.merge(wk, on=["season", "weekend"])
    keep = ["game_id", "player_id", "full_name", "team_id", "opponent_team_id", "is_home", "is_post", "career_gp",
            "career_pts", "cpg", "last3", "ewm10", "moved", "stint", "stint_gp", "wk_of_season"]
    B = B.merge(P[keep].drop_duplicates(["game_id", "player_id"]), on=["game_id", "player_id"], how="left")
    # game script from the game-level predictions
    G["p_home"] = G.p_home.astype(float)
    side = pd.concat([
        G.assign(team_id=G.home, fav=G.p_home, team_proj=G.pred_h)[["game_id", "team_id", "fav", "team_proj"]],
        G.assign(team_id=G.away, fav=1 - G.p_home, team_proj=G.pred_a)[["game_id", "team_id", "fav", "team_proj"]]])
    B = B.merge(side, on=["game_id", "team_id"], how="left")
    return B, G, P


def tbl(B, stat, by, mask=None, min_n=0):
    d = B[B.stat == stat]
    if mask is not None:
        d = d[mask(d)]
    t = d.groupby(by, observed=True).apply(summ)[COLS]
    return t[t.n >= min_n]


def show(title, t, cols=SHOW, fname=None):
    print(f"\n-- {title}")
    print(t[cols].round(3).to_string())
    if fname:
        t.to_csv(OUT / f"seg2{_SUF}_{fname}.csv")


import os as _os
_SUF = f"_{_os.environ['SEG_TAG']}" if _os.environ.get("SEG_TAG") else ""
AM = lambda d: d.pos.isin(["A", "M"])
DEF = lambda d: d.pos.isin(["D", "LSM", "SSDM"])


def main():
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 200)
    B, G, P = load()
    print(f"backtest rows {len(B)}, games {len(G)}, seasons {sorted(B.season.unique())}")

    print("\n" + "#" * 30 + " A. BY TEAM (player's own team) and BY OPPONENT")
    show("A/M points by team", tbl(B, "points", "team_id", AM), fname="team_points")
    show("A/M goals by team", tbl(B, "goals", "team_id", AM), fname="team_goals")
    show("D/LSM/SSDM ground balls by team", tbl(B, "ground_balls", "team_id", DEF), fname="team_gb")
    show("G saves by team", tbl(B, "saves", "team_id"), fname="team_saves")
    show("A/M points by opponent", tbl(B, "points", "opponent_team_id", AM), fname="opp_points")
    show("G saves by opponent", tbl(B, "saves", "opponent_team_id"), fname="opp_saves")
    # team x season bias (A/M points), compact pivot
    d = B[(B.stat == "points") & AM(B)]
    pv = d.assign(err=d["mean"] - d.actual).pivot_table(index="team_id", columns="season", values="err", aggfunc="mean")
    print("\n-- A/M points bias by team x season (proj - actual, per player-game)")
    print(pv.round(2).to_string())
    pv.to_csv(OUT / f"seg2{_SUF}_team_season_points_bias.csv")

    print("\n" + "#" * 30 + " B. TEAM-LEVEL GAME BIAS")
    side = pd.concat([
        G.assign(team=G.home, proj=G.pred_h, act=G.act_h, proj_ag=G.pred_a, act_ag=G.act_a, p=G.p_home, win=G.home_win),
        G.assign(team=G.away, proj=G.pred_a, act=G.act_a, proj_ag=G.pred_h, act_ag=G.act_h, p=1 - G.p_home, win=1 - G.home_win)])
    tg = side.groupby("team").apply(lambda d: pd.Series(dict(
        n=len(d), proj_for=d.proj.mean(), act_for=d.act.mean(), bias_for=(d.proj - d.act).mean(),
        proj_ag=d.proj_ag.mean(), act_ag=d.act_ag.mean(), bias_ag=(d.proj_ag - d.act_ag).mean(),
        exp_win=d.p.mean(), act_win=d.win.mean(), win_gap=d.p.mean() - d.win.mean(),
        brier=np.mean((d.p - d.win) ** 2))))
    print(tg.round(3).to_string())
    tg.to_csv(OUT / f"seg2{_SUF}_team_games.csv")
    ts = side.groupby(["team", "season"]).apply(lambda d: pd.Series(dict(
        n=len(d), bias_for=(d.proj - d.act).mean(), bias_ag=(d.proj_ag - d.act_ag).mean(),
        exp_win=d.p.mean(), act_win=d.win.mean()))).reset_index()
    big = ts[(ts.n >= 6) & ((ts.exp_win - ts.act_win).abs() >= 0.2)].sort_values("season")
    print("\n-- team-seasons where expected win% missed actual by 20+ points (n >= 6)")
    print(big.round(3).to_string(index=False))
    ts.to_csv(OUT / f"seg2{_SUF}_team_season_games.csv", index=False)
    # favourite calibration
    side["pbin"] = pd.cut(side.p, [0, .35, .45, .5, .55, .65, 1])
    fc = side[side.p >= .5].groupby(pd.cut(side[side.p >= .5].p, [.5, .55, .6, .65, 1]), observed=True).agg(
        n=("win", "size"), pred=("p", "mean"), act=("win", "mean"))
    print("\n-- win-probability calibration (favourite side)")
    print(fc.round(3).to_string())

    print("\n" + "#" * 30 + " C. HOME/AWAY, REG/POST, SEASON, WEEK OF SEASON")
    for s, m in (("points", AM), ("goals", AM), ("ground_balls", DEF), ("saves", None), ("faceoffs_won", None)):
        show(f"{s} by home/away", tbl(B, s, "is_home", m))
    for s, m in (("points", AM), ("saves", None), ("faceoffs_won", None)):
        show(f"{s} regular (False) vs playoffs (True)", tbl(B, s, "is_post", m), fname=f"post_{s}")
    for s, m in (("points", AM), ("goals", AM), ("shots", AM), ("ground_balls", DEF), ("saves", None), ("faceoffs_won", None)):
        show(f"{s} by season", tbl(B, s, "season", m), fname=f"season_{s}")
    wkb = lambda d: pd.cut(d.wk_of_season, [0, 1, 2, 4, 7, 20], labels=["wk1", "wk2", "wk3-4", "wk5-7", "wk8+"])
    for s, m in (("points", AM), ("goals", AM), ("ground_balls", DEF), ("saves", None)):
        d = B[(B.stat == s)]
        d = d[m(d)] if m else d
        show(f"{s} by week of season", d.groupby(wkb(d), observed=True).apply(summ)[COLS], fname=f"week_{s}")

    print("\n" + "#" * 30 + " D. CAREER POINTS BEFORE THE GAME (A/M)")
    cpb = lambda d: pd.cut(d.career_pts, [-1, 0, 10, 30, 60, 100, 160, 250, 9999],
                           labels=["0", "1-10", "11-30", "31-60", "61-100", "101-160", "161-250", "250+"])
    for s in ("points", "goals", "assists", "shots"):
        d = B[(B.stat == s) & AM(B)]
        show(f"{s} by career points before game", d.groupby(cpb(d), observed=True).apply(summ)[COLS], fname=f"cpts_{s}")
    # ppg x history grid of bias %
    d = B[(B.stat == "points") & AM(B) & (B.career_gp > 0)].copy()
    d["ppg"] = pd.cut(d.cpg, [-.01, 1, 2, 2.75, 3.5, 99], labels=["<1", "1-2", "2-2.75", "2.75-3.5", "3.5+"])
    d["hist"] = pd.cut(d.career_gp, [0, 4, 14, 29, 59, 999], labels=["1-4", "5-14", "15-29", "30-59", "60+"])
    gb = d.groupby(["ppg", "hist"], observed=True)
    grid = gb.apply(lambda x: (x["mean"] - x.actual).mean() / max(x.actual.mean(), 1e-9) * 100).unstack()
    cnt = gb.size().unstack()
    print("\n-- A/M points bias % by prior pts/g (rows) x career games (cols); counts below")
    print(grid.round(1).to_string())
    print(cnt.to_string())
    grid.to_csv(OUT / f"seg2{_SUF}_ppg_x_hist_bias_pct.csv")

    print("\n" + "#" * 30 + " E. TEAM CHANGES")
    d = B[AM(B) & (B.career_gp > 0)]
    lab = lambda x: np.where(~x.moved, "never moved", np.where(x.stint_gp < 5, "new team g1-5",
                                                              np.where(x.stint_gp < 15, "new team g6-15", "new team g16+")))
    for s in ("points", "goals", "shots"):
        dd = d[d.stat == s]
        show(f"A/M {s} by team-change status", dd.groupby(lab(dd)).apply(summ)[COLS], fname=f"move_{s}")
    dd = B[(B.stat == "ground_balls") & DEF(B) & (B.career_gp > 0)]
    show("D/LSM/SSDM GB by team-change status", dd.groupby(lab(dd)).apply(summ)[COLS])

    print("\n" + "#" * 30 + " F. FORM: last-3 points vs own EWM (A/M, 10+ career games)")
    d = B[AM(B) & (B.career_gp >= 10)].copy()
    d["form"] = pd.cut(d.last3 - d.ewm10, [-99, -1.5, -.5, .5, 1.5, 99], labels=["cold <-1.5", "-1.5..-.5", "normal", ".5..1.5", "hot >1.5"])
    for s in ("points", "goals", "shots"):
        show(f"{s} by recent form", d[d.stat == s].groupby("form", observed=True).apply(summ)[COLS], fname=f"form_{s}")

    print("\n" + "#" * 30 + " G. GAME SCRIPT")
    fb = lambda d: pd.cut(d.fav, [0, .4, .47, .53, .6, 1], labels=["big dog <40%", "dog 40-47", "pickem", "fav 53-60", "big fav >60%"])
    for s, m in (("points", AM), ("goals", AM), ("ground_balls", DEF), ("saves", None), ("faceoffs_won", None)):
        dd = B[B.stat == s]
        dd = dd[m(dd)] if m else dd
        show(f"{s} by team win prob", dd.groupby(fb(dd), observed=True).apply(summ)[COLS], fname=f"script_{s}")
    dd = B[(B.stat == "points") & AM(B)]
    show("A/M points by projected team scores", dd.groupby(pd.qcut(dd.team_proj, 5), observed=True).apply(summ)[COLS])

    print("\n" + "#" * 30 + " H. PROJECTION-SIZE CALIBRATION (bias by projected-mean quintile/decile)")
    for s in ("goals", "assists", "points", "shots", "shots_on_goal", "ground_balls", "caused_turnovers",
              "turnovers", "two_point_goals", "saves", "faceoffs_won"):
        dd = B[(B.stat == s)]
        if s in ("goals", "assists", "points", "shots", "shots_on_goal", "two_point_goals"):
            dd = dd[AM(dd)]
        q = 10 if len(dd) > 5000 else 5
        try:
            bins = pd.qcut(dd["mean"], q, duplicates="drop")
        except ValueError:
            continue
        show(f"{s}: by projected mean", dd.groupby(bins, observed=True).apply(summ)[COLS],
             cols=["n", "actual", "proj", "bias", "bias_pct", "pred_hit", "act_hit"], fname=f"calib_{s}")

    print("\n" + "#" * 30 + " I. LINE CALIBRATION: predicted vs actual P(X >= k)")
    rows = []
    for s, ks, m in (("points", (1, 2, 3, 4, 5, 6), AM), ("goals", (1, 2, 3, 4), AM), ("assists", (1, 2, 3), AM),
                     ("shots", (3, 5, 7, 9), AM), ("shots_on_goal", (2, 3, 4, 5), AM), ("ground_balls", (1, 2, 3, 4), DEF),
                     ("caused_turnovers", (1, 2), DEF), ("saves", (8, 10, 12, 14, 16, 18), None),
                     ("faceoffs_won", (8, 10, 12, 14, 16, 18), None), ("two_point_goals", (1,), AM)):
        dd = B[B.stat == s]
        dd = dd[m(dd)] if m else dd
        if s == "faceoffs_won":
            dd = dd[dd.pos == "FO"]
        for k in ks:
            rows.append(dict(stat=s, k=k, n=len(dd), pred=dd[f"ge{k}"].mean(), actual=(dd.actual >= k).mean()))
    L = pd.DataFrame(rows)
    L["gap_pts"] = (L.pred - L.actual) * 100
    print(L.round(3).to_string(index=False))
    L.to_csv(OUT / f"seg2{_SUF}_line_calibration.csv", index=False)

    print("\n" + "#" * 30 + " J. PERSISTENT MISSES (hindsight; 20+ backtest games)")
    for s, m, mn in (("points", AM, 20), ("goals", AM, 20), ("ground_balls", DEF, 20), ("saves", None, 15), ("faceoffs_won", None, 15)):
        dd = B[B.stat == s]
        dd = dd[m(dd)] if m else dd
        if s == "faceoffs_won":
            dd = dd[dd.pos == "FO"]
        t = dd.groupby(["player_id", "full_name"]).apply(summ)[COLS]
        t = t[t.n >= mn]
        # t-stat of bias: is it beyond noise?
        sd = dd.assign(e=dd["mean"] - dd.actual).groupby(["player_id", "full_name"]).e.std().reindex(t.index)
        t["t"] = t.bias / (sd / np.sqrt(t.n))
        print(f"\n-- {s}: share of players with |t| > 2: {np.mean(t.t.abs() > 2):.2f} (noise alone ~0.05), n players {len(t)}")
        print("   most UNDER-projected")
        print(t.sort_values("t").head(10)[["n", "actual", "proj", "bias", "bias_pct", "t"]].round(2).to_string())
        print("   most OVER-projected")
        print(t.sort_values("t").tail(10)[["n", "actual", "proj", "bias", "bias_pct", "t"]].round(2).to_string())
        t.to_csv(OUT / f"seg2{_SUF}_players_{s}.csv")


if __name__ == "__main__":
    main()
