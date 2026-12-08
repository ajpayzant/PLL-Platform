"""Segment review of model v2 projections, walk-forward 2020-2026 (backtest_v2 'early' + 'final').

    python research/segments.py

Segments (all defined from information available BEFORE the game):
    position        A, M, SSDM, LSM, D, FO, G
    tier            prior career points/game (A/M, 15+ prior games): <1, 1-2, 2-2.75, 2.75-3.5, 3.5+
    history         career games before this one: 0, 1-4, 5-14, 15-29, 30-59, 60+
    prior PLL path  'returning' (played last season), 'gap' (played before, not last season),
                    'debut season' (first PLL season)
    stars           players who finished their careers (to date) at >= 2.75 career pts/g with 30+ games;
                    projection accuracy in career games 1-10, 11-25, 26-50, 51+
Outputs research/results/segments_*.csv and prints the tables.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as D  # noqa: E402

KM = 30
BT = Path(__file__).resolve().parents[1] / "model" / "backtests"


def load():
    B = pd.concat([pd.read_parquet(BT / "v2_early_players.parquet"), pd.read_parquet(BT / "v2_final_players.parquet")])
    B["player_id"] = B.player_id.astype(str)
    P = D.player_rows().sort_values(["player_id", "date"]).copy()
    P["career_gp"] = P.groupby("player_id").cumcount()
    P["cpg"] = P.groupby("player_id").points.transform(lambda s: s.shift(1).expanding().mean())
    seasons = P.groupby("player_id").season.apply(set)
    first = P.groupby("player_id").season.min()
    P["path"] = [("debut season" if s == first[p] else ("returning" if (s - 1) in seasons[p] else "gap"))
                 for p, s in zip(P.player_id, P.season)]
    # end-of-data career profile (used ONLY to pick who counts as a star, not as a model input)
    car = P.groupby("player_id").agg(full_name=("full_name", "last"), games=("points", "size"),
                                     ppg=("points", "mean"), pos_main=("pos", lambda s: s.mode().iloc[0]))
    P = P.merge(car[["ppg", "games"]].rename(columns={"ppg": "final_ppg", "games": "final_games"}),
                left_on="player_id", right_index=True)
    B = B.merge(P[["game_id", "player_id", "full_name", "career_gp", "cpg", "path", "final_ppg", "final_games",
                   "season"]], on=["game_id", "player_id"], how="left", suffixes=("", "_p"))
    return B, car


def summ(d):
    y = d.actual.to_numpy()
    m = d["mean"].to_numpy()
    nv = d.naive.to_numpy()
    k = np.clip(np.floor(m).astype(int) + 1, 1, KM)
    pk = d[[f"ge{x}" for x in range(1, KM + 1)]].to_numpy()[np.arange(len(d)), k - 1]
    hit = y >= k
    ok = ~np.isnan(nv)
    return pd.Series(dict(
        n=len(d), actual=y.mean(), proj=m.mean(), bias=(m - y).mean(),
        bias_pct=(m - y).mean() / max(y.mean(), 1e-9) * 100, mae=np.abs(m - y).mean(),
        mae_naive=np.abs(nv[ok] - y[ok]).mean() if ok.any() else np.nan,
        skill=1 - np.abs(m[ok] - y[ok]).mean() / np.abs(nv[ok] - y[ok]).mean() if ok.any() else np.nan,
        line_brier=np.mean((pk - hit) ** 2), pred_hit=pk.mean(), act_hit=hit.mean()))


COLS = ["n", "actual", "proj", "bias", "bias_pct", "mae", "mae_naive", "skill", "line_brier", "pred_hit", "act_hit"]


def table(B, stat, by, mask=None, name=None):
    d = B[B.stat == stat]
    if mask is not None:
        d = d[mask(d)]
    t = d.groupby(by, observed=True).apply(summ)[COLS]
    return t


def main():
    B, car = load()
    pd.set_option("display.width", 260)
    out = {}

    print("#" * 30, "1. BY POSITION (main stat per position)")
    pos_stats = {"A": ["points", "goals", "assists", "shots"], "M": ["points", "goals", "assists", "shots"],
                 "SSDM": ["ground_balls", "caused_turnovers", "points"], "LSM": ["ground_balls", "caused_turnovers"],
                 "D": ["ground_balls", "caused_turnovers"], "FO": ["faceoffs_won", "ground_balls"], "G": ["saves"]}
    rows = []
    for pos, sts in pos_stats.items():
        for st in sts:
            d = B[(B.stat == st) & (B.pos == pos)]
            if len(d) > 30:
                r = summ(d)
                r["pos"], r["stat"] = pos, st
                rows.append(r)
    T = pd.DataFrame(rows).set_index(["pos", "stat"])[COLS]
    print(T.round(3).to_string())
    out["position"] = T

    print("\n" + "#" * 30, "2. BY PRIOR TIER (A/M, 15+ prior games, career pts/g before the game)")
    am = lambda d: d.pos.isin(["A", "M"]) & (d.career_gp >= 15)
    B["tier"] = pd.cut(B.cpg, [0, 1, 2, 2.75, 3.5, 9], labels=["<1", "1-2", "2-2.75", "2.75-3.5", "3.5+"])
    for st in ["points", "goals", "assists", "shots"]:
        t = table(B, st, "tier", am)
        print(f"-- {st}")
        print(t.round(3).to_string())
        out[f"tier_{st}"] = t

    print("\n" + "#" * 30, "3. BY HISTORY (career games before), A/M points and goals; D/LSM/SSDM ground balls")
    B["hist"] = pd.cut(B.career_gp, [-1, 0, 4, 14, 29, 59, 999], labels=["0", "1-4", "5-14", "15-29", "30-59", "60+"])
    for st, msk, lab in (("points", lambda d: d.pos == "A", "A points"), ("points", lambda d: d.pos == "M", "M points"),
                         ("goals", lambda d: d.pos.isin(["A", "M"]), "A/M goals"),
                         ("ground_balls", lambda d: d.pos.isin(["D", "LSM", "SSDM"]), "D/LSM/SSDM ground balls"),
                         ("faceoffs_won", lambda d: d.pos == "FO", "FO wins"), ("saves", lambda d: d.pos == "G", "G saves")):
        t = table(B, st, "hist", msk)
        print(f"-- {lab}")
        print(t.round(3).to_string())
        out[f"hist_{lab}"] = t

    print("\n" + "#" * 30, "4. BY PLL PATH, A/M points")
    for pos in ("A", "M"):
        t = table(B, "points", "path", lambda d, pos=pos: d.pos == pos)
        print(f"-- {pos}")
        print(t.round(3).to_string())
        out[f"path_{pos}"] = t

    print("\n" + "#" * 30, "5. STARS: early vs later career")
    stars = car[(car.ppg >= 2.75) & (car.games >= 30) & car.pos_main.isin(["A", "M"])].sort_values("ppg", ascending=False)
    print("stars (career >= 2.75 pts/g, 30+ games, to date):")
    print(stars[["full_name", "pos_main", "games", "ppg"]].round(2).to_string())
    B["stage"] = pd.cut(B.career_gp, [-1, 9, 24, 49, 999], labels=["games 1-10", "11-25", "26-50", "51+"])
    st_mask = lambda d: d.player_id.isin(stars.index)
    for st in ["points", "goals", "assists", "shots"]:
        t = table(B, st, "stage", st_mask)
        print(f"-- stars, {st}")
        print(t.round(3).to_string())
        out[f"stars_stage_{st}"] = t
    # comparison group: everyone else A/M with the same stages
    t = table(B, "points", "stage", lambda d: d.pos.isin(["A", "M"]) & ~d.player_id.isin(stars.index))
    print("-- non-stars A/M, points (for comparison)")
    print(t.round(3).to_string())
    out["nonstars_stage_points"] = t

    print("\n-- per star, points: early (first 25 career games) vs later (26+)")
    d = B[(B.stat == "points") & st_mask(B)].copy()
    d["half"] = np.where(d.career_gp < 25, "early", "later")
    per = d.groupby(["full_name", "half"]).apply(summ)[["n", "actual", "proj", "bias", "mae", "mae_naive"]].unstack("half")
    per.columns = [f"{a}_{b}" for a, b in per.columns]
    print(per.round(2).to_string())
    out["per_star"] = per

    # how fast does the projection catch up? projection / actual season-to-date ratio by game number
    print("\n-- stars: projected points as % of what they actually averaged over their NEXT 10 games, by career game")
    d = B[(B.stat == "points") & st_mask(B)].sort_values(["player_id", "career_gp"]).copy()
    d["next10"] = d.groupby("player_id").actual.transform(lambda s: s[::-1].rolling(10, min_periods=5).mean()[::-1])
    d["g"] = pd.cut(d.career_gp, [-1, 2, 5, 9, 14, 24, 49, 999])
    print(d.groupby("g", observed=True).apply(lambda x: pd.Series(dict(n=len(x), proj=x["mean"].mean(), next10=x.next10.mean(),
                                                                       pct=x["mean"].mean() / x.next10.mean() * 100))).round(2).to_string())

    # top-of-distribution calibration for stars at points lines
    print("\n-- stars: P(points >= k) predicted vs actual, early (<25 games) vs later")
    for half, msk in (("early", d.career_gp < 25), ("later", d.career_gp >= 25)):
        x = d[msk]
        print(half, len(x), [(k, round(x[f"ge{k}"].mean(), 3), round((x.actual >= k).mean(), 3)) for k in range(2, 7)])
    for k, v in out.items():
        v.to_csv(D.OUT / f"segments_{k.replace(' ', '_').replace('/', '-')}.csv")


if __name__ == "__main__":
    main()
