"""Does the PAR player rating measure real value? Out-of-sample checks for pll/ratings.py.

1. Game prediction (walk-forward). Before every game from each season's second week (2021-26), rate
   both dressed rosters using only earlier games: each player's running PAR per game, every component
   shrunk to its position mean with the shipped k (pll.ratings.shrinkage), carried across seasons with
   a half-life of HL games. Correlate (home sum - away sum) with the game's margin, and count winners.
2. Next half-season. Each team's first-half player value per game vs its second-half scoring margin.
3. Split-half reliability of season PAR per game, by position (skill vs noise).
Benchmarks: the same roster sums from points, from an old-style composite (z-scored box stats, the
spirit of the previous ranking), and PAR with actual finishing instead of expected shot value.

    python research/ratings_eval.py            # writes research/results/ratings_eval.txt
"""
from __future__ import annotations

import io
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pll import ratings as R  # noqa: E402

HL = 12.0          # half-life in games for a player's running rating


def running(pg: pd.DataFrame, col: str, k: float | dict) -> pd.Series:
    """Player's running mean of `col` over games BEFORE this one (EWM), shrunk to the position mean."""
    pg = pg.sort_values(["player_id", "date", "game_id"])
    g = pg.groupby("player_id")[col]
    ewm = g.transform(lambda x: x.shift(1).ewm(halflife=HL, min_periods=1).mean())
    n = g.cumcount().clip(upper=3 * HL).astype(float)
    prior = pg.groupby("position")[col].transform("mean")
    kk = pg.position.map(k).fillna(10.0) if isinstance(k, dict) else k
    return ((n * ewm.fillna(prior) + kk * prior) / (n + kk)).reindex(pg.index)


def build(pg: pd.DataFrame) -> pd.DataFrame:
    pg = pg.copy()
    pg["date"] = pd.to_datetime(pg.game_date_utc)
    k = R.shrinkage(pg)
    comp = R.GAME_COMPONENTS
    # finishing is left out: at FINISH_K=380 shots it carries ~0 weight over a game-level window
    pg["PAR"] = sum(running(pg, c, k[c].to_dict()) for c in comp)
    pg["PAR, actual finishing"] = pg.PAR + running(pg, "finish", 10.0)
    pg["points"] = running(pg.assign(p=pd.to_numeric(pg.points, errors="coerce").fillna(0)), "p", 10.0)
    cols = ["points", "goals", "caused_turnovers", "ground_balls", "saves", "faceoffs_won"]
    z = pg[cols].apply(pd.to_numeric, errors="coerce").fillna(0)
    z = z.groupby(pg.position).transform(lambda x: (x - x.mean()) / (x.std() or 1))
    pg["old-style composite"] = running(pg.assign(o=z.mean(axis=1)), "o", 10.0)
    return pg


NAMES = ["PAR", "PAR, actual finishing", "points", "old-style composite"]


def game_test(pg: pd.DataFrame) -> pd.DataFrame:
    tg = pd.read_parquet(R.CUR / "team_game_stats_all.parquet")[["game_id", "team_id", "scores"]]
    T = pg.groupby(["game_id", "team_id"]).agg(is_home=("is_home", "first"), date=("date", "first"),
                                               season=("season", "first"), **{n: (n, "sum") for n in NAMES})
    T = T.reset_index().merge(tg, on=["game_id", "team_id"])
    h, a = T[T.is_home == 1].set_index("game_id"), T[T.is_home == 0].set_index("game_id")
    G = h.join(a, lsuffix="_h", rsuffix="_a", how="inner")
    G["margin"] = G.scores_h - G.scores_a
    first = G.groupby("season_h").date_h.transform("min")
    G = G[(G.season_h >= 2021) & (G.date_h > first + pd.Timedelta(days=6))]
    out = {}
    for n in NAMES:
        x = G[f"{n}_h"] - G[f"{n}_a"]
        out[n] = {"games": len(G), "corr": np.corrcoef(x, G.margin)[0, 1], "winners": float(((x > 0) == (G.margin > 0)).mean())}
    return pd.DataFrame(out).T


def half_season(pg: pd.DataFrame) -> pd.DataFrame:
    """First-half player value per game (season-shrunk PAR from first-half games only) vs second-half margin."""
    tg = pd.read_parquet(R.CUR / "team_game_stats_all.parquet")[["game_id", "team_id", "scores"]]
    opp = tg.rename(columns={"team_id": "opp", "scores": "opp_scores"})
    tg = tg.merge(opp, on="game_id").query("team_id != opp").assign(margin=lambda d: d.scores - d.opp_scores)
    order = pg.groupby(["season", "team_id", "game_id"]).date.first().reset_index().sort_values("date")
    order["gno"] = order.groupby(["season", "team_id"]).cumcount()
    order["half"] = np.where(order.gno < (order.groupby(["season", "team_id"]).gno.transform("max") + 1) // 2, 1, 2)
    pg = pg.merge(order[["season", "team_id", "game_id", "half"]], on=["season", "team_id", "game_id"])
    y = order[order.half == 2].merge(tg, on=["game_id", "team_id"]).groupby(["season", "team_id"]).margin.mean()
    first = pg[pg.half == 1]
    r = R.ratings(first, ["season"], min_games=1)
    # team value = sum over its first-half players of (shrunk PAR/g x share of the team's games they played)
    tgames = first.groupby(["season", "team_id"]).game_id.nunique()
    pt = first.groupby(["season", "team_id", "player_id"]).game_id.nunique().rename("gp").reset_index()
    pt = pt.merge(r[["season", "player_id", "par_g"]], on=["season", "player_id"])
    pt["w"] = pt.gp / pt.set_index(["season", "team_id"]).index.map(tgames)
    x_par = (pt.par_g * pt.w).groupby([pt.season, pt.team_id]).sum()
    out = {"PAR (shipped, season-shrunk)": x_par}
    pts = pd.to_numeric(first.points, errors="coerce").fillna(0)
    out["points"] = pts.groupby([first.season, first.team_id, first.game_id]).sum().groupby(["season", "team_id"]).mean()
    out["first-half margin"] = order[order.half == 1].merge(tg, on=["game_id", "team_id"]).groupby(["season", "team_id"]).margin.mean()
    res = {}
    for n, x in out.items():
        d = pd.concat([x.rename("x"), y.rename("y")], axis=1).dropna()
        res[n] = {"team_seasons": len(d), "corr_with_2nd_half_margin": np.corrcoef(d.x, d.y)[0, 1]}
    return pd.DataFrame(res).T


def split_half(pg: pd.DataFrame) -> pd.Series:
    pg = pg.sort_values(["player_id", "season", "game_date_utc"]).copy()
    pg["half"] = pg.groupby(["player_id", "season"]).cumcount() % 2
    k = R.shrinkage(pg)
    res = {}
    halves = {h: R.ratings(pg[pg.half == h], ["season"], min_games=1, k=k).set_index(["season", "player_id"])
              for h in (0, 1)}
    n = pg.groupby(["season", "player_id"]).size()
    j = halves[0][["pos", "par_g"]].join(halves[1][["par_g"]], rsuffix="_b", how="inner")
    j = j[j.index.map(n) >= 8]
    for p_, d in j.groupby("pos"):
        res[p_] = np.corrcoef(d.par_g, d.par_g_b)[0, 1] if len(d) > 10 else np.nan
    return pd.Series(res)


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    buf = io.StringIO()
    with redirect_stdout(buf):
        pg = build(R.player_games())
        print("== 1. Predicting games from pre-game roster ratings (walk-forward, 2021-26) ==")
        print(game_test(pg).sort_values("corr", ascending=False).round(3).to_string())
        print("\n== 2. First-half player value vs second-half scoring margin (team-seasons 2019-26) ==")
        print(half_season(pg).sort_values("corr_with_2nd_half_margin", ascending=False).round(3).to_string())
        print("\n== 3. Split-half reliability of season PAR/g (player-seasons with 8+ games) ==")
        print(split_half(pg).round(2).to_string())
        print("\n== Shrinkage k (games of evidence for half signal), position x component ==")
        print(R.shrinkage(pg).round(1).to_string())
    txt = buf.getvalue()
    print(txt)
    out = ROOT / "research" / "results" / "ratings_eval.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(txt, encoding="utf-8")
