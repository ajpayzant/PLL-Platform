"""Pack a walk-forward backtest into the History page format (research/results/backtest_<season>_*.parquet).

    python research/backtest.py --seasons 2026 --sims 4000 --tag app2026 --workers 4
    python research/pack_history_backtest.py --tag app2026 --season 2026

Games: projected scores / total / home win prob vs the final. Players: each stat's balanced .5 line from the
simulated ladder, the model's P(over) at that line, and whether it went over.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pll import live as L  # noqa: E402
from pll import model as M  # noqa: E402
from pll.history import STATS  # noqa: E402


def main(tag: str, season: int) -> None:
    src, out = ROOT / "research" / "backtests", ROOT / "research" / "results"
    G = pd.read_parquet(src / f"v2_{tag}_games.parquet")
    Pp = pd.read_parquet(src / f"v2_{tag}_players.parquet")
    g = G.merge(L.schedule()[["game_id", "date"]], on="game_id", how="left")
    games = pd.DataFrame(dict(game_id=g.game_id, date=g.date, home=g.home, away=g.away, proj_home=g.pred_h,
                              proj_away=g.pred_a, proj_total=g.pred_total, p_home=g.p_home, home_score=g.act_h,
                              away_score=g.act_a, home_win=g.home_win.astype(int), total=g.total,
                              home_source="actual", away_source="actual"))
    P = Pp[Pp.stat.isin(STATS)].copy()
    ks = sorted(int(c[2:]) for c in P.columns if c.startswith("ge"))
    ge = P[[f"ge{k}" for k in ks]].to_numpy()
    idx = np.abs(ge - 0.5).argmin(1)
    P["line"] = idx + 0.5
    P["p_over"] = ge[np.arange(len(P)), idx]
    P["over"] = (P.actual > P.line).astype(int)
    _, _, box = M.load_data()
    P["name"] = P.player_id.map(box.drop_duplicates("player_id").set_index("player_id").full_name)
    P = P[["game_id", "player_id", "name", "pos", "stat", "mean", "line", "actual", "over", "p_over"]]
    out.mkdir(exist_ok=True)
    games.to_parquet(out / f"backtest_{season}_games.parquet", index=False)
    P.to_parquet(out / f"backtest_{season}_players.parquet", index=False)
    print(f"{len(games)} games, {len(P)} player-stat rows -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="app2026")
    ap.add_argument("--season", type=int, default=2026)
    a = ap.parse_args()
    main(a.tag, a.season)
