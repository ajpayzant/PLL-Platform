"""PAR review, part 14: shrinkage strength from split-half reliability, per position x component.

Shipped _eb_k estimates k = within-player game variance / between-player variance from player-season means,
subtracting within/n as the sampling noise. With skewed components (most SSDM games have zero offence, a few
players produce) that between-player estimate is unstable. Alternative: odd/even split-half correlation r of
season means among players with 8+ games; with h = average games per half, k = h * (1 - r) / r.
Compares the two k tables, then scores PAR built with each out of sample.

    python research/par_review/shrink_sh.py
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


def k_split_half(pg: pd.DataFrame, min_games: int = 8) -> pd.DataFrame:
    d = pg.sort_values(["player_id", "season", "game_date_utc"]).copy()
    d["h"] = d.groupby(["player_id", "season"]).cumcount() % 2
    n = d.groupby(["player_id", "season"]).size()
    out = {}
    for c in R.GAME_COMPONENTS:
        col = {}
        for p_, dp in d.groupby("position"):
            m = dp.groupby(["player_id", "season", "h"])[c].mean().unstack()
            m = m[n.reindex(m.index) >= min_games].dropna()
            if len(m) < 15 or m[0].std() < 1e-9 or m[1].std() < 1e-9:
                col[p_] = 200.0
                continue
            r = np.corrcoef(m[0], m[1])[0, 1]
            h = (n.reindex(m.index) / 2).mean()
            col[p_] = float(np.clip(h * (1 - r) / r, 0.5, 200.0)) if r > 0.02 else 200.0
        out[c] = col
    return pd.DataFrame(out)


if __name__ == "__main__":
    pd.set_option("display.width", 220)
    pg0 = R.player_games()
    k_old = R.shrinkage(pg0)
    k_new = k_split_half(pg0)
    print("== shipped k (between/within variance) ==")
    print(k_old.round(1).to_string())
    print("\n== split-half k ==")
    print(k_new.reindex(k_old.index).round(1).to_string())

    rows = []
    for lab, kfun in [("shipped k", R.shrinkage), ("split-half k", k_split_half)]:
        orig = R.shrinkage
        R.shrinkage = kfun
        pg = RE.build(R.player_games())
        gt = RE.game_test(pg).loc["PAR"]
        hs = RE.half_season(pg).loc["PAR (shipped, season-shrunk)"]
        s = R.ratings(R.player_games(), ["season"])
        b = s[(s.season == 2026) & s.ranked].sort_values("par_rep", ascending=False)
        t = b.head(25).pos.value_counts()
        ss = b[b.pos == "SSDM"]
        rows.append(dict(k=lab, game_corr=gt["corr"], winners=gt["winners"], half=hs["corr_with_2nd_half_margin"],
                         **{f"t25_{p}": int(t.get(p, 0)) for p in R.POSITIONS},
                         ssdm_top=", ".join(f"{r.name} #{int(r.overall_rank)}" for r in ss.head(4).itertuples())))
        R.shrinkage = orig
    print()
    print(pd.DataFrame(rows).round(3).to_string(index=False))
