"""PAR review, part 13: two-way SSDMs. Is SSDM offence real skill that the shrinkage throws away?

1. Repeatability of SSDM offence (c_shoot + c_assist and raw points/g): split-half within season (odd/even games)
   and year to year. Compare with the reliability the shipped k implies at a season's games.
2. Is the k estimate sound? _eb_k pools every SSDM; a few two-way players among many pure defenders make
   offence look rare and noisy. Re-estimate k on SSDM-only data with a career prior (offence measured over
   all prior seasons), and check whether career offence predicts next-season offence.
3. Candidate: shrink each player's offence toward his own CAREER rate (players with history) instead of the
   SSDM average; score out of sample.

    python research/par_review/ssdm_offence.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from pll import ratings as R  # noqa: E402

pg = R.player_games()
pg["off"] = pg.c_shoot + pg.c_assist
pg["pts"] = R._num(pg.points)
pg["date"] = pd.to_datetime(pg.game_date_utc)
k = R.shrinkage(pg)


def split_half(d, col, min_games=8):
    d = d.sort_values(["player_id", "season", "date"]).copy()
    d["h"] = d.groupby(["player_id", "season"]).cumcount() % 2
    m = d.groupby(["player_id", "season", "h"])[col].mean().unstack()
    n = d.groupby(["player_id", "season"]).size()
    m = m[n.reindex(m.index) >= min_games].dropna()
    return np.corrcoef(m[0], m[1])[0, 1], len(m)


print("== 1. Repeatability of offence by position (split-half within season, players with 8+ games) ==")
for p_ in ["A", "M", "SSDM", "LSM", "D"]:
    d = pg[pg.position == p_]
    r_off, n = split_half(d, "off")
    r_pts, _ = split_half(d, "pts")
    kk = (k.at[p_, "c_shoot"] + k.at[p_, "c_assist"]) / 2
    # Spearman-Brown: half-season (~6 games) reliability -> implied games-for-half-signal
    half_games = 6.5
    k_implied = half_games * (1 - r_off) / max(r_off, 1e-6)
    print(f"  {p_:5s} offence r={r_off:.2f}  points r={r_pts:.2f}  (n={n})   k implied by r ~{k_implied:5.1f} games;"
          f" shipped k shoot {k.at[p_, 'c_shoot']:.1f} / assist {k.at[p_, 'c_assist']:.1f}")

print("\n== 2. SSDM offence year to year ==")
s = pg[pg.position == "SSDM"].groupby(["player_id", "season"]).agg(g=("game_id", "nunique"), off=("off", "mean"),
                                                                    pts=("pts", "mean"))
s = s[s.g >= 6].reset_index()
nx = s.assign(season=s.season - 1)
j = s.merge(nx, on=["player_id", "season"], suffixes=("", "_next"))
print(f"  pairs {len(j)}: offence r={np.corrcoef(j.off, j.off_next)[0, 1]:.2f}, points r={np.corrcoef(j.pts, j.pts_next)[0, 1]:.2f}")
# share of variance between players: top 10% vs rest
q = s.groupby("player_id").pts.mean()
print(f"  SSDM points/g across players (6+ g seasons): median {q.median():.2f}, 90th pct {q.quantile(.9):.2f}, max {q.max():.2f}")
