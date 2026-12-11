"""PAR review, part 16: midfield. Why Danenza #1, Carroll #11, Costabile #31 (2026)?

1. Finishing: how repeatable is shooting skill (points above expected per shot) by position, measured on
   player-seasons and on career halves? PAR trusts it only after FINISH_K=380 shots. Fit the shots-for-half-signal
   from data: reliability of finish-per-shot between odd/even games (Spearman-Brown to n shots).
2. Shot quality: 2-pt attempts are priced at the league average shot (0.292) though they return 0.329.
3. Turnovers: how repeatable, and does turnover rate scale with usage (touches)? High-usage players lose the
   ball more; PAR charges every turnover in full.
4. Variants scored out of sample: FINISH_K at fitted values; per-shot-type pricing; and the 2026 midfield board.

    python research/par_review/midfield.py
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

pd.set_option("display.width", 220)
pg = R.player_games()
pg = pg.sort_values(["player_id", "season", "game_date_utc"])

# ---- 1. finishing repeatability ----
print("== 1. Finishing (points above expected per shot): split-half reliability ==")
pg["h"] = pg.groupby(["player_id"]).cumcount() % 2           # career odd/even games
rows = []
for p_ in ["A", "M"]:
    d = pg[pg.position == p_]
    g = d.groupby(["player_id", "h"]).agg(f=("finish", "sum"), n=("shots_n", "sum")).unstack()
    g = g[(g[("n", 0)] >= 40) & (g[("n", 1)] >= 40)]
    if len(g) < 10:
        continue
    a, b = g[("f", 0)] / g[("n", 0)], g[("f", 1)] / g[("n", 1)]
    r = np.corrcoef(a, b)[0, 1]
    nh = ((g[("n", 0)] + g[("n", 1)]) / 2).mean()
    k_shots = nh * (1 - r) / r if r > 0 else np.inf
    rows.append(dict(pos=p_, players=len(g), shots_per_half=round(nh), r=round(r, 2), shots_for_half_signal=round(k_shots)))
    # season-level: same thing within season
print(pd.DataFrame(rows).to_string(index=False), f"\n(shipped FINISH_K = {R.FINISH_K} shots)")

# year to year shooting % above league, midfield 40+ shots
s = pg[pg.position == "M"].groupby(["player_id", "season"]).agg(f=("finish", "sum"), n=("shots_n", "sum"))
s = s[s.n >= 40].assign(fps=lambda x: x.f / x.n).reset_index()
j = s.merge(s.assign(season=s.season - 1), on=["player_id", "season"], suffixes=("", "_n"))
print(f"M finish/shot year to year (40+ shots both years, {len(j)} pairs): r = {np.corrcoef(j.fps, j.fps_n)[0, 1]:.2f}")

# ---- 3. turnovers vs usage ----
print("\n== 3. Turnovers and usage, midfield player-seasons (6+ games) ==")
B = pg[pg.position == "M"].copy()
B["touches"] = pd.to_numeric(B.touches, errors="coerce")
u = B.groupby(["player_id", "season"]).agg(g=("game_id", "nunique"), to=("turnovers", "sum"), sh=("shots_n", "sum"),
                                           a=("assists", "sum"), t=("touches", "sum"), tg=("touches_tracked_games", "sum"))
u = u[u.g >= 6].copy()
u["to_g"], u["usage_g"] = u.to / u.g, (u.sh + u.a) / u.g
print(f"corr(turnovers/g, shots+assists/g) = {np.corrcoef(u.to_g, u.usage_g)[0, 1]:.2f}  (n={len(u)})")
ut = u[u.tg > 0]
if len(ut) > 20:
    print(f"corr(turnovers/g, touches/g) = {np.corrcoef(ut.to_g, ut.t / ut.g)[0, 1]:.2f}  (n={len(ut)})")
uu = u.reset_index()
jj = uu.merge(uu.assign(season=uu.season - 1), on=["player_id", "season"], suffixes=("", "_n"))
print(f"turnovers/g year to year r = {np.corrcoef(jj.to_g, jj.to_g_n)[0, 1]:.2f}; "
      f"turnovers per (shots+assists) year to year r = {np.corrcoef(jj.to_g / jj.usage_g, jj.to_g_n / jj.usage_g_n)[0, 1]:.2f}")
