"""PAR review, part 10: position-by-position candidate fixes, each scored out of sample.

Variants (each alone, on top of the shipped FO_W 0.25):
  ct_split     caused turnover: split the swing (defender gets half, the ball-carrier's turnover the other half
               when it was caused), instead of the full swing to both
  trans_0      TRANSITION premium 0.04 -> 0.007 (measured)
  g_gb         goalie ground balls straight after his own save not credited (x0.81)
  two_pt       shot volume priced by shot type (2-pt attempts at their own expected value)
  pace         per-game components scaled by league / team possessions per game (pace-neutral)
Scored by: pre-game roster PAR -> game margin (corr, winners), first-half PAR -> second-half margin, and
split-half reliability per position. Plus the 2026 top-25 by position.

    python research/par_review/candidates2.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research"))
from pll import ratings as R  # noqa: E402
import ratings_eval as RE  # noqa: E402

_orig = R.player_games
BOX = pd.read_parquet(R.CUR / "player_game_stats_all.parquet")
PACE = None


def _pace():
    global PACE
    if PACE is None:
        P = pd.read_parquet(R.CUR / "pbp_possessions.parquet")
        pp = P.groupby(["season", "game_slug", "team_id"]).size().groupby(["season", "team_id"]).mean()
        lg = pp.groupby("season").transform("mean")
        PACE = (lg / pp).rename("pace_adj")
    return PACE


def variant(name: str):
    def f(P=None):
        d = _orig(P)
        caused = R._num(d.caused_turnovers)
        if name == "ct_split":
            # defender's CT keeps half the swing; turnovers stay as is (they include unforced ones)
            d["c_ct"] = 0.5 * d["c_ct"]
        if name == "trans_0":
            d["c_ct"] = (d.V + 0.007) * caused
            d["c_to"] = -(d.V + 0.007) * R._num(d.turnovers)
        if name == "g_gb":
            d.loc[d.position.eq("G"), "c_gb"] *= 0.81
        if name == "two_pt":
            sh2 = R._num(d.two_point_shots)
            sh = R._num(d.shots)
            # league pts/shot by type 2021-26: 1-pt 0.288, 2-pt 0.329 (vs 0.292 average)
            d["c_shoot"] = d.c_shoot + (sh2 * (0.329 - 0.292) + (sh - sh2) * (0.288 - 0.292))
        if name == "pace":
            adj = pd.Series([_pace().get((s, t), 1.0) for s, t in zip(d.season, d.team_id)], index=d.index)
            for c in R.GAME_COMPONENTS:
                d[c] = d[c] * adj
        d["par"] = d[R.GAME_COMPONENTS].sum(axis=1)
        return d
    return f


rows, tops = [], {}
for name in ["shipped", "ct_split", "trans_0", "g_gb", "two_pt", "pace"]:
    R.player_games = _orig if name == "shipped" else variant(name)
    pg = RE.build(R.player_games())
    gt = RE.game_test(pg).loc["PAR"]
    hs = RE.half_season(pg).loc["PAR (shipped, season-shrunk)"]
    sh = RE.split_half(pg)
    s = R.ratings(R.player_games(), ["season"])
    b = s[(s.season == 2026) & s.ranked].sort_values("par_rep", ascending=False)
    t = b.head(25).pos.value_counts()
    rows.append(dict(variant=name, game_corr=gt["corr"], winners=gt["winners"], half=hs["corr_with_2nd_half_margin"],
                     **{f"rel_{p}": sh.get(p) for p in R.POSITIONS},
                     **{f"t25_{p}": int(t.get(p, 0)) for p in R.POSITIONS}))
    tops[name] = b.head(25)
R.player_games = _orig
pd.set_option("display.width", 260)
print(pd.DataFrame(rows).round(3).to_string(index=False))
