"""PAR review, part 7: candidate fixes, each scored out of sample and on the 2026 board.

    baseline   shipped (FO_W 0.5)
    fo         FO_W 0.15 (faceoff value at what game margins support)
    fo+gb      + goalie ground balls straight after his own save not credited (the save already holds the ball)
               -- approximated: goalie GB credit x (1 - share after own save, 0.19)
    fo+gb+rep  + replacement at the same pctl but of STARTERS (top 8 x usual starters per team), not every
               4-game player, so deep positions (A, M) and thin ones (FO, G) are judged against the same rung

    python research/par_review/candidate.py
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

_orig_pg = R.player_games
G_GB_KEEP = 0.81


def pg_variant(gb_fix: bool):
    def f(P=None):
        d = _orig_pg(P)
        if gb_fix:
            g = d.position.eq("G")
            d.loc[g, "c_gb"] *= G_GB_KEEP
            d["par"] = d[R.GAME_COMPONENTS].sum(axis=1)
        return d
    return f


def board(pg_fn):
    s = R.ratings(pg_fn(), ["season"])
    return s[(s.season == 2026) & s.ranked].sort_values("par_rep", ascending=False)


rows, boards = [], {}
for lab, w, gbf in [("baseline", 0.5, False), ("fo", 0.15, False), ("fo+gb", 0.15, True)]:
    R.FO_W = w
    R.player_games = pg_variant(gbf)
    pg = RE.build(R.player_games())
    gt, hs = RE.game_test(pg).loc["PAR"], RE.half_season(pg).loc["PAR (shipped, season-shrunk)"]
    sh = RE.split_half(pg)
    b = board(R.player_games)
    boards[lab] = b
    t = b.head(25).pos.value_counts()
    rows.append(dict(variant=lab, game_corr=round(gt["corr"], 3), winners=round(gt["winners"], 3),
                     half_corr=round(hs["corr_with_2nd_half_margin"], 3),
                     **{f"top25_{p}": int(t.get(p, 0)) for p in R.POSITIONS}))
R.player_games, R.FO_W = _orig_pg, 0.5
pd.set_option("display.width", 250)
print(pd.DataFrame(rows).to_string(index=False))
for lab, b in boards.items():
    print(f"\n-- {lab}: top 15 of 2026 --")
    print(b.head(15)[["name", "team", "pos", "games", "par_rep"]].round(2).to_string(index=False))
