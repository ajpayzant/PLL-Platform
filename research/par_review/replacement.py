"""PAR review, part 6: what does a replacement player actually produce at each position?

Replacement = the player a team uses when a regular is missing. Measured as the per-game raw PAR of fill-ins:
player-seasons at the position with fewer than MIN_GAMES_RANKED games (they only play when someone is out),
pooled 2021-26, games-weighted, vs the shipped rule (20th percentile of regulars' shrunk PAR/g). Run at the
candidate faceoff weight too, since FO_W moves the faceoff line.

    python research/par_review/replacement.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from pll import ratings as R  # noqa: E402

pd.set_option("display.width", 200)
for w in (R.FO_W, 0.15):
    R.FO_W = w
    pg = R.player_games()
    pg = pg[pg.season >= 2021].copy()
    pg["raw"] = pg[R.GAME_COMPONENTS].sum(axis=1) + pg.finish * 0      # expected value only, like the board
    gp = pg.groupby(["season", "player_id"]).game_id.transform("nunique")
    fill = pg[gp < R.MIN_GAMES_RANKED].groupby("position").raw.agg(["mean", "size"])
    s = R.ratings(R.player_games(), ["season"])
    s = s[(s.season >= 2021) & s.ranked]
    shipped = s.groupby("pos").replacement.mean()
    reg = s.groupby("pos").par_g.agg(["mean", lambda x: x.quantile(.2)])
    out = pd.DataFrame({"fill_in_mean": fill["mean"], "fill_in_games": fill["size"], "shipped_p20": shipped,
                        "regular_mean": reg["mean"]})
    out["fill_in_vs_regular"] = out.fill_in_mean - out.regular_mean
    print(f"\n== FO_W = {w} ==")
    print(out.round(3).to_string())
R.FO_W = 0.5
