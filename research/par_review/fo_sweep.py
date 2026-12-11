"""PAR review, part 5: faceoff weight sweep. For FO_W in a grid, rebuild PAR and score it out of sample
(ratings_eval game test + first-half -> second-half), and show where FO specialists land on the 2026 board.

    python research/par_review/fo_sweep.py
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

rows = []
base = R.FO_W
for w in [0.5, 0.35, 0.25, 0.15, 0.1, 0.05]:
    R.FO_W = w
    pg = RE.build(R.player_games())
    gt = RE.game_test(pg).loc["PAR"]
    hs = RE.half_season(pg).loc["PAR (shipped, season-shrunk)"]
    s = R.ratings(R.player_games(), ["season"])
    b = s[(s.season == 2026) & s.ranked].sort_values("par_rep", ascending=False)
    top25 = b.head(25).pos.value_counts()
    fo = b[b.pos == "FO"]
    rows.append(dict(FO_W=w, fo_value=round(w * 0.251, 3), game_corr=round(gt["corr"], 3), winners=round(gt["winners"], 3),
                     half_corr=round(hs.corr_with_2nd_half_margin, 3), FO_in_top25=int(top25.get("FO", 0)),
                     best_FO_rank=int(fo.overall_rank.min()), top5=", ".join(b.head(5).name)))
R.FO_W = base
pd.set_option("display.width", 250, "display.max_colwidth", 90)
print(pd.DataFrame(rows).to_string(index=False))
