"""PAR review, part 15: targeted fix for two-way defenders -- offence shrinkage only.

Keep the shipped k everywhere except offence (c_shoot, c_assist) for SSDM / LSM / D, where the shipped
estimate (24-37 games for assists) is well above what their offence's split-half repeatability implies
(8-22). Variants replace those cells with the split-half values (or a blend). Scored on every test.

    python research/par_review/ssdm_targeted.py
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
from par_review.shrink_sh import k_split_half  # noqa: E402

orig = R.shrinkage
pg0 = R.player_games()
K_OLD, K_SH = orig(pg0), k_split_half(pg0)


def make(cells):
    def f(pg):
        k = orig(pg)
        for p_, c in cells:
            k.at[p_, c] = K_SH.at[p_, c]
        return k
    return f


OFF = ["c_shoot", "c_assist"]
variants = {
    "shipped": [],
    "SSDM offence": [("SSDM", c) for c in OFF],
    "SSDM+LSM+D offence": [(p, c) for p in ["SSDM", "LSM", "D"] for c in OFF],
    "SSDM assists only": [("SSDM", "c_assist")],
}
rows = []
for lab, cells in variants.items():
    R.shrinkage = make(cells)
    pg = RE.build(R.player_games())
    gt = RE.game_test(pg).loc["PAR"]
    hs = RE.half_season(pg).loc["PAR (shipped, season-shrunk)"]
    sh = RE.split_half(pg)
    s = R.ratings(R.player_games(), ["season"])
    b = s[(s.season == 2026) & s.ranked].sort_values("par_rep", ascending=False)
    t = b.head(25).pos.value_counts()
    ss = b[b.pos == "SSDM"]
    rows.append(dict(variant=lab, game_corr=gt["corr"], winners=gt["winners"], half=hs["corr_with_2nd_half_margin"],
                     rel_SSDM=sh.get("SSDM"), t25_SSDM=int(t.get("SSDM", 0)),
                     ssdm=", ".join(f"{r.name.split()[-1]} #{int(r.overall_rank)}" for r in ss.head(5).itertuples())))
R.shrinkage = orig
pd.set_option("display.width", 250, "display.max_colwidth", 100)
print(pd.DataFrame(rows).round(3).to_string(index=False))
