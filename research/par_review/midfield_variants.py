"""PAR review, part 17: midfield/attack variants, scored out of sample.

  finish_pos   FINISH_K by position from split-half data (A 126, M 282 shots; others stay 380)
  to_usage     turnovers charged relative to usage: each player's turnover cost minus the turnovers an average
               player at his position commits for the same shots+assists (the usage-expected turnovers), so a
               high-usage player is charged for ball security, not for having the ball
  two_pt       2-pt attempts priced at 2-pt expected value (0.329), 1-pt at 0.288 (league avg 0.292)
Each alone and combined. Tests: pre-game roster PAR -> margin, first half -> second half, split-half
reliability by position; 2026 midfield top 12 and where Carroll / Costabile land.

    python research/par_review/midfield_variants.py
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

_pg, _rt = R.player_games, R.ratings
FK = {"A": 126, "M": 282}


def pg_variant(to_usage: bool, two_pt: bool):
    def f(P=None):
        d = _pg(P)
        if two_pt:
            sh2, sh = R._num(d.two_point_shots), R._num(d.shots)
            d["c_shoot"] = d.c_shoot + sh2 * (0.329 - 0.292) + (sh - sh2) * (0.288 - 0.292)
        if to_usage:
            use = R._num(d.shots) + R._num(d.assists)
            to = R._num(d.turnovers)
            # position rate: turnovers per unit of usage, plus a base rate per game (players with no usage still lose balls)
            fit = {}
            for p_, x in pd.DataFrame({"p": d.position, "u": use, "t": to}).groupby("p"):
                A = np.column_stack([np.ones(len(x)), x.u])
                fit[p_] = np.linalg.lstsq(A, x.t, rcond=None)[0]
            b1 = d.position.map(lambda p_: fit[p_][1])
            d["c_to"] = -(d.V + R.TRANSITION) * (to - b1 * use)     # charge turnovers beyond usage-expected
        d["par"] = d[R.GAME_COMPONENTS].sum(axis=1)
        return d
    return f


def rt_variant(finish_pos: bool):
    def f(pg, by, min_games=R.MIN_GAMES_RANKED, k=None):
        if not finish_pos:
            return _rt(pg, by, min_games, k)
        out = []
        for p_, d in pg.groupby("position"):
            R.FINISH_K = FK.get(p_, 380)
            out.append(d)
        # finishing is shrunk inside ratings() with a single FINISH_K: run per position group and recombine ranks
        R.FINISH_K = 380
        res = []
        for p_, d in pg.groupby("position"):
            R.FINISH_K = FK.get(p_, 380)
            res.append(_rt(d, by, min_games, k))
        R.FINISH_K = 380
        r = pd.concat(res, ignore_index=True)
        rk = r[r.ranked].groupby(by).par_rep if by else r[r.ranked].par_rep
        r["overall_rank"] = rk.rank(ascending=False, method="min")
        return r
    return f


VARIANTS = {"shipped": (False, False, False), "finish_pos": (True, False, False), "to_usage": (False, True, False),
            "two_pt": (False, False, True), "finish+to": (True, True, False), "all three": (True, True, True), "two_pt+finish": (True, False, True)}
rows = []
for lab, (fp, tu, tp) in VARIANTS.items():
    R.player_games, R.ratings = pg_variant(tu, tp), rt_variant(fp)
    pg = RE.build(R.player_games())
    if fp:   # the walk-forward game test uses running per-game values without finishing; add shrunk finishing
        pg["fin_run"] = 0.0
    gt = RE.game_test(pg).loc["PAR"]
    hs = RE.half_season(pg).loc["PAR (shipped, season-shrunk)"]
    sh = RE.split_half(pg)
    s = R.ratings(R.player_games(), ["season"])
    b = s[(s.season == 2026) & s.ranked].sort_values("par_rep", ascending=False)
    m = b[b.pos == "M"].reset_index(drop=True)
    where = {n: int(m.index[m.name == n][0]) + 1 for n in ["Aidan Danenza", "Aidan Carroll", "Bryan Costabile"]
             if (m.name == n).any()}
    rows.append(dict(variant=lab, game=gt["corr"], winners=gt["winners"], half=hs["corr_with_2nd_half_margin"],
                     rel_A=sh.get("A"), rel_M=sh.get("M"), **{f"M#{k.split()[-1]}": v for k, v in where.items()},
                     M_top5=", ".join(n.split()[-1] for n in m.name.head(5))))
R.player_games, R.ratings = _pg, _rt
pd.set_option("display.width", 260, "display.max_colwidth", 80)
print(pd.DataFrame(rows).round(3).to_string(index=False))
