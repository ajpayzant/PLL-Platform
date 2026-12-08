"""Structural models for the two specialist props, starting goalie saves and FO specialist wins.

    python research/specialists.py

Saves (starting goalie = the team's goalie who faced the most shots on goal that game; for pricing the
projected starter is known before the game):
    eb        player EB mean of saves (the generic method, starters only)
    struct    E[opp SOG] x goalie shrunk save%, where E[opp SOG] blends the opponent's SOG EWM and this
              team's SOG-allowed EWM
  distribution for struct: SOG ~ NB(mean, r_sog) then saves ~ Binomial(SOG, sv%), simulated
FO wins (specialist = the team's player taking the most draws that game):
    eb        EB mean of FO wins
    struct    E[draws taken] x log5(specialist FO%, opponent specialist FO%)
              E[draws] = share x (4 + total goals), total from a rolling league level; share = EWM of the
              specialist's share of his team's draws
  distribution: draws ~ Normal-ish via NB, wins ~ Binomial(draws, p)
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as D  # noqa: E402

warnings.filterwarnings("ignore")
TEST = [2023, 2024, 2025, 2026]
RNG = np.random.default_rng(7)
NS = 4000


def ewm_prior(v, key, hl, mp=1):
    return v.groupby(key).transform(lambda x: x.shift(1).ewm(halflife=hl, min_periods=mp).mean())


def line_table(y, draws, K):
    rows = []
    for k in range(1, K + 1):
        p = (draws >= k).mean(axis=1)
        hit = (y >= k).astype(float)
        if 0.04 < hit.mean() < 0.96:
            rows.append((k - 0.5, p.mean(), hit.mean(), np.mean((p - hit) ** 2), np.mean((hit.mean() - hit) ** 2)))
    return pd.DataFrame(rows, columns=["line", "pred", "hit", "brier", "base"])


def nb_draw(mu, r, size):
    mu = np.clip(mu, 0.1, None)
    return RNG.negative_binomial(r, r / (r + mu[:, None]), size=(len(mu), size))


# ------------------------------------------------------------------------------------- saves
def saves():
    P = D.player_rows()
    T = D.team_rows().sort_values("date").copy()
    T["sog_ewm"] = ewm_prior(T.shots_on_goal, T.team_id, 6)
    T["sog_allowed_ewm"] = ewm_prior(T.opp_shots_on_goal, T.team_id, 6)
    lg = T.shots_on_goal.shift(1).rolling(120, min_periods=20).mean()
    T["lg_sog"] = lg
    O = T[["game_id", "team_id", "sog_ewm"]].rename(columns={"team_id": "opp_id", "sog_ewm": "opp_sog_ewm"})
    T = T.merge(O, on=["game_id", "opp_id"], how="left")
    # expected SOG against this team = opp SOG-for + this team's SOG-allowed - league
    T["e_sog_against"] = (T.opp_sog_ewm.fillna(T.lg_sog) + T.sog_allowed_ewm.fillna(T.lg_sog) - T.lg_sog)
    g = P[P.pos == "G"].copy()
    g["sf"] = g.saves + g.goals_against
    g = g.sort_values(["player_id", "date"])
    g["n"] = g.groupby("player_id").cumcount().clip(upper=40)
    g["sv_cum"] = g.groupby("player_id").saves.transform(lambda s: s.shift(1).fillna(0).ewm(halflife=15).mean() )
    g["sf_cum"] = g.groupby("player_id").sf.transform(lambda s: s.shift(1).fillna(0).ewm(halflife=15).mean())
    # starter = most shots faced on team that game
    g["starter"] = g.groupby(["game_id", "team_id"]).sf.rank(ascending=False, method="first") == 1
    g = g.merge(T[["game_id", "team_id", "e_sog_against", "opp_shots_on_goal"]], on=["game_id", "team_id"], how="left")
    g["e_saves"] = ewm_prior(g.saves, g.player_id, 8)
    out = []
    for w in sorted(g[g.season.isin(TEST)].weekend.unique()):
        tr = g[(g.weekend < w) & (g.weekend >= w - 70) & g.starter]
        te = g[(g.weekend == w) & g.starter].copy()
        if te.empty:
            continue
        lg_sv = tr.saves.sum() / tr.sf.sum()
        prior_n = 400.0  # shots of prior weight (tuned below via grid in summary)
        te["svp"] = (te.sv_cum * te.n + lg_sv * 0) / 1  # placeholder overwritten below
        for k in (150.0, 400.0, 1000.0):
            # shrunk save%: (n_eff * ewm sv rate + k * lg) / (n_eff * ewm shots + k)
            num = te.sv_cum * te.n
            den = te.sf_cum * te.n
            te[f"svp_{k:.0f}"] = (num + k * lg_sv) / (den + k)
        # SOG-against calibration: regress actual opp SOG on e_sog_against in train
        x = tr.e_sog_against.to_numpy()
        y = tr.opp_shots_on_goal.to_numpy()
        ok = ~np.isnan(x)
        b = np.clip(np.cov(x[ok], y[ok])[0, 1] / np.var(x[ok]), 0.2, 1.2)
        a = y[ok].mean() - b * x[ok].mean()
        te["e_sog"] = a + b * te.e_sog_against.fillna(np.nanmean(x))
        # NB size for SOG-against around its mean (moment)
        resid_mu = a + b * x[ok]
        ex = ((y[ok] - resid_mu) ** 2 - resid_mu).sum() / (resid_mu ** 2).sum()
        te["r_sog"] = 1e3 if ex <= 1e-3 else 1 / ex
        # generic EB on saves for starters
        prior = tr.saves.mean()
        te["eb"] = (te.n * te.e_saves.fillna(prior) + 4 * prior) / (te.n + 4)
        out.append(te)
    R = pd.concat(out)
    R = R[R.season.isin(TEST)]
    res = {}
    y = R.saves.to_numpy()
    print(f"\nSAVES, starting goalies, n={len(R)}")
    for k in ("150", "400", "1000"):
        R[f"struct_{k}"] = R.e_sog * R[f"svp_{k}"]
        m = R[f"struct_{k}"].to_numpy()
        print(f"  struct k={k}: MAE {np.mean(np.abs(m - y)):.3f}  bias {np.mean(m - y):+.3f}  corr {np.corrcoef(m, y)[0, 1]:.3f}")
    m = R.eb.to_numpy()
    print(f"  eb          : MAE {np.mean(np.abs(m - y)):.3f}  bias {np.mean(m - y):+.3f}  corr {np.corrcoef(m, y)[0, 1]:.3f}")
    R["blend"] = 0.5 * R.struct_400 + 0.5 * R.eb
    m = R.blend.to_numpy()
    print(f"  blend       : MAE {np.mean(np.abs(m - y)):.3f}  bias {np.mean(m - y):+.3f}  corr {np.corrcoef(m, y)[0, 1]:.3f}")
    # distributions
    sog = nb_draw(R.e_sog.to_numpy(), float(R.r_sog.median()), NS)
    sv = RNG.binomial(sog, R.svp_400.to_numpy()[:, None])
    T1 = line_table(y, sv, 22)
    pois = RNG.poisson(R.struct_400.to_numpy()[:, None], size=(len(R), NS))
    T2 = line_table(y, pois, 22)
    print("  struct (NB SOG x Binomial save) line calibration  vs  Poisson on same mean:")
    print(T1.merge(T2, on=["line", "hit", "base"], suffixes=("_struct", "_pois")).round(3).to_string(index=False))
    print(f"  mean Brier struct {T1.brier.mean():.4f}  pois {T2.brier.mean():.4f}  base {T1.base.mean():.4f}")
    R.to_parquet(D.OUT / "saves_preds.parquet", index=False)
    return R


# ------------------------------------------------------------------------------------- faceoffs
def faceoffs():
    P = D.player_rows()
    G = D.games()
    f = P[P.faceoffs > 0].copy()
    f["main"] = f.groupby(["game_id", "team_id"]).faceoffs.rank(ascending=False, method="first") == 1
    f = f.sort_values(["player_id", "date"])
    team_fo = P.groupby(["game_id", "team_id"]).faceoffs.sum().rename("team_fo").reset_index()
    f = f.merge(team_fo, on=["game_id", "team_id"])
    f["share"] = f.faceoffs / f.team_fo
    f["share_e"] = ewm_prior(f.share, f.player_id, 6)
    f["cw"] = f.groupby("player_id").faceoffs_won.transform(lambda s: s.shift(1).fillna(0).ewm(halflife=20).mean())
    f["cf"] = f.groupby("player_id").faceoffs.transform(lambda s: s.shift(1).fillna(0).ewm(halflife=20).mean())
    f["n"] = f.groupby("player_id").cumcount().clip(upper=40)
    f["e_fow"] = ewm_prior(f.faceoffs_won, f.player_id, 8)
    m = f[f.main].copy()
    opp = m[["game_id", "team_id", "cw", "cf", "n"]].rename(columns={"team_id": "opponent_team_id", "cw": "o_cw",
                                                                    "cf": "o_cf", "n": "o_n"})
    m = m.merge(opp, on=["game_id", "opponent_team_id"], how="left")
    g = G.set_index("game_id")
    m["total_goals"] = m.game_id.map(g.h_goals + g.a_goals)
    gl = (G.h_goals + G.a_goals).shift(1).rolling(120, min_periods=20).mean()
    m["lvl_goals"] = m.game_id.map(pd.Series(gl.to_numpy(), index=G.game_id))
    out = []
    for w in sorted(m[m.season.isin(TEST)].weekend.unique()):
        tr = m[(m.weekend < w) & (m.weekend >= w - 70)]
        te = m[m.weekend == w].copy()
        if te.empty:
            continue
        for k in (40.0, 100.0, 250.0):
            p = (te.cw * te.n + 0.5 * k) / (te.cf * te.n + k)
            q = (te.o_cw * te.o_n + 0.5 * k) / (te.o_cf * te.o_n + k)
            q = q.fillna(0.5)
            te[f"p_{k:.0f}"] = p * (1 - q) / (p * (1 - q) + q * (1 - p))
        # draws: team draws ~ a + b * total goals (fit on train), at the projected (level) total
        tf = tr.team_fo + tr.merge(tr[["game_id", "team_id"]], on="game_id").shape[0] * 0
        gfo = tr.drop_duplicates("game_id")
        tot_fo = gfo.team_fo * 0  # placeholder
        te["e_draws"] = te.share_e.fillna(tr.share.mean()).clip(0.3, 1.0) * (4.0 + 0.99 * te.lvl_goals) / 1.0
        # team draws per side is ~ half? no: each draw involves both teams; team_fo counts draws the team took
        te["e_draws_actual_total"] = te.share_e.fillna(tr.share.mean()).clip(0.3, 1.0) * (4.0 + 0.99 * te.total_goals)
        prior = tr.faceoffs_won.mean()
        te["eb"] = (te.n * te.e_fow.fillna(prior) + 3 * prior) / (te.n + 3)
        out.append(te)
    R = pd.concat(out)
    R = R[R.season.isin(TEST)]
    y = R.faceoffs_won.to_numpy()
    print(f"\nFO WINS, main specialist, n={len(R)}; mean draws taken {R.faceoffs.mean():.1f}, "
          f"mean e_draws {R.e_draws.mean():.1f}")
    for k in ("40", "100", "250"):
        mm = R.e_draws * R[f"p_{k}"]
        print(f"  struct k={k}: MAE {np.mean(np.abs(mm - y)):.3f} bias {np.mean(mm - y):+.3f} corr {np.corrcoef(mm, y)[0, 1]:.3f}"
              f"  | win% MAE {np.mean(np.abs(R[f'p_{k}'] - R.faceoffs_won / R.faceoffs)):.4f}")
    mm = R.eb
    print(f"  eb          : MAE {np.mean(np.abs(mm - y)):.3f} bias {np.mean(mm - y):+.3f} corr {np.corrcoef(mm, y)[0, 1]:.3f}")
    mm = R.e_draws_actual_total * R.p_100
    print(f"  struct, actual game total known: MAE {np.mean(np.abs(mm - y)):.3f}")
    # distribution: draws ~ NB around e_draws, wins ~ Binomial
    d = R.faceoffs.to_numpy()
    ed = R.e_draws.to_numpy()
    ex = ((d - ed) ** 2 - ed).sum() / (ed ** 2).sum()
    r = 1e3 if ex <= 1e-3 else 1 / ex
    print(f"  draws NB size {r:.1f} (sd of draws around mean {np.std(d - ed):.2f})")
    dr = nb_draw(ed, r, NS)
    wins = RNG.binomial(dr, R.p_100.to_numpy()[:, None])
    T1 = line_table(y, wins, 26)
    pois = RNG.poisson((ed * R.p_100.to_numpy())[:, None], size=(len(R), NS))
    T2 = line_table(y, pois, 26)
    print(T1.merge(T2, on=["line", "hit", "base"], suffixes=("_struct", "_pois")).round(3).to_string(index=False))
    print(f"  mean Brier struct {T1.brier.mean():.4f}  pois {T2.brier.mean():.4f}  base {T1.base.mean():.4f}")
    R.to_parquet(D.OUT / "fo_preds.parquet", index=False)


if __name__ == "__main__":
    saves()
    faceoffs()
