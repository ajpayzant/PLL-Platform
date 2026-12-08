"""Player-projection bake-off: which way of projecting a player's stat line is most accurate.

    python research/player_models.py               # test 2024-2026, all dressed players
    python research/player_models.py --test 2025,2026

For each prop stat and every player who dressed in a test game, each method projects a MEAN from games
before that game's weekend. Methods:

    season      this season's per-game average (falls back to last season)
    ewm{h}      exponentially weighted mean over all prior games, half-life h games (4, 8, 16)
    eb          empirical Bayes: cross-season EWM (hl 10) shrunk to a position prior with strength k
                (k fit on prior seasons by maximum marginal likelihood per stat x position)
    share       top-down: player's EB share of team totals x the team's projected total for the game
                (team total from a team-level EWM of the stat + opponent allowed); 'share_oracle' uses the
                ACTUAL team total, i.e. the ceiling if the game total were known
    ridge       ridge on [ewm4, ewm8, ewm16, season avg, career avg, games played, team-total proj,
                opponent allowed to this position, home], refit every weekend
    gbm         sklearn HistGradientBoosting (Poisson loss) on the same features, refit every 3 weekends
    blend       average of eb, share and ridge

Scored on MAE, Poisson deviance (the right loss for count means) and, using a negative-binomial with a
per stat x position dispersion fitted on training data, main-line Brier and log score at the line
nearest the mean. Also reported for the 'offered' subset (top-5 attacker/midfielder by prior points per
team, plus starting goalies and FO specialists), which is what actually gets priced.
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import gammaln
from scipy.stats import nbinom, poisson
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as D  # noqa: E402

warnings.filterwarnings("ignore")

STATS = ["goals", "assists", "points", "shots", "shots_on_goal", "two_point_goals", "ground_balls",
         "caused_turnovers", "turnovers", "saves", "faceoffs_won"]
# which positions each stat is projected for (others are ~0 and not priced)
STAT_POS = {s: ["A", "M", "SSDM", "LSM", "D", "FO"] for s in STATS}
STAT_POS["saves"] = ["G"]
STAT_POS["faceoffs_won"] = ["FO", "M", "SSDM", "LSM", "A", "D"]


def ewm_prior(s: pd.Series, by: pd.Series, hl: float) -> pd.Series:
    return s.groupby(by).transform(lambda x: x.shift(1).ewm(halflife=hl, min_periods=1).mean())


def build_features() -> pd.DataFrame:
    P = D.player_rows().copy()
    P = P[P.pos.notna()].sort_values(["player_id", "date", "game_id"]).reset_index(drop=True)
    P["n_prior"] = P.groupby("player_id").cumcount()
    P["n_prior_season"] = P.groupby(["player_id", "season"]).cumcount()
    # team-level per game sums for shares
    team = P.groupby(["game_id", "team_id"])[STATS].sum().add_prefix("tm_").reset_index()
    P = P.merge(team, on=["game_id", "team_id"], how="left")
    for s in STATS:
        v = P[s]
        for h in (4, 8, 16):
            P[f"{s}__ewm{h}"] = ewm_prior(v, P.player_id, h)
        P[f"{s}__ewm10"] = ewm_prior(v, P.player_id, 10)
        P[f"{s}__career"] = v.groupby(P.player_id).transform(lambda x: x.shift(1).expanding().mean())
        cs = v.groupby([P.player_id, P.season]).transform(lambda x: x.shift(1).expanding().mean())
        last = P.groupby(["player_id", "season"])[s].mean().rename("_l").reset_index()
        last["season"] += 1
        P = P.merge(last.rename(columns={"_l": f"{s}__last"}), on=["player_id", "season"], how="left")
        P[f"{s}__season"] = cs.fillna(P[f"{s}__last"])
        # share of team total, EWM hl 10 (sum-based so low-total games don't blow up)
        num = v.groupby(P.player_id).transform(lambda x: x.shift(1).ewm(halflife=10, min_periods=1).mean())
        den = P[f"tm_{s}"].groupby(P.player_id).transform(lambda x: x.shift(1).ewm(halflife=10, min_periods=1).mean())
        P[f"{s}__share"] = num / den.replace(0, np.nan)
    P = P.sort_values(["date", "game_id", "player_id"]).reset_index(drop=True)
    return P


def team_totals() -> pd.DataFrame:
    """Per team-game, projected team total for each stat = 0.5 x (team EWM for) + 0.5 x (opp EWM against),
    adjusted to the league mean. EWM half-life 8 games across seasons, prior games only."""
    P = D.player_rows()
    tg = P.groupby(["game_id", "team_id", "opponent_team_id", "date"])[STATS].sum().reset_index().sort_values("date")
    out = tg[["game_id", "team_id", "opponent_team_id"]].copy()
    for s in STATS:
        f = ewm_prior(tg[s], tg.team_id, 8)
        a = ewm_prior(tg[s], tg.opponent_team_id, 8)
        lg = tg[s].shift(1).expanding().mean()
        out[f"tp_{s}"] = (f.fillna(lg) + a.fillna(lg) - lg).to_numpy()
    return out


def opp_pos_allowed(P: pd.DataFrame) -> pd.DataFrame:
    """Opponent's EWM of what it allows to each position group, relative to league (ratio)."""
    g = P.groupby(["game_id", "date", "opponent_team_id", "pos"])[STATS].sum().reset_index().sort_values("date")
    out = g[["game_id", "opponent_team_id", "pos"]].copy()
    for s in STATS:
        e = g.groupby(["opponent_team_id", "pos"])[s].transform(lambda x: x.shift(1).ewm(halflife=10, min_periods=1).mean())
        lg = g.groupby("pos")[s].transform(lambda x: x.shift(1).expanding().mean())
        out[f"oa_{s}"] = (e / lg.replace(0, np.nan)).clip(0.5, 2.0).to_numpy()
    return out


# --------------------------------------------------------------------------- EB shrinkage
def fit_k(train: pd.DataFrame, s: str) -> dict:
    """Shrinkage strength per position: pick k minimising Poisson deviance of
    (n*ewm + k*prior)/(n+k) on training rows (simple, robust)."""
    ks = {}
    for pos, g in train.groupby("pos"):
        prior = g[s].mean()
        best = None
        for k in (0.5, 1, 2, 4, 8, 16, 32):
            n = np.minimum(g.n_prior, 30)
            m = ((n * g[f"{s}__ewm10"].fillna(prior) + k * prior) / (n + k)).clip(1e-3)
            dev = np.mean(m - g[s] * np.log(m))
            if best is None or dev < best[0]:
                best = (dev, k)
        ks[pos] = (best[1], prior)
    return ks


def eb_mean(df, s, ks):
    out = np.empty(len(df))
    for i, (pos, n, e) in enumerate(zip(df.pos, np.minimum(df.n_prior, 30), df[f"{s}__ewm10"])):
        k, prior = ks.get(pos, (4, df[s].mean() if False else 0.5))
        e = prior if pd.isna(e) else e
        out[i] = (n * e + k * prior) / (n + k)
    return out


# --------------------------------------------------------------------------- dispersion / scoring
def nb_size(train_y, train_mu):
    """Method-of-moments NB size from residuals: var = mu + mu^2/r."""
    mu = np.clip(train_mu, 1e-3, None)
    ex = ((train_y - mu) ** 2 - mu).sum() / (mu ** 2).sum()
    return 1e6 if ex <= 1e-4 else 1 / ex


def nb_cdf(k, mu, r):
    r = np.broadcast_to(np.asarray(r, float), np.shape(mu))
    big = r >= 1e5
    rr = np.where(big, 1.0, r)
    out = nbinom.cdf(k, rr, rr / (rr + mu))
    return np.where(big, poisson.cdf(k, mu), out)


def prob_scores(y, mu, r):
    mu = np.clip(mu, 1e-3, None)
    line_k = np.floor(mu).astype(int) + 1  # P(X >= k) at the half-line just above the mean's floor
    p = 1 - nb_cdf(line_k - 1, mu, r)
    hit = (y >= line_k).astype(float)
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.mean((p - hit) ** 2), -np.mean(hit * np.log(p) + (1 - hit) * np.log(1 - p)), np.mean((hit.mean() - hit) ** 2)


def pois_dev(y, mu):
    mu = np.clip(mu, 1e-3, None)
    t = np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / mu), 0)
    return 2 * np.mean(t - (y - mu))


# --------------------------------------------------------------------------- main
def run(test_seasons):
    P = build_features()
    TT = team_totals()
    OA = opp_pos_allowed(P)
    P = P.merge(TT, on=["game_id", "team_id", "opponent_team_id"], how="left")
    P = P.merge(OA, on=["game_id", "opponent_team_id", "pos"], how="left")
    # offered subset: top-5 A/M by prior points EWM per team-game, top goalie by prior saves, top FO by prior FOW
    P["_rank_pts"] = P[P.pos.isin(["A", "M"])].groupby(["game_id", "team_id"])["points__ewm8"].rank(ascending=False)
    P["_rank_sv"] = P[P.pos == "G"].groupby(["game_id", "team_id"])["saves__ewm8"].rank(ascending=False)
    P["_rank_fo"] = P[P.pos == "FO"].groupby(["game_id", "team_id"])["faceoffs_won__ewm8"].rank(ascending=False)
    P["offered"] = (P._rank_pts <= 5) | (P._rank_sv == 1) | (P._rank_fo == 1)

    weekends = sorted(P[P.season.isin(test_seasons)].weekend.unique())
    results = []
    for s in STATS:
        Ps = P[P.pos.isin(STAT_POS[s]) & P[s].notna()].copy()
        if s == "faceoffs_won":
            Ps = Ps[(Ps.pos == "FO") | (Ps[f"{s}__ewm8"] > 1)]
        feats = [f"{s}__ewm4", f"{s}__ewm8", f"{s}__ewm16", f"{s}__season", f"{s}__career", "n_prior",
                 "n_prior_season", f"tp_{s}", f"oa_{s}", "is_home_f", f"{s}__share"]
        Ps["is_home_f"] = (Ps.team_id == Ps.home_team_id).astype(float)
        Ps["share_proj"] = Ps[f"{s}__share"] * Ps[f"tp_{s}"]
        Ps["share_oracle"] = Ps[f"{s}__share"] * Ps[f"tm_{s}"]
        preds = []
        gbm = None
        for wi, w in enumerate(weekends):
            tr = Ps[(Ps.weekend < w) & (Ps.season >= 2020)]
            te = Ps[Ps.weekend == w].copy()
            if te.empty:
                continue
            ks = fit_k(tr[tr.weekend >= w - 60], s)
            te["eb"] = eb_mean(te, s, ks)
            prior_pos = tr.groupby("pos")[s].mean()
            fill = te.pos.map(prior_pos).fillna(tr[s].mean())
            for c in ("ewm4", "ewm8", "ewm16"):
                te[c] = te[f"{s}__{c}"].fillna(fill)
            te["ssn_avg"] = te[f"{s}__season"].fillna(fill)
            te["share"] = te.share_proj.fillna(te.eb)
            te["share_or"] = te.share_oracle.fillna(te.eb)
            trf = tr[feats].copy()
            med = trf.median()
            Xtr = trf.fillna(med)
            mu_, sd_ = Xtr.mean(), Xtr.std().replace(0, 1)
            rg = Ridge(alpha=10.0).fit((Xtr - mu_) / sd_, tr[s])
            Xte = te[feats].fillna(med)
            te["ridge"] = np.clip(rg.predict((Xte - mu_) / sd_), 0.0, None)
            if gbm is None or wi % 3 == 0:
                gbm = HistGradientBoostingRegressor(loss="poisson", max_iter=200, learning_rate=0.05,
                                                    max_leaf_nodes=15, min_samples_leaf=40, l2_regularization=1.0)
                gbm.fit(tr[feats], tr[s])
            te["gbm"] = gbm.predict(te[feats])
            te["blend"] = (te.eb + te.share + te.ridge) / 3
            te["blend_gbm"] = (te.eb + te.ridge + te.gbm) / 3
            # training-set dispersion per position from the EB fit (shared across methods so the comparison
            # is about the mean; a separate run tunes the distribution)
            r_by_pos = {}
            for pos, g in tr[tr.weekend >= w - 60].groupby("pos"):
                kk = ks.get(pos, (4, g[s].mean()))
                m = ((np.minimum(g.n_prior, 30) * g[f"{s}__ewm10"].fillna(kk[1]) + kk[0] * kk[1]) / (np.minimum(g.n_prior, 30) + kk[0]))
                r_by_pos[pos] = nb_size(g[s].to_numpy(), m.to_numpy())
            te["nb_r"] = te.pos.map(r_by_pos).fillna(1e6)
            preds.append(te)
        R = pd.concat(preds)
        R = R[R.season.isin(test_seasons)]
        methods = ["ssn_avg", "ewm4", "ewm8", "ewm16", "eb", "share", "ridge", "gbm", "blend", "blend_gbm", "share_or"]
        for subset, mask in (("all", np.ones(len(R), bool)), ("offered", R.offered.to_numpy())):
            Rs = R[mask]
            if len(Rs) < 50:
                continue
            y = Rs[s].to_numpy()
            for m in methods:
                mu = Rs[m].to_numpy()
                b, ll, bbase = prob_scores(y, mu, Rs.nb_r.to_numpy())
                results.append(dict(stat=s, subset=subset, method=m, n=len(Rs), mae=np.mean(np.abs(mu - y)),
                                    pdev=pois_dev(y, mu), bias=np.mean(mu - y),
                                    corr=np.corrcoef(mu, y)[0, 1], brier=b, logscore=ll, brier_base=bbase))
        print(f"  {s} done ({len(R)} rows)", flush=True)
        R[["game_id", "player_id", "season", "pos", "offered", s, "nb_r"] + methods].to_parquet(
            D.OUT / f"player_preds_{s}.parquet", index=False)
    S = pd.DataFrame(results)
    S.to_csv(D.OUT / "player_models.csv", index=False)
    return S


def report(S):
    pd.set_option("display.width", 250)
    for subset in ("offered", "all"):
        x = S[S.subset == subset]
        print(f"\n=== {subset}: Poisson deviance (lower better)")
        print(x.pivot(index="stat", columns="method", values="pdev").round(4).to_string())
        print(f"\n=== {subset}: MAE")
        print(x.pivot(index="stat", columns="method", values="mae").round(4).to_string())
        print(f"\n=== {subset}: main-line Brier (base = always the hit rate)")
        t = x.pivot(index="stat", columns="method", values="brier").round(4)
        t["base"] = x.groupby("stat").brier_base.first().round(4)
        print(t.to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", default="2024,2025,2026")
    a = ap.parse_args()
    S = run([int(x) for x in a.test.split(",")])
    report(S)
