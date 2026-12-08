"""Player model v2: tune the empirical-Bayes base, then add pieces one at a time and keep what helps.

    python research/player_v2.py

Steps scored separately (walk-forward, test 2023-2026, refit each weekend):
    eb_h{h}        EB mean, EWM half-life h (6/10/16/24 games), shrink k per stat x position by deviance
    +opp           x opponent-allowed-to-position multiplier, shrunk: m^(beta), beta fit on train
    +team          x (team projected total / team EWM total)^gamma  (game context)
    +cal           linear recalibration a + b*mean fit on the previous 2 seasons of out-of-sample preds
Distribution, per stat x position on train residuals:
    pois / nb (method-of-moments size) / nb_mle (size by max likelihood)
    scored by ranked probability score over k = 0..K and Brier at lines 0.5, 1.5, 2.5, ... (all lines),
    plus calibration (predicted vs actual hit rate) at each line.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import gammaln
from scipy.stats import nbinom, poisson

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as D  # noqa: E402

warnings.filterwarnings("ignore")

STATS = ["goals", "assists", "points", "shots", "shots_on_goal", "two_point_goals", "ground_balls",
         "caused_turnovers", "turnovers", "saves", "faceoffs_won"]
POS_FOR = {s: ["A", "M", "SSDM", "LSM", "D"] for s in STATS}
POS_FOR["saves"] = ["G"]
POS_FOR["faceoffs_won"] = ["FO"]
POS_FOR["ground_balls"] = ["A", "M", "SSDM", "LSM", "D", "FO"]
HLS = (6, 10, 16, 24)
KS = (0.5, 1, 2, 3, 5, 8, 12, 20, 32)
TEST = [2023, 2024, 2025, 2026]


def ewm_prior(v: pd.Series, key: pd.Series, hl: float) -> pd.Series:
    return v.groupby(key).transform(lambda x: x.shift(1).ewm(halflife=hl, min_periods=1).mean())


def prep():
    P = D.player_rows().copy()
    P = P.sort_values(["player_id", "date", "game_id"]).reset_index(drop=True)
    P["n"] = P.groupby("player_id").cumcount().clip(upper=40)
    P["is_home_f"] = (P.team_id == P.home_team_id).astype(float)
    tg = P.groupby(["game_id", "team_id", "opponent_team_id", "date"])[STATS].sum().reset_index().sort_values("date")
    for s in STATS:
        for h in HLS:
            P[f"{s}_e{h}"] = ewm_prior(P[s], P.player_id, h)
        # team for / opponent against EWM (hl 8) -> projected team total for this game
        f = ewm_prior(tg[s], tg.team_id, 8)
        a = ewm_prior(tg[s], tg.opponent_team_id, 8)
        lg = tg[s].shift(1).rolling(120, min_periods=10).mean()
        tg[f"tp_{s}"] = f.fillna(lg) + a.fillna(lg) - lg
        tg[f"tf_{s}"] = f.fillna(lg)
        tg[f"lg_{s}"] = lg
    P = P.merge(tg[["game_id", "team_id"] + [f"{p}_{s}" for s in STATS for p in ("tp", "tf", "lg")]],
                on=["game_id", "team_id"], how="left")
    # opponent allowed to position (ratio to league), hl 10 team-games
    og = P.groupby(["game_id", "date", "opponent_team_id", "pos"])[STATS].sum().reset_index().sort_values("date")
    for s in STATS:
        e = og.groupby(["opponent_team_id", "pos"])[s].transform(lambda x: x.shift(1).ewm(halflife=10, min_periods=3).mean())
        lg = og.groupby("pos")[s].transform(lambda x: x.shift(1).rolling(200, min_periods=20).mean())
        og[f"oa_{s}"] = (e / lg.replace(0, np.nan)).clip(0.6, 1.6)
    P = P.merge(og[["game_id", "opponent_team_id", "pos"] + [f"oa_{s}" for s in STATS]],
                on=["game_id", "opponent_team_id", "pos"], how="left")
    return P.sort_values(["date", "game_id", "player_id"]).reset_index(drop=True)


def dev(y, m):
    m = np.clip(m, 1e-3, None)
    return np.mean(m - y * np.log(m))


def eb(df, s, h, kmap, prior):
    k = df.pos.map(kmap).fillna(4.0).to_numpy()
    pr = df.pos.map(prior).fillna(np.nanmean(list(prior.values()))).to_numpy()
    e = df[f"{s}_e{h}"].to_numpy()
    e = np.where(np.isnan(e), pr, e)
    n = df.n.to_numpy()
    return (n * e + k * pr) / (n + k)


def fit_eb(tr, s, h):
    prior = tr.groupby("pos")[s].mean().to_dict()
    kmap = {}
    for pos, g in tr.groupby("pos"):
        best = min(KS, key=lambda k: dev(g[s].to_numpy(), eb(g, s, h, {pos: k}, prior)))
        kmap[pos] = best
    return kmap, prior


def nb_logpmf(y, mu, r):
    return (gammaln(y + r) - gammaln(r) - gammaln(y + 1) + r * np.log(r / (r + mu)) + y * np.log(mu / (r + mu)))


def fit_r_mle(y, mu):
    mu = np.clip(mu, 1e-3, None)
    f = lambda lr: -np.sum(nb_logpmf(y, mu, np.exp(lr)))
    res = minimize_scalar(f, bounds=(np.log(0.2), np.log(1e4)), method="bounded")
    return float(np.exp(res.x))


def cdf(k, mu, r):
    mu = np.clip(mu, 1e-3, None)
    if r >= 5e3:
        return poisson.cdf(k, mu)
    return nbinom.cdf(k, r, r / (r + mu))


def score_dist(y, mu, r_arr, K):
    """RPS over 0..K and per-line Brier / calibration at lines 0.5..K-0.5."""
    ks = np.arange(K + 1)
    C = np.stack([cdf(k, mu, r_arr) if np.isscalar(r_arr) else
                  np.array([cdf(k, m_, r_) for m_, r_ in zip(mu, r_arr)]) for k in ks], axis=1) if False else None
    # vectorised over unique r values
    C = np.zeros((len(y), K + 1))
    for r in np.unique(r_arr):
        idx = r_arr == r
        for k in ks:
            C[idx, k] = cdf(k, mu[idx], r)
    obs = (y[:, None] <= ks[None, :]).astype(float)
    rps = np.mean(np.sum((C - obs) ** 2, axis=1))
    lines = []
    for k in range(1, K + 1):  # P(X >= k) = 1 - C[k-1]
        p = 1 - C[:, k - 1]
        hit = (y >= k).astype(float)
        if 0.03 < hit.mean() < 0.97:
            lines.append((k, np.mean((p - hit) ** 2), np.mean((hit.mean() - hit) ** 2), p.mean(), hit.mean()))
    return rps, lines


def run():
    P = prep()
    weekends = sorted(P[P.season.isin(TEST)].weekend.unique())
    summary, calib, store = [], [], {}
    for s in STATS:
        Ps = P[P.pos.isin(POS_FOR[s]) & P[s].notna()].copy()
        if s == "faceoffs_won":
            Ps = Ps[Ps.faceoffs >= 5]  # a real FO game (the specialist was taking draws)
        recs = []
        for w in weekends:
            tr = Ps[(Ps.weekend < w) & (Ps.weekend >= w - 70)]  # ~3 seasons of training rows
            te = Ps[Ps.weekend == w].copy()
            if te.empty or len(tr) < 200:
                continue
            for h in HLS:
                km, pr = fit_eb(tr, s, h)
                te[f"eb{h}"] = eb(te, s, h, km, pr)
                if h == 10:
                    tr_eb = eb(tr, s, h, km, pr)
            # opponent multiplier with exponent beta fit on train (grid)
            oa_tr = tr[f"oa_{s}"].fillna(1.0).to_numpy()
            y_tr = tr[s].to_numpy()
            beta = min((0, .25, .5, .75, 1.0), key=lambda b: dev(y_tr, tr_eb * oa_tr ** b))
            te["opp"] = te.eb10 * te[f"oa_{s}"].fillna(1.0) ** beta
            # team context: projected team total vs team's own EWM total
            ctx_tr = (tr[f"tp_{s}"] / tr[f"tf_{s}"]).replace([np.inf, -np.inf], np.nan).fillna(1).clip(.7, 1.4).to_numpy()
            gam = min((0, .25, .5, .75, 1.0), key=lambda g: dev(y_tr, tr_eb * oa_tr ** beta * ctx_tr ** g))
            ctx_te = (te[f"tp_{s}"] / te[f"tf_{s}"]).replace([np.inf, -np.inf], np.nan).fillna(1).clip(.7, 1.4)
            te["opp_team"] = te.opp * ctx_te ** gam
            te["beta"], te["gamma"] = beta, gam
            recs.append(te)
        R = pd.concat(recs)
        # calibration: a + b*mean, fit on out-of-sample preds from earlier weekends (>= 20 weekends back data)
        R = R.sort_values("weekend")
        R["cal"] = np.nan
        for w in R.weekend.unique():
            past = R[R.weekend < w]
            past = past[past.weekend >= w - 50]
            cur = R.weekend == w
            if len(past) < 300:
                R.loc[cur, "cal"] = R.loc[cur, "opp_team"]
                continue
            x, y = past.opp_team.to_numpy(), past[s].to_numpy()
            b = np.clip(np.cov(x, y)[0, 1] / np.var(x), 0.6, 1.3)
            a = y.mean() - b * x.mean()
            R.loc[cur, "cal"] = np.clip(a + b * R.loc[cur, "opp_team"], 0.01, None)
        R = R[R.season.isin(TEST)]
        y = R[s].to_numpy()
        for m in [f"eb{h}" for h in HLS] + ["opp", "team_ewm8", "opp_team", "cal"]:
            if m == "team_ewm8":
                mu = R[f"{s}_e10"].fillna(R[f"eb10"]).to_numpy()  # naive ewm for reference
            else:
                mu = R[m].to_numpy()
            summary.append(dict(stat=s, method=m, n=len(R), mae=np.mean(np.abs(mu - y)), dev=dev(y, mu),
                                bias=np.mean(mu - y), corr=np.corrcoef(mu, y)[0, 1]))
        print(f"{s}: beta {R.beta.mean():.2f} gamma {R.gamma.mean():.2f}", flush=True)
        store[s] = R
    S = pd.DataFrame(summary)
    pd.set_option("display.width", 250)
    print("\nPoisson deviance-like loss (lower better):")
    print(S.pivot(index="stat", columns="method", values="dev").round(4).to_string())
    print("\nMAE:")
    print(S.pivot(index="stat", columns="method", values="mae").round(4).to_string())
    print("\nbias:")
    print(S.pivot(index="stat", columns="method", values="bias").round(4).to_string())
    S.to_csv(D.OUT / "player_v2_means.csv", index=False)

    # ---------------- distributions on the best mean ('cal'), dispersion fit on prior weekends
    drows = []
    for s, R in store.items():
        K = {"saves": 25, "faceoffs_won": 25, "shots": 12, "ground_balls": 12, "points": 10}.get(s, 8)
        R = R.sort_values("weekend").copy()
        for meth in ("pois", "nb_mom", "nb_mle", "nb_mle_pos"):
            r_arr = np.full(len(R), 1e4)
            for w in R.weekend.unique():
                past = R[(R.weekend < w) & (R.weekend >= w - 50)]
                cur = (R.weekend == w).to_numpy()
                if meth == "pois" or len(past) < 200:
                    continue
                if meth == "nb_mom":
                    mu = np.clip(past.cal.to_numpy(), 1e-3, None)
                    ex = ((past[s] - mu) ** 2 - mu).sum() / (mu ** 2).sum()
                    r_arr[cur] = 1e4 if ex <= 1e-4 else min(1 / ex, 1e4)
                elif meth == "nb_mle":
                    r_arr[cur] = fit_r_mle(past[s].to_numpy(), past.cal.to_numpy())
                else:
                    for pos in R.loc[cur, "pos"].unique():
                        pp = past[past.pos == pos]
                        rr = fit_r_mle(pp[s].to_numpy(), pp.cal.to_numpy()) if len(pp) > 100 else \
                            fit_r_mle(past[s].to_numpy(), past.cal.to_numpy())
                        r_arr[cur & (R.pos == pos).to_numpy()] = rr
            R[f"r_{meth}"] = np.round(r_arr, 3)
            T = R[R.season.isin(TEST)]
            rps, lines = score_dist(T[s].to_numpy(), T.cal.to_numpy(), T[f"r_{meth}"].to_numpy(), K)
            bri = np.mean([l[1] for l in lines])
            bas = np.mean([l[2] for l in lines])
            cal_err = np.mean([abs(l[3] - l[4]) for l in lines])
            drows.append(dict(stat=s, dist=meth, rps=rps, mean_line_brier=bri, base_brier=bas, mean_abs_calib=cal_err,
                              r_median=float(np.median(T[f"r_{meth}"]))))
            if meth == "nb_mle_pos":
                for l in lines:
                    calib.append(dict(stat=s, line=l[0] - 0.5, pred=l[3], hit=l[4], brier=l[1], base=l[2]))
        store[s] = R
    DS = pd.DataFrame(drows)
    print("\nDistribution choice (on calibrated mean):")
    print(DS.round(4).to_string(index=False))
    C = pd.DataFrame(calib)
    print("\nCalibration by line (nb_mle_pos):")
    print(C.round(3).to_string(index=False))
    DS.to_csv(D.OUT / "player_v2_dist.csv", index=False)
    C.to_csv(D.OUT / "player_v2_calib.csv", index=False)
    pd.concat([R.assign(stat=s)[["game_id", "player_id", "team_id", "season", "weekend", "pos", "stat", s,
                                 "eb10", "opp", "opp_team", "cal", "r_nb_mle_pos"]].rename(columns={s: "y"})
               for s, R in store.items()]).to_parquet(D.OUT / "player_v2_preds.parquet", index=False)


if __name__ == "__main__":
    run()
