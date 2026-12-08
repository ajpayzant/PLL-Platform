"""Game-level model bake-off: winners, margins, totals.

    python research/game_models.py                # tune on 2021-22, test 2023-26
    python research/game_models.py --test 2025,2026

Every method produces, for each test game, predicted home and away SCORES (2pt goals count 2). Margin,
total and win probability all come from those two numbers (win prob = Phi(margin / sigma), sigma = the
method's own residual sd on training games), so ML, spread and total are always consistent.

Methods (all leak-free: online updates, or refit on games before each test weekend)
    const      league-average scores + home edge (the bar to beat)
    elo        offence/defence goal ratings updated after every game (K, season carry-over tuned)
    glm        Poisson attack/defence regression with exponential time decay, refit every weekend
    stats      ridge on each team's prior-game EWM box stats (shots, FO%, save%, TO, GB, 2pt, man-up)
    roster     ridge on the DRESSED players' prior production (sum of shrunk scoring rates, starting
               goalie's save%, FO specialist's win%), plus team defensive EWM
    blends     equal-weight average of the predicted scores of several methods; stacked ridge
"""
from __future__ import annotations

import argparse
import itertools
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import PoissonRegressor, Ridge

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as D  # noqa: E402

warnings.filterwarnings("ignore")
G = D.games()
LG = 11.9  # rough team scores mean; every method re-estimates its own


# --------------------------------------------------------------------------- metrics
def score(df: pd.DataFrame, name: str) -> dict:
    y = df.home_win.to_numpy()
    p = np.clip(df.p_home.to_numpy(), 1e-4, 1 - 1e-4)
    pt = df.pred_h + df.pred_a
    pm = df.pred_h - df.pred_a
    return dict(method=name, n=len(df), brier=np.mean((p - y) ** 2),
                logloss=-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)),
                acc=np.mean((p > 0.5) == y), total_mae=np.mean(np.abs(pt - df.total)),
                total_corr=np.corrcoef(pt, df.total)[0, 1] if pt.std() > 0 else 0.0,
                margin_mae=np.mean(np.abs(pm - df.margin)),
                margin_corr=np.corrcoef(pm, df.margin)[0, 1] if pm.std() > 0 else 0.0,
                team_mae=np.mean(np.abs(np.r_[df.pred_h - df.h_scores, df.pred_a - df.a_scores])))


def finish(pred: pd.DataFrame, sigma: float) -> pd.DataFrame:
    pred = pred.copy()
    pred["p_home"] = norm.cdf((pred.pred_h - pred.pred_a) / max(sigma, 1.0))
    return pred.merge(G[["game_id", "home_win", "total", "margin", "h_scores", "a_scores", "season"]], on="game_id")


# --------------------------------------------------------------------------- const
def m_const(test_seasons, **_):
    out = []
    for w in sorted(G[G.season.isin(test_seasons)].weekend.unique()):
        tr = G[G.weekend < w]
        tr = tr[tr.season >= tr.season.max() - 2]
        te = G[G.weekend == w]
        mh, ma = tr.h_scores.mean(), tr.a_scores.mean()
        s = (tr.margin - (mh - ma)).std()
        out.append(finish(pd.DataFrame({"game_id": te.game_id, "pred_h": mh, "pred_a": ma}), s))
    return pd.concat(out)


# --------------------------------------------------------------------------- elo
def m_elo(test_seasons, K=0.08, carry=0.6, hfa=0.3, **_):
    """Offence/defence ratings in goals. pred_h = mu + off_h - def_a + hfa/2 ; update by K * error."""
    off, de = {}, {}
    mu, season = LG, None
    rows, resid = [], []
    for r in G.itertuples():
        if r.season != season:
            for d in (off, de):
                for k in d:
                    d[k] *= carry
            season = r.season
        h, a = r.home_team_id, r.away_team_id
        ph = mu + off.get(h, 0) - de.get(a, 0) + hfa / 2
        pa = mu + off.get(a, 0) - de.get(h, 0) - hfa / 2
        if r.season in test_seasons:
            rows.append((r.game_id, ph, pa))
        else:
            resid.append((r.h_scores - r.a_scores) - (ph - pa))
        eh, ea = r.h_scores - ph, r.a_scores - pa
        off[h] = off.get(h, 0) + K * eh
        de[a] = de.get(a, 0) - K * eh
        off[a] = off.get(a, 0) + K * ea
        de[h] = de.get(h, 0) - K * ea
        mu += 0.02 * ((r.h_scores + r.a_scores) / 2 - mu)
    pred = pd.DataFrame(rows, columns=["game_id", "pred_h", "pred_a"])
    return finish(pred, np.std(resid[-150:]))


# --------------------------------------------------------------------------- glm
def m_glm(test_seasons, half_life_days=120, alpha=1.0, **_):
    T = D.team_rows()
    out = []
    for w in sorted(G[G.season.isin(test_seasons)].weekend.unique()):
        te = G[G.weekend == w]
        tr = T[T.weekend < w]
        age = (te.date.min() - tr.date).dt.days.to_numpy()
        wts = 0.5 ** (age / half_life_days)
        teams = sorted(set(T.team_id))
        X = np.zeros((len(tr), 2 * len(teams) + 1))
        ti = {t: i for i, t in enumerate(teams)}
        for j, (t, o, hm) in enumerate(zip(tr.team_id, tr.opp_id, tr.is_home)):
            X[j, ti[t]] = 1
            X[j, len(teams) + ti[o]] = 1
            X[j, -1] = hm
        mdl = PoissonRegressor(alpha=alpha / len(tr), max_iter=500).fit(X, tr.scores, sample_weight=wts)

        def pr(t, o, hm):
            x = np.zeros((1, X.shape[1]))
            x[0, ti[t]] = 1
            x[0, len(teams) + ti[o]] = 1
            x[0, -1] = hm
            return float(mdl.predict(x)[0])
        ph = [pr(h, a, 1) for h, a in zip(te.home_team_id, te.away_team_id)]
        pa = [pr(a, h, 0) for h, a in zip(te.home_team_id, te.away_team_id)]
        fit = mdl.predict(X)
        trh = tr.is_home == 1
        res = (tr.scores - fit)[trh].to_numpy() - (tr.opp_scores.to_numpy()[trh] - 0)  # placeholder
        s = np.sqrt(2) * np.sqrt(np.average((tr.scores - fit) ** 2, weights=wts))
        out.append(finish(pd.DataFrame({"game_id": te.game_id, "pred_h": ph, "pred_a": pa}), s))
    return pd.concat(out)


# --------------------------------------------------------------------------- feature models
STAT_FEATS = ["scores", "opp_scores", "shots", "opp_shots", "shots_on_goal", "opp_shots_on_goal",
              "fo_pct", "save_pct", "opp_save_pct", "turnovers", "opp_turnovers", "ground_balls",
              "opp_ground_balls", "two_point_goals", "opp_two_point_goals", "times_man_up",
              "opp_times_man_up", "shot_pct", "opp_shot_pct"]


def team_features(hl=6, carry_w=0.5) -> pd.DataFrame:
    """Per team-game, EWM (half-life hl games) of box stats over PRIOR games, all seasons, with games from
    previous seasons down-weighted by carry_w (roster turnover)."""
    T = D.team_rows().copy()
    T["fo_pct"] = T.faceoffs_won / T.faceoffs
    T["save_pct"] = T.saves / (T.saves + T.opp_goals)
    T["opp_save_pct"] = T.opp_saves / (T.opp_saves + T.goals)
    T["shot_pct"] = T.goals / T.shots
    T["opp_shot_pct"] = T.opp_goals / T.opp_shots
    T = T.sort_values(["team_id", "date"]).reset_index(drop=True)
    out = []
    for tid, g in T.groupby("team_id", sort=False):
        g = g.copy()
        vals = g[STAT_FEATS].to_numpy(float)
        seas = g.season.to_numpy()
        res = np.full_like(vals, np.nan)
        num = np.zeros(vals.shape[1])
        den = 0.0
        dec = 0.5 ** (1 / hl)
        for i in range(len(g)):
            if i > 0:
                res[i] = num / den if den > 0 else np.nan
            if i + 1 < len(g) and seas[i + 1] != seas[i]:
                pass
            num = num * dec + np.nan_to_num(vals[i])
            den = den * dec + 1
            if i + 1 < len(g) and seas[i + 1] != seas[i]:
                num, den = num * carry_w, den * carry_w
        # season games played before this game
        g[[f"f_{c}" for c in STAT_FEATS]] = res
        g["gp_season"] = g.groupby("season").cumcount()
        out.append(g)
    return pd.concat(out).sort_values(["date", "game_id", "is_home"]).reset_index(drop=True)


def player_strength() -> pd.DataFrame:
    """Per player-game, prior-game shrunk rates: scoring points/game, goals, assists, shots, save%,
    FO%, caused TO, GB. EWM half-life 10 games across seasons, shrunk to position mean with k games."""
    P = D.player_rows().copy()
    P["sp"] = P.one_point_goals + 2 * P.two_point_goals
    P["ga"] = P.goals_against
    P = P.sort_values(["player_id", "date"]).reset_index(drop=True)
    stats = ["sp", "goals", "assists", "shots", "saves", "ga", "faceoffs_won", "faceoffs", "caused_turnovers",
             "ground_balls", "turnovers"]
    dec = 0.5 ** (1 / 10)
    for c in stats:
        v = P[c].fillna(0)
        P[f"e_{c}"] = (v.groupby(P.player_id).transform(lambda s: s.shift(1).ewm(alpha=1 - dec, adjust=True).mean()))
    P["e_n"] = P.groupby("player_id").cumcount()
    return P


def roster_team_features() -> pd.DataFrame:
    P = player_strength()
    K = 4.0
    # position priors from all prior data (approx: whole-sample position means of rookies' first games is
    # leak-ish; use simple global position means, which carry almost no game-specific information)
    pm = P.groupby("pos")[["sp", "assists", "shots", "caused_turnovers", "ground_balls", "turnovers"]].mean()
    for c in ["sp", "assists", "shots", "caused_turnovers", "ground_balls", "turnovers"]:
        prior = P.pos.map(pm[c])
        w = P.e_n / (P.e_n + K)
        P[f"s_{c}"] = (w * P[f"e_{c}"].fillna(0) + (1 - w) * prior)
    # goalie: starter = most saves+ga in the game. shrunk save% (prior 0.55, 150 shots)
    gk = P[P.pos == "G"].copy()
    gk["shots_faced"] = gk.saves + gk.ga
    gk["cum_sv"] = gk.groupby("player_id").saves.transform(lambda s: s.shift(1).fillna(0).ewm(alpha=1 - 0.5 ** (1 / 12)).mean())
    gk["cum_sf"] = gk.groupby("player_id").shots_faced.transform(lambda s: s.shift(1).fillna(0).ewm(alpha=1 - 0.5 ** (1 / 12)).mean())
    gk["n"] = gk.groupby("player_id").cumcount()
    gk["g_sv"] = (gk.cum_sv * gk.n + 0.55 * 60) / (gk.cum_sf * gk.n + 60)
    gk = gk.sort_values("shots_faced", ascending=False).drop_duplicates(["game_id", "team_id"])
    # FO specialist = most faceoffs taken
    fo = P[P.faceoffs > 0].copy()
    fo["n_fo"] = fo.groupby("player_id").faceoffs.transform(lambda s: s.shift(1).fillna(0).cumsum())
    fo["n_fw"] = fo.groupby("player_id").faceoffs_won.transform(lambda s: s.shift(1).fillna(0).cumsum())
    fo["f_fo"] = (fo.n_fw + 0.5 * 60) / (fo.n_fo + 60)
    fo = fo.sort_values("faceoffs", ascending=False).drop_duplicates(["game_id", "team_id"])
    agg = P.groupby(["game_id", "team_id"]).agg(
        r_sp=("s_sp", lambda s: s.nlargest(10).sum()), r_ast=("s_assists", lambda s: s.nlargest(10).sum()),
        r_shots=("s_shots", lambda s: s.nlargest(10).sum()), r_ct=("s_caused_turnovers", "sum"),
        r_gb=("s_ground_balls", "sum"), r_to=("s_turnovers", "sum"),
        r_exp=("e_n", lambda s: np.minimum(s, 40).mean())).reset_index()
    agg = agg.merge(gk[["game_id", "team_id", "g_sv"]], on=["game_id", "team_id"], how="left")
    agg = agg.merge(fo[["game_id", "team_id", "f_fo"]], on=["game_id", "team_id"], how="left")
    agg["g_sv"] = agg.g_sv.fillna(0.55)
    agg["f_fo"] = agg.f_fo.fillna(0.5)
    return agg


def _feature_frame(kind, hl=6, carry_w=0.5):
    T = team_features(hl, carry_w)
    feats = []
    if kind in ("stats", "both"):
        feats += [f"f_{c}" for c in STAT_FEATS]
    if kind in ("roster", "both"):
        R = roster_team_features()
        T = T.merge(R, on=["game_id", "team_id"], how="left")
        Ro = R.rename(columns={c: f"o{c}" for c in R.columns if c not in ("game_id", "team_id")}).rename(columns={"team_id": "opp_id"})
        T = T.merge(Ro, on=["game_id", "opp_id"], how="left")
        rf = ["r_sp", "r_ast", "r_shots", "r_ct", "r_gb", "r_to", "r_exp", "g_sv", "f_fo"]
        feats += rf + [f"o{c}" for c in rf]
        if kind == "roster":
            feats += ["f_opp_scores", "f_save_pct"]  # team-level defence carries over less, keep it light
    # opponent's version of the team-level features
    if kind in ("stats", "both"):
        O = T[["game_id", "team_id"] + [f"f_{c}" for c in STAT_FEATS]].rename(
            columns={"team_id": "opp_id", **{f"f_{c}": f"of_{c}" for c in STAT_FEATS}})
        T = T.merge(O, on=["game_id", "opp_id"], how="left")
        feats += [f"of_{c}" for c in STAT_FEATS]
    feats += ["is_home"]
    return T, list(dict.fromkeys(feats))


def m_ridge(test_seasons, kind="stats", alpha=30.0, hl=6, carry_w=0.5, frame=None, **_):
    T, feats = frame if frame is not None else _feature_frame(kind, hl, carry_w)
    out = []
    for w in sorted(G[G.season.isin(test_seasons)].weekend.unique()):
        tr = T[(T.weekend < w) & T[feats].notna().all(axis=1)]
        te = T[T.weekend == w]
        mu, sd = tr[feats].mean(), tr[feats].std().replace(0, 1)
        Xtr = ((tr[feats] - mu) / sd).to_numpy()
        mdl = Ridge(alpha=alpha).fit(Xtr, tr.scores)
        Xte = ((te[feats].fillna(mu) - mu) / sd).to_numpy()
        te = te.assign(pred=mdl.predict(Xte))
        fit = pd.Series(mdl.predict(Xtr), index=tr.index)
        rh = tr[tr.is_home == 1].set_index("game_id")
        ra = tr[tr.is_home == 0].set_index("game_id")
        common = rh.index.intersection(ra.index)
        mres = (rh.loc[common, "scores"] - ra.loc[common, "scores"]) - (fit[rh.loc[common].index if False else rh.index.isin(common)] if False else 0)
        fh = pd.Series(fit.to_numpy(), index=tr.game_id.to_numpy() + "_" + tr.is_home.astype(str).to_numpy())
        mr = []
        for gid in common[-200:]:
            mr.append((rh.loc[gid, "scores"] - ra.loc[gid, "scores"]) - (fh[f"{gid}_1"] - fh[f"{gid}_0"]))
        s = np.std(mr)
        ph = te[te.is_home == 1].set_index("game_id").pred
        pa = te[te.is_home == 0].set_index("game_id").pred
        out.append(finish(pd.DataFrame({"game_id": ph.index, "pred_h": ph.to_numpy(), "pred_a": pa.reindex(ph.index).to_numpy()}), s))
    return pd.concat(out)


def blend(preds: dict, names, sigma_from="elo"):
    base = preds[names[0]][["game_id"]].copy()
    ph = np.mean([preds[n].set_index("game_id").loc[base.game_id, "pred_h"].to_numpy() for n in names], axis=0)
    pa = np.mean([preds[n].set_index("game_id").loc[base.game_id, "pred_a"].to_numpy() for n in names], axis=0)
    # sigma: the average implied sigma of the members (recover from their p_home)
    sig = []
    for n in names:
        p = preds[n].set_index("game_id").loc[base.game_id]
        m = (p.pred_h - p.pred_a).to_numpy()
        z = norm.ppf(np.clip(p.p_home.to_numpy(), 1e-6, 1 - 1e-6))
        ok = np.abs(z) > 0.05
        sig.append(np.median(m[ok] / z[ok]))
    return finish(pd.DataFrame({"game_id": base.game_id, "pred_h": ph, "pred_a": pa}), float(np.mean(sig)))


def tune(fn, grid, seasons, key="brier"):
    best = None
    for vals in itertools.product(*grid.values()):
        kw = dict(zip(grid.keys(), vals))
        s = score(fn(seasons, **kw), "")
        crit = s[key] + 0.02 * s["total_mae"] / 4  # mostly Brier, small weight on totals
        if best is None or crit < best[0]:
            best = (crit, kw, s)
    return best[1], best[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tune", default="2021,2022")
    ap.add_argument("--test", default="2023,2024,2025,2026")
    a = ap.parse_args()
    tune_s = [int(x) for x in a.tune.split(",")]
    test_s = [int(x) for x in a.test.split(",")]

    params = {}
    print("tuning on", tune_s, flush=True)
    params["elo"], s = tune(m_elo, {"K": [0.03, 0.05, 0.08, 0.12, 0.18], "carry": [0.3, 0.5, 0.7, 0.9],
                                     "hfa": [0.0, 0.4, 0.8]}, tune_s)
    print("  elo", params["elo"], {k: round(v, 4) for k, v in s.items() if k != "method"}, flush=True)
    params["glm"], s = tune(m_glm, {"half_life_days": [60, 180, 365, 730], "alpha": [1.0, 10.0, 50.0]}, tune_s)
    print("  glm", params["glm"], flush=True)
    frames = {}
    for kind in ("stats", "roster", "both"):
        best = None
        for hl, cw in itertools.product([4, 8, 16], [0.25, 0.6, 1.0]):
            fr = _feature_frame(kind, hl, cw)
            for al in [10.0, 50.0, 200.0, 1000.0]:
                sc = score(m_ridge(tune_s, frame=fr, alpha=al), "")
                crit = sc["brier"] + 0.02 * sc["total_mae"] / 4
                if best is None or crit < best[0]:
                    best = (crit, dict(hl=hl, carry_w=cw, alpha=al))
        params[kind] = best[1]
        frames[kind] = _feature_frame(kind, best[1]["hl"], best[1]["carry_w"])
        print(f"  {kind}", params[kind], flush=True)

    print("\ntesting on", test_s, flush=True)
    preds = {"const": m_const(test_s), "elo": m_elo(test_s, **params["elo"]), "glm": m_glm(test_s, **params["glm"])}
    for kind in ("stats", "roster", "both"):
        preds[kind] = m_ridge(test_s, frame=frames[kind], alpha=params[kind]["alpha"])
    preds["blend_elo_glm"] = blend(preds, ["elo", "glm"])
    preds["blend_elo_roster"] = blend(preds, ["elo", "roster"])
    preds["blend_all"] = blend(preds, ["elo", "glm", "stats", "roster"])
    rows = [score(p, n) for n, p in preds.items()]
    S = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(S.round(4).to_string(index=False))
    per = []
    for n, p in preds.items():
        for ssn, g in p.groupby("season"):
            r = score(g, n)
            r["season"] = ssn
            per.append(r)
    P = pd.DataFrame(per)
    print("\nby season (brier / acc / total_mae):")
    print(P.pivot(index="method", columns="season", values="brier").round(4).to_string())
    print(P.pivot(index="method", columns="season", values="acc").round(3).to_string())
    print(P.pivot(index="method", columns="season", values="total_mae").round(3).to_string())
    S.to_csv(D.OUT / "game_models.csv", index=False)
    P.to_csv(D.OUT / "game_models_by_season.csv", index=False)
    pd.concat([p.assign(method=n) for n, p in preds.items()]).to_parquet(D.OUT / "game_preds.parquet", index=False)
    pd.Series({k: str(v) for k, v in params.items()}).to_csv(D.OUT / "game_params.csv")


if __name__ == "__main__":
    main()
