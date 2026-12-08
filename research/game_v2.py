"""Lean game models built on the signals that held up in screen.py (shot share above all).

    python research/game_v2.py

Each model predicts the home margin and the game total with a FEW parameters, refit on all games before
each test weekend (expanding window, 2019+), and turns the margin into a win probability with a normal
whose sd is the training residual sd. Tested on every season 2022-2026 separately so a model that only
works in one era is visible.

Signals (all from games before the test weekend)
    ss      team shot share EWM (half-life 4 games, previous seasons carried at weight 0.5), home - away
    ss_pl   ROSTER shot share: sum over the dressed players of their shrunk shots/game for the team, vs the
            same for the opponent  -> share; follows players across teams and handles lineup changes
    net     team score-margin EWM, home - away
    fo      FO specialist shrunk win%, home - away
    gk      starting goalie shrunk save%, home - away
    pace    EWM of (shots + opponent shots) per game, home + away  (for the total)
    dfn     EWM of scores allowed, home + away                         (for the total)
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import Ridge

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as D  # noqa: E402
import game_models as M  # noqa: E402

warnings.filterwarnings("ignore")
G = D.games()


def roster_shots() -> pd.DataFrame:
    """Per team-game: sum of the dressed players' shrunk prior shots/game (all positions), and shots
    allowed by the team's defenders proxy is not available per player, so defence stays team-level."""
    P = D.player_rows().sort_values(["player_id", "date"]).copy()
    P["n"] = P.groupby("player_id").cumcount()
    P["e_shots"] = P.groupby("player_id").shots.transform(lambda s: s.shift(1).ewm(halflife=10, min_periods=1).mean())
    prior = P.groupby("pos").shots.transform("mean")
    k = 3.0
    P["s_shots"] = (np.minimum(P.n, 30) * P.e_shots.fillna(prior) + k * prior) / (np.minimum(P.n, 30) + k)
    # goalie and FO
    gk = P[P.pos == "G"].copy()
    gk["sf"] = gk.saves + gk.goals_against
    gk["cs"] = gk.groupby("player_id").saves.transform(lambda s: s.shift(1).fillna(0).cumsum())
    gk["cf"] = gk.groupby("player_id").sf.transform(lambda s: s.shift(1).fillna(0).cumsum())
    gk["gk"] = (gk.cs + 0.55 * 150) / (gk.cf + 150)
    gk = gk.sort_values("sf", ascending=False).drop_duplicates(["game_id", "team_id"])[["game_id", "team_id", "gk"]]
    fo = P[P.faceoffs > 0].copy()
    fo["cw"] = fo.groupby("player_id").faceoffs_won.transform(lambda s: s.shift(1).fillna(0).cumsum())
    fo["cf"] = fo.groupby("player_id").faceoffs.transform(lambda s: s.shift(1).fillna(0).cumsum())
    fo["fo"] = (fo.cw + 0.5 * 100) / (fo.cf + 100)
    fo = fo.sort_values("faceoffs", ascending=False).drop_duplicates(["game_id", "team_id"])[["game_id", "team_id", "fo"]]
    R = P.groupby(["game_id", "team_id"]).s_shots.sum().rename("r_shots").reset_index()
    return R.merge(gk, on=["game_id", "team_id"], how="left").merge(fo, on=["game_id", "team_id"], how="left")


def game_frame(hl=4, carry=0.5) -> pd.DataFrame:
    T = M.team_features(hl, carry)
    T["ss"] = T.f_shots / (T.f_shots + T.f_opp_shots)
    T["net"] = T.f_scores - T.f_opp_scores
    T["pace"] = T.f_shots + T.f_opp_shots
    T["dfn"] = T.f_opp_scores
    T["off"] = T.f_scores
    T = T.merge(roster_shots(), on=["game_id", "team_id"], how="left")
    # opponent shots allowed EWM, for the roster share denominator
    T["opp_allow"] = T.f_opp_shots
    h = T[T.is_home == 1].set_index("game_id")
    a = T[T.is_home == 0].set_index("game_id")
    F = pd.DataFrame(index=h.index)
    F["ss"] = h.ss - a.ss
    # roster shot share: own dressed shooters vs opponent's dressed shooters, each tempered by the other
    # side's shots-allowed tendency
    rh = 0.5 * h.r_shots + 0.5 * a.opp_allow
    ra = 0.5 * a.r_shots + 0.5 * h.opp_allow
    F["ss_pl"] = rh / (rh + ra) - 0.5
    F["net"] = h.net - a.net
    F["fo"] = h.fo.fillna(0.5) - a.fo.fillna(0.5)
    F["gk"] = h.gk.fillna(0.55) - a.gk.fillna(0.55)
    F["pace"] = h.pace + a.pace
    F["dfn"] = h.dfn + a.dfn
    F["off"] = h.off + a.off
    F["r_tot"] = rh + ra
    F = F.join(G.set_index("game_id")[["season", "weekend", "date", "margin", "total", "home_win", "is_post",
                                        "h_scores", "a_scores"]])
    return F.reset_index()


SPECS = {
    "home_only": ([], []),
    "ss": (["ss"], ["pace", "dfn"]),
    "ss_pl": (["ss_pl"], ["r_tot", "dfn"]),
    "ss+ss_pl": (["ss", "ss_pl"], ["pace", "r_tot", "dfn"]),
    "ss+ss_pl+fo+gk": (["ss", "ss_pl", "fo", "gk"], ["pace", "r_tot", "dfn"]),
    "ss+net": (["ss", "net"], ["pace", "dfn", "off"]),
    "all": (["ss", "ss_pl", "net", "fo", "gk"], ["pace", "r_tot", "dfn", "off"]),
}


def run_spec(F, mf, tf, test_seasons, alpha=5.0, train_from=2019):
    out = []
    for w in sorted(F[F.season.isin(test_seasons)].weekend.unique()):
        tr = F[(F.weekend < w) & (F.season >= train_from)].dropna(subset=mf + tf + ["margin"])
        te = F[F.weekend == w].copy()
        # margin
        if mf:
            mu, sd = tr[mf].mean(), tr[mf].std().replace(0, 1)
            rm = Ridge(alpha=alpha).fit((tr[mf] - mu) / sd, tr.margin)
            te["pm"] = rm.predict((te[mf].fillna(mu) - mu) / sd)
            res = tr.margin - rm.predict((tr[mf] - mu) / sd)
        else:
            te["pm"] = tr.margin.mean()
            res = tr.margin - tr.margin.mean()
        # total: recent league level + deviations (the league scoring level drifts by season)
        lvl = tr.sort_values("date").total.tail(60).mean()
        if tf:
            mu2, sd2 = tr[tf].mean(), tr[tf].std().replace(0, 1)
            rt = Ridge(alpha=alpha * 4).fit((tr[tf] - mu2) / sd2, tr.total - tr.total.mean())
            te["pt"] = lvl + rt.predict((te[tf].fillna(mu2) - mu2) / sd2)
        else:
            te["pt"] = lvl
        sig = res.tail(250).std()
        te["p_home"] = norm.cdf(te.pm / sig)
        te["pred_h"] = (te.pt + te.pm) / 2
        te["pred_a"] = (te.pt - te.pm) / 2
        out.append(te)
    return pd.concat(out)


def main():
    rows = []
    preds = {}
    test = [2022, 2023, 2024, 2025, 2026]
    for hl, carry in [(4, 0.5), (8, 0.5)]:
        F = game_frame(hl, carry)
        for name, (mf, tf) in SPECS.items():
            for alpha in (5.0, 50.0):
                p = run_spec(F, mf, tf, test, alpha)
                key = f"{name}|hl{hl}|a{int(alpha)}"
                preds[key] = p
                s = M.score(p, key)
                by = p.groupby("season").apply(lambda g: np.mean((g.p_home - g.home_win) ** 2))
                acc = p.groupby("season").apply(lambda g: np.mean((g.p_home > .5) == g.home_win))
                s.update({f"b{k}": v for k, v in by.items()})
                s.update({f"acc{k}": v for k, v in acc.items()})
                rows.append(s)
    S = pd.DataFrame(rows).sort_values("brier")
    pd.set_option("display.width", 300)
    cols = ["method", "n", "brier", "logloss", "acc", "total_mae", "margin_mae", "margin_corr"] + \
           [f"b{y}" for y in test] + [f"acc{y}" for y in test]
    print(S[cols].round(4).to_string(index=False))
    S.to_csv(D.OUT / "game_v2.csv", index=False)
    pd.concat([p.assign(method=k) for k, p in preds.items()]).to_parquet(D.OUT / "game_v2_preds.parquet", index=False)


if __name__ == "__main__":
    main()
