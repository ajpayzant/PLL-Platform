"""Walk-forward backtest of model/pll_model.py, the exact code path the apps will call.

    python research/backtest.py                     # 2023-2026 regular + playoffs
    python research/backtest.py --seasons 2026 --sims 4000

For every weekend: fit on games strictly before it, project each game with the players who actually
dressed (and the goalie who actually started), and record game and player predictions. Scored against:
    games    coin flip / league-average total; and the old engine's numbers where available
             (old engine comparison removed with the old engine)
    players  each player's own EWM (half-life 8), the naive baseline the old engine lost to
Writes research/backtests/v2_<tag>_{games,players}.parquet and v2_<tag>_summary.csv.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pll import model as M  # noqa: E402

OUT = ROOT / "research" / "backtests"   # gitignored run outputs
PROPS = ["goals", "assists", "points", "shots", "shots_on_goal", "two_point_goals", "ground_balls",
         "caused_turnovers", "turnovers", "saves", "faceoffs_won"]
KMAX = 30


def _prep():
    data = M.load_data()
    g, T, P = data
    P = P.sort_values(["player_id", "date"]).copy()
    for s in PROPS:
        P[f"naive_{s}"] = P.groupby("player_id")[s].transform(lambda x: x.shift(1).ewm(halflife=8, min_periods=1).mean())
    return data, g, P


def _worker(args):
    weekends, n_sims = args
    data, g, P = _prep()
    return _run_weekends(data, g, P, weekends, n_sims)


def run(seasons, n_sims, tag, workers=1):
    data, g, P = _prep()
    weekends = sorted(g[g.season.isin(seasons)].weekend.unique())
    if workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        chunks = [weekends[i::workers] for i in range(workers)]
        games, players = [], []
        with ProcessPoolExecutor(workers) as ex:
            for gs, ps in ex.map(_worker, [(c, n_sims) for c in chunks]):
                games += gs
                players += ps
    else:
        games, players = _run_weekends(data, g, P, weekends, n_sims)
    G, Pp = pd.DataFrame(games).sort_values(["weekend", "game_id"]), pd.DataFrame(players)
    OUT.mkdir(exist_ok=True)
    G.to_parquet(OUT / f"v2_{tag}_games.parquet", index=False)
    Pp.to_parquet(OUT / f"v2_{tag}_players.parquet", index=False)
    return summarize(G, Pp, tag)


def _run_weekends(data, g, P, weekends, n_sims):
    games, players = [], []
    t0 = time.time()
    for wi, w in enumerate(weekends):
        wg = g[g.weekend == w]
        try:
            model = M.PLLModel(data=data, n_sims=n_sims).fit(as_of=str(wg.date.min().date()))
        except ValueError as e:   # not enough history yet (start of 2020)
            print(f"  weekend {wi + 1}: skipped ({e})", flush=True)
            continue
        for r in wg.itertuples():
            gp_ = P[P.game_id == r.game_id]
            hp = gp_[gp_.team_id == r.home_team_id]
            ap = gp_[gp_.team_id == r.away_team_id]
            gk = gp_[gp_.pos == "G"].assign(sf=lambda d: d.saves.fillna(0) + d.goals_against.fillna(0))
            hg = gk[gk.team_id == r.home_team_id].sort_values("sf").player_id.tail(1).tolist()
            ag = gk[gk.team_id == r.away_team_id].sort_values("sf").player_id.tail(1).tolist()
            pr = model.project(r.home_team_id, r.away_team_id, str(r.date.date()),
                               hp.player_id.tolist(), ap.player_id.tolist(),
                               hg[0] if hg else None, ag[0] if ag else None,
                               positions=dict(zip(gp_.player_id.astype(str), gp_.pos)),
                               playoff=(r.competition_type == "post"))
            games.append(dict(season=r.season, weekend=w, game_id=r.game_id, home=r.home_team_id, away=r.away_team_id,
                              p_home=pr.home_win_prob, p_home_analytic=float(M.norm.cdf(pr.margin / model._margin_sigma)),
                              pred_h=pr.home_scores, pred_a=pr.away_scores, pred_total=pr.total, pred_margin=pr.margin,
                              sim_total=float(np.mean(pr.sims_home + pr.sims_away)),
                              p_over_actual=float(np.mean(pr.sims_home + pr.sims_away > r.total)),
                              p_over_pit=float(np.mean(pr.sims_home + pr.sims_away < r.total) + 0.5 * np.mean(pr.sims_home + pr.sims_away == r.total)),
                              bu_h=pr.detail.get("bottom_up_home"), bu_a=pr.detail.get("bottom_up_away"),
                              act_h=r.h_scores, act_a=r.a_scores, total=r.total, margin=r.margin, home_win=r.home_win,
                              pl_goalpts_h=sum(p.mean.get("goals", 0) + p.mean.get("two_point_goals", 0) for p in pr.players if p.team_id == r.home_team_id), top_total=pr.detail["top_down_total"]))
            act = gp_.set_index("player_id")
            for p in pr.players:
                if p.player_id not in act.index:
                    continue
                a = act.loc[p.player_id]
                if isinstance(a, pd.DataFrame):
                    a = a.iloc[0]
                for s, m in p.mean.items():
                    d = p.dist.get(s)
                    if d is None or pd.isna(a[s]):
                        continue
                    cnt = np.bincount(np.clip(d.astype(int), 0, KMAX), minlength=KMAX + 1) / len(d)
                    ge = 1 - np.concatenate([[0], np.cumsum(cnt)[:-1]])
                    rec = dict(season=r.season, weekend=w, game_id=r.game_id, player_id=p.player_id, pos=p.pos, stat=s,
                               mean=float(m), sim_mean=float(d.mean()), actual=float(a[s]),
                               naive=float(a[f"naive_{s}"]) if pd.notna(a[f"naive_{s}"]) else np.nan)
                    for k in range(1, KMAX + 1):
                        rec[f"ge{k}"] = float(ge[k])
                    players.append(rec)
        print(f"  weekend {wi + 1}/{len(weekends)} ({wg.season.iloc[0]})  {time.time() - t0:.0f}s", flush=True)
    return games, players


def _brier(p, y):
    return float(np.mean((p - y) ** 2))


def summarize(G, P, tag):
    rows = []
    y = G.home_win.to_numpy()
    pc = np.clip(G.p_home, 1e-4, 1 - 1e-4)
    rows += [("game", "win Brier", _brier(G.p_home, y), 0.25),
             ("game", "win log loss", float(-np.mean(y * np.log(pc) + (1 - y) * np.log(1 - pc))), np.log(2)),
             ("game", "win accuracy (pick > 50%)", float(np.mean((G.p_home > .5) == y)), float(max(y.mean(), 1 - y.mean()))),
             ("game", "total MAE", float(np.mean(np.abs(G.pred_total - G.total))), float(np.mean(np.abs(G.total.expanding().mean().shift(1).fillna(G.total.mean()) - G.total)))),
             ("game", "total bias", float(np.mean(G.pred_total - G.total)), 0.0),
             ("game", "margin MAE", float(np.mean(np.abs(G.pred_margin - G.margin))), float(np.mean(np.abs(G.margin)))),
             ("game", "total PIT sd (ideal .289)", float(G.p_over_pit.std()), 0.289),
             ("game", "roster goal-pts / team proj", float(np.mean(G.pl_goalpts_h / G.pred_h)), 1.0)]
    for st, d in P.groupby("stat"):
        d = d[d.naive.notna()]
        if len(d) < 50:
            continue
        yv = d.actual.to_numpy()
        rows.append((st, "MAE", float(np.mean(np.abs(d["mean"] - yv))), float(np.mean(np.abs(d.naive - yv)))))
        rows.append((st, "bias", float(np.mean(d["mean"] - yv)), float(np.mean(d.naive - yv))))
        # main line: nearest .5 below the mean -> P(X >= floor(mean)+1)
        k = np.clip(np.floor(d["mean"]).astype(int) + 1, 1, KMAX).to_numpy()
        pk = d[[f"ge{x}" for x in range(1, KMAX + 1)]].to_numpy()[np.arange(len(d)), k - 1]
        hit = (yv >= k).astype(float)
        rows.append((st, "main-line Brier", _brier(pk, hit), _brier(np.full(len(hit), hit.mean()), hit)))
        rows.append((st, "main-line pred vs hit", float(pk.mean()), float(hit.mean())))
    S = pd.DataFrame(rows, columns=["stat", "metric", "model", "baseline"])
    print(f"\n== v2 {tag}: {len(G)} games")
    print(S.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    by = G.groupby("season").apply(lambda d: pd.Series(dict(n=len(d), brier=_brier(d.p_home, d.home_win),
                                                           acc=np.mean((d.p_home > .5) == d.home_win),
                                                           total_mae=np.mean(np.abs(d.pred_total - d.total)))))
    print(by.round(4).to_string())
    S.to_csv(OUT / f"v2_{tag}_summary.csv", index=False)
    return S


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seasons", default="2023,2024,2025,2026")
    ap.add_argument("--sims", type=int, default=4000)
    ap.add_argument("--tag", default="main")
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    run([int(x) for x in a.seasons.split(",")], a.sims, a.tag, a.workers)
