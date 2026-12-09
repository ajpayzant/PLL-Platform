"""Paired comparison of two backtest_v2 runs (same games, same players).

    python research/compare.py base final_cal

For every stat: mean log score of the observed count under each run's simulated distribution
(the proper scoring rule for count props — rewards the whole distribution, not just the mean),
MAE, bias, main-line Brier. Differences come with a 95% bootstrap CI resampled by GAME, so a change
only counts as real when the CI excludes zero. Segment rows show the groups a fix targets.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

BT = Path(__file__).resolve().parent / "backtests"   # written by research/backtest.py
KM = 30
RNG = np.random.default_rng(0)


def load(tag):
    P = pd.read_parquet(BT / f"v2_{tag}_players.parquet")
    G = pd.read_parquet(BT / f"v2_{tag}_games.parquet")
    return P, G


def _pmf(d):
    ge = d[[f"ge{k}" for k in range(1, KM + 1)]].to_numpy()
    ge = np.concatenate([np.ones((len(d), 1)), ge, np.zeros((len(d), 1))], axis=1)
    pmf = ge[:, :-1] - ge[:, 1:]
    y = np.clip(d.actual.to_numpy().astype(int), 0, KM)
    p = pmf[np.arange(len(d)), y]
    return np.log(np.clip(p, 1e-4, 1))   # floor: 4000 sims can't resolve below ~1e-4


def _line(d):
    m = d["mean"].to_numpy()
    k = np.clip(np.floor(m).astype(int) + 1, 1, KM)
    pk = d[[f"ge{x}" for x in range(1, KM + 1)]].to_numpy()[np.arange(len(d)), k - 1]
    return (pk - (d.actual.to_numpy() >= k)) ** 2


def metrics(d):
    return pd.DataFrame({"game_id": d.game_id.to_numpy(), "logs": _pmf(d), "ae": np.abs(d["mean"] - d.actual).to_numpy(),
                         "err": (d["mean"] - d.actual).to_numpy(), "brier": _line(d)})


def boot(a, b, col, games, n=1000):
    """mean(b) - mean(a) with CI, resampling games."""
    da = a.groupby("game_id")[col].agg(["sum", "size"]).reindex(games)
    db = b.groupby("game_id")[col].agg(["sum", "size"]).reindex(games)
    diff = db["sum"] - da["sum"]
    cnt = da["size"]
    idx = RNG.integers(0, len(games), (n, len(games)))
    d_ = diff.to_numpy()[idx].sum(1) / cnt.to_numpy()[idx].sum(1)
    return float(diff.sum() / cnt.sum()), float(np.percentile(d_, 2.5)), float(np.percentile(d_, 97.5))


def compare(ta, tb, focus=None):
    Pa, Ga = load(ta)
    Pb, Gb = load(tb)
    key = ["game_id", "player_id", "stat"]
    J = Pa.merge(Pb, on=key, suffixes=("_a", "_b"))
    rows = []
    stats = sorted(J.stat.unique())
    for s in stats:
        d = J[J.stat == s]
        A = metrics(d.rename(columns=lambda c: c[:-2] if c.endswith("_a") else c))
        B = metrics(d.rename(columns=lambda c: c[:-2] if c.endswith("_b") else c))
        games = d.game_id.unique()
        r = dict(stat=s, n=len(d))
        for col in ("logs", "ae", "brier"):
            m, lo, hi = boot(A, B, col, games)
            r[f"{col}_a"], r[f"{col}_b"] = A[col].mean(), B[col].mean()
            r[f"d_{col}"], r[f"{col}_ci"] = m, f"[{lo:+.4f},{hi:+.4f}]"
        r["bias_a"], r["bias_b"] = A.err.mean(), B.err.mean()
        rows.append(r)
    S = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print(f"\n== {ta} -> {tb}   (log score: higher better; MAE/Brier: lower better)")
    print(S[["stat", "n", "logs_a", "logs_b", "d_logs", "logs_ci", "ae_a", "ae_b", "d_ae", "ae_ci",
             "brier_a", "brier_b", "bias_a", "bias_b"]].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    # game level
    G = Ga.merge(Gb, on="game_id", suffixes=("_a", "_b"))
    y = G.home_win_a.to_numpy()
    for lab, col in (("win Brier", "p_home"),):
        ba, bb = (G[f"{col}_a"] - y) ** 2, (G[f"{col}_b"] - y) ** 2
        idx = RNG.integers(0, len(G), (1000, len(G)))
        dd = (bb - ba).to_numpy()[idx].mean(1)
        print(f"{lab}: {ba.mean():.4f} -> {bb.mean():.4f}  diff {np.mean(bb - ba):+.4f} [{np.percentile(dd, 2.5):+.4f},{np.percentile(dd, 97.5):+.4f}]")
    for lab, p, a in (("total MAE", "pred_total", "total"), ("margin MAE", "pred_margin", "margin")):
        ea, eb = (G[f"{p}_a"] - G[f"{a}_a"]).abs(), (G[f"{p}_b"] - G[f"{a}_a"]).abs()
        print(f"{lab}: {ea.mean():.3f} -> {eb.mean():.3f}")
    return S, J


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    a = ap.parse_args()
    compare(a.a, a.b)
