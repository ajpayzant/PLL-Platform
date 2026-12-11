"""PAR review, part 21: is the goalie / defence split in save_split.py identified, or an artifact?

Most team-seasons have one main goalie, so goalie-season and defence (team-season) are nearly the same column.
 A. Goalie as a CAREER term (identified by goalies who change teams, seasons with new defences, and backups)
    + defence team-season + shooter; ridge strength chosen on held-out shots.
 B. Simulation: replace the outcomes with synthetic ones where the truth is known (all goalie / all defence /
    50-50), with the observed total spread, and see what share the same model assigns. If it recovers the truth,
    the real split is believable.
 C. Backup test: in team-seasons with two goalies (60+ shots on goal each... relaxed to 30), the gap between them
    behind the same defence vs the gap their career numbers elsewhere predict.

    python research/par_review/save_split2.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from pll import ratings as R  # noqa: E402

rng = np.random.default_rng(5)
E = pd.read_parquet(R.CUR / "pbp_events_clean.parquet")
S = E[(E.eventType.eq("goal") | (E.eventType.eq("shot") & E.detail_shotOnGoal.eq(True)))].copy()
S = S[S.goalieId.notna() & S.shooterId.notna()].reset_index(drop=True)
S["goal"] = S.eventType.eq("goal").astype(int)
S["def_team"] = np.where(S.teamId == S.home_team, S.away_team, S.home_team)
S["defence"] = S.def_team + "_" + S.season.astype(str)
S["goalie"] = S.goalieId.astype(str)
S["two"] = S.shotType.astype(str).str.contains("2").astype(float)
S["mu"] = S.shotType.astype(str).str.startswith("MU").astype(float)
vol = S.groupby(["game_slug", "def_team"]).size().mean()
p0 = S.goal.mean()
SL = p0 * (1 - p0) * vol


def onehot(col):
    codes, uniq = pd.factorize(S[col])
    return sparse.csr_matrix((np.ones(len(S)), (np.arange(len(S)), codes)), shape=(len(S), len(uniq))), uniq


blocks = {c: onehot(c) for c in ["goalie", "defence", "shooterId"]}
ctrl = sparse.csr_matrix(np.column_stack([S.two, S.mu, pd.get_dummies(S.season, drop_first=True).to_numpy(float)]))
X = sparse.hstack([blocks[c][0] for c in blocks] + [ctrl]).tocsr()
sizes = [len(blocks[c][1]) for c in blocks]


def fit(y, C):
    m = LogisticRegression(C=C, max_iter=4000).fit(X, y)
    out, i = {}, 0
    for c, n in zip(blocks, sizes):
        out[c] = pd.Series(m.coef_[0][i:i + n], index=blocks[c][1])
        i += n
    return m, out


def spread(eff, col):
    w = S[col].value_counts().reindex(eff.index)
    mu = np.average(eff, weights=w)
    return float(np.sqrt(np.average((eff - mu) ** 2, weights=w)))


def shares(eff):
    g, d = spread(eff["goalie"], "goalie"), spread(eff["defence"], "defence")
    return g, d, g ** 2 / (g ** 2 + d ** 2)


mask = rng.random(len(S)) < 0.8
best = None
for C in [0.1, 0.2, 0.5, 1.0]:
    m = LogisticRegression(C=C, max_iter=4000).fit(X[mask], S.goal[mask])
    p = m.predict_proba(X[~mask])[:, 1]
    ll = -np.mean(np.where(S.goal[~mask] == 1, np.log(p), np.log(1 - p)))
    best = (C, ll) if best is None or ll < best[1] else best
C = best[0]
m, eff = fit(S.goal, C)
g, d, sh = shares(eff)
print(f"== A. goalie (career) + defence (team-season) + shooter, C={C} ==")
print(f"goalie sd {g * SL:.2f} goals/game, defence sd {d * SL:.2f}, shooter sd {spread(eff['shooterId'], 'shooterId') * SL:.2f}; "
      f"goalie share of goalie+defence variation {sh:.2f}")

# ---- B. simulations with known truth
base = m.decision_function(X) - (X[:, :sum(sizes)] @ m.coef_[0][:sum(sizes)])   # controls + intercept only
tot = np.sqrt(g ** 2 + d ** 2)
print("\n== B. Simulation: true goalie share -> share the model assigns (3 runs each) ==")
for true_share in [1.0, 0.75, 0.5, 0.25, 0.0]:
    got = []
    for _ in range(3):
        ge = pd.Series(rng.normal(0, tot * np.sqrt(true_share), len(blocks["goalie"][1])), index=blocks["goalie"][1])
        de = pd.Series(rng.normal(0, tot * np.sqrt(1 - true_share), len(blocks["defence"][1])), index=blocks["defence"][1])
        se = pd.Series(rng.normal(0, spread(eff["shooterId"], "shooterId"), len(blocks["shooterId"][1])),
                       index=blocks["shooterId"][1])
        lo = base + S.goalie.map(ge).to_numpy() + S.defence.map(de).to_numpy() + S.shooterId.map(se).to_numpy()
        y = (rng.random(len(S)) < 1 / (1 + np.exp(-lo))).astype(int)
        got.append(shares(fit(y, C)[1])[2])
    print(f"true {true_share:.2f} -> estimated {np.mean(got):.2f} ({min(got):.2f}-{max(got):.2f})")

# ---- C. backups: same defence, two goalies
G = S.groupby(["defence", "goalie"]).agg(sog=("goal", "size"), ga=("goal", "sum")).reset_index()
G["gr"] = G.ga / G.sog
career = S.groupby("goalie").agg(sog=("goal", "size"), ga=("goal", "sum"))
G = G.join(career, on="goalie", rsuffix="_c")
G["gr_else"] = (G.ga_c - G.ga) / (G.sog_c - G.sog)
G["sog_else"] = G.sog_c - G.sog
pairs = G[(G.sog >= 30) & (G.sog_else >= 60)]
pairs = pairs.groupby("defence").filter(lambda x: len(x) >= 2)
rows = []
for dfn, x in pairs.groupby("defence"):
    x = x.sort_values("sog", ascending=False).head(2)
    a, b = x.iloc[0], x.iloc[1]
    rows.append(dict(defence=dfn, gap_here=a.gr - b.gr, gap_elsewhere=a.gr_else - b.gr_else, n=min(a.sog, b.sog)))
Pq = pd.DataFrame(rows)
if len(Pq) >= 4:
    b_ = np.polyfit(Pq.gap_elsewhere, Pq.gap_here, 1)[0]
    print(f"\n== C. Same defence, two goalies ({len(Pq)} team-seasons) ==")
    print(f"gap in goal rate here vs gap elsewhere: slope {b_:.2f}, r {np.corrcoef(Pq.gap_elsewhere, Pq.gap_here)[0, 1]:.2f}")
    print("(slope near 1 = the goalie gap travels with the goalies, i.e. it is theirs)")
