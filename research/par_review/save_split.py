"""PAR review, part 20: how much of save rate belongs to the goalie, and how much to the defence in front of him?

Every shot on goal 2021-26 (play-by-play: shooter, goalie, defending team). Four questions:
 1. Variance split: regularised logistic model of goal | shot on goal with random-effect-style ridge terms for
    goalie-season, defence (team-season, excluding the goalie), and shooter. Share of explainable variation in
    save rate that goes to each (in goals per game for a typical workload).
 2. Natural experiment: the same defence with different goalies, and the same goalie behind different defences
    (goalies who changed teams). If save rate follows the goalie when he moves, it is his; if it stays with the
    defence, it is theirs.
 3. Repeatability: odd/even split-half of a goalie's save rate above expected vs the defence's shots-allowed
    quality (save rate their goalies post above the league).
 4. Shot quality the defence controls: shots on goal allowed per possession, and shot location / type mix.

    python research/par_review/save_split.py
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

pd.set_option("display.width", 220)
rng = np.random.default_rng(11)
E = pd.read_parquet(R.CUR / "pbp_events_clean.parquet")
S = E[(E.eventType.eq("goal") | (E.eventType.eq("shot") & E.detail_shotOnGoal.eq(True)))].copy()
S = S[S.goalieId.notna() & S.shooterId.notna()]
S["goal"] = S.eventType.eq("goal").astype(int)
S["def_team"] = np.where(S.teamId == S.home_team, S.away_team, S.home_team)
S["defence"] = S.def_team + "_" + S.season.astype(str)
S["gk"] = S.goalieId.astype(str) + "_" + S.season.astype(str)
S["two"] = S.shotType.astype(str).str.contains("2").astype(int)
S["mu"] = S.shotType.astype(str).str.startswith("MU").astype(int)
print(f"shots on goal: {len(S)}, goal rate {S.goal.mean():.3f}, goalie-seasons {S.gk.nunique()}, "
      f"defences {S.defence.nunique()}, shooters {S.shooterId.nunique()}")


# ---- 1. three-way model -----------------------------------------------------------------------------
def design(d):
    blocks, names = [], []
    for col in ["gk", "defence", "shooterId"]:
        codes, uniq = pd.factorize(d[col])
        blocks.append(sparse.csr_matrix((np.ones(len(d)), (np.arange(len(d)), codes)), shape=(len(d), len(uniq))))
        names.append((col, uniq))
    ctrl = sparse.csr_matrix(np.column_stack([d.two, d.mu, pd.get_dummies(d.season, drop_first=True).to_numpy(float)]))
    return sparse.hstack(blocks + [ctrl]).tocsr(), names


def fit(d, C):
    X, names = design(d)
    m = LogisticRegression(C=C, max_iter=3000, solver="lbfgs").fit(X, d.goal)
    out, i = {}, 0
    for col, uniq in names:
        out[col] = pd.Series(m.coef_[0][i:i + len(uniq)], index=uniq)
        i += len(uniq)
    return m, out


# choose regularisation by held-out log loss (random 20% of shots)
mask = rng.random(len(S)) < 0.8
best = None
for C in [0.05, 0.1, 0.2, 0.5, 1.0]:
    m, _ = fit(S[mask], C)
    Xt, _ = design(S)   # refit design on all for consistent columns is costly; evaluate via predict on train cols
    tr = S[mask]
    # held-out: build design on the full set, fit on train rows
    X, names = design(S)
    mm = LogisticRegression(C=C, max_iter=3000).fit(X[mask], S.goal[mask])
    p = mm.predict_proba(X[~mask])[:, 1]
    ll = -np.mean(S.goal[~mask] * np.log(p) + (1 - S.goal[~mask]) * np.log(1 - p))
    print(f"C {C}: held-out log loss {ll:.4f}")
    if best is None or ll < best[1]:
        best = (C, ll)
C = best[0]
m, eff = fit(S, C)
p0 = S.goal.mean()
slope = p0 * (1 - p0)                     # d goal-prob / d logit at the mean
vol = S.groupby(["game_slug", "def_team"]).size().mean()   # shots on goal faced per team-game
w = {k: S[k].value_counts() for k in ["gk", "defence", "shooterId"]}
rows = []
for col, lab in [("gk", "goalie"), ("defence", "defence (team-season)"), ("shooterId", "shooter")]:
    e = eff[col]
    sd = np.sqrt(np.average((e - np.average(e, weights=w[col][e.index])) ** 2, weights=w[col][e.index]))
    rows.append(dict(term=lab, n=len(e), sd_logit=sd, sd_goals_per_game=sd * slope * vol))
V1 = pd.DataFrame(rows)
V1["share_of_goalie_plus_defence"] = V1.sd_goals_per_game ** 2 / (V1.sd_goals_per_game[:2] ** 2).sum()
print(f"\n== 1. Who controls goals on shots on goal (C={C}, ~{vol:.1f} shots on goal per team-game) ==")
print(V1.round(3).to_string(index=False))

# ---- 2. natural experiments -------------------------------------------------------------------------
G = S.groupby(["gk", "goalieId", "defence", "season"]).agg(sog=("goal", "size"), ga=("goal", "sum")).reset_index()
G["sv"] = 1 - G.ga / G.sog
lg = S.groupby("season").goal.mean()
G["sv_above"] = (1 - lg.reindex(G.season).to_numpy()) * 0 + G.sv - (1 - lg.reindex(G.season).to_numpy())
G = G[G.sog >= 60]
# same defence, two goalies with 60+ SOG: spread of their save rates vs spread across defences
same_def = G.groupby("defence").filter(lambda x: len(x) >= 2)
within_def = same_def.groupby("defence").sv_above.agg(lambda x: x.max() - x.min()).mean()
# goalie who moved: correlation of his save-rate-above-league across consecutive seasons, same vs new team
G["team"] = G.defence.str.split("_").str[0]
nxt = G.merge(G, on="goalieId", suffixes=("", "_n"))
nxt = nxt[nxt.season_n == nxt.season + 1]
same = nxt[nxt.team == nxt.team_n]
moved = nxt[nxt.team != nxt.team_n]
# the defence: correlation of a team's save-rate-above-league across seasons when the goalie changed
D = G.sort_values("sog").groupby("defence").tail(1)       # main goalie per defence
D2 = D.merge(D, on="team", suffixes=("", "_n"))
D2 = D2[D2.season_n == D2.season + 1]
newg = D2[D2.goalieId != D2.goalieId_n]
print("\n== 2. Natural experiments (goalie-seasons with 60+ shots on goal) ==")
print(f"goalie year to year, same team:  r = {np.corrcoef(same.sv_above, same.sv_above_n)[0, 1]:.2f} (n {len(same)})")
print(f"goalie year to year, new team:   r = {np.corrcoef(moved.sv_above, moved.sv_above_n)[0, 1]:.2f} (n {len(moved)})")
print(f"team year to year, NEW main goalie: r = {np.corrcoef(newg.sv_above, newg.sv_above_n)[0, 1]:.2f} (n {len(newg)})")
print(f"same defence, two goalies: mean gap in save rate {within_def:.3f} (n defences {same_def.defence.nunique()})")

# ---- 3. split-half: goalie vs defence -------------------------------------------------------------------
S = S.sort_values(["game_slug", "event_index"])
S["half"] = S.groupby("game_slug").ngroup() % 2
def sh(col):
    t = S.groupby([col, "half"]).goal.agg(["mean", "size"]).unstack()
    t = t[(t["size"] >= 60).all(axis=1)]
    return np.corrcoef(t["mean"][0], t["mean"][1])[0, 1], len(t)
for col, lab in [("gk", "goalie-season"), ("defence", "defence (team-season)")]:
    r, n = sh(col)
    print(f"split-half (odd/even games) goal rate on shots on goal, {lab}: r = {r:.2f} (n {n})")

# ---- 4. the defence's other job: shots on goal allowed per possession, and its repeatability ------------
P = pd.read_parquet(R.CUR / "pbp_possessions.parquet")
teams = E.groupby("game_slug")[["home_team", "away_team"]].first()
P = P.join(teams, on="game_slug")
P["def_team"] = np.where(P.team_id == P.home_team, P.away_team, P.home_team)
sog_g = S.groupby(["game_slug", "def_team"]).size().rename("sog")
pos_g = P.groupby(["game_slug", "def_team"]).size().rename("poss")
pts_g = P.groupby(["game_slug", "def_team"]).points.sum().rename("pts")
T = pd.concat([sog_g, pos_g, pts_g], axis=1).dropna().reset_index()
T["season"] = T.game_slug.map(E.groupby("game_slug").season.first())
T["half"] = T.groupby(["def_team", "season"]).cumcount() % 2
h = T.groupby(["def_team", "season", "half"])[["sog", "poss", "pts"]].sum()
h["sog_rate"] = h.sog / h.poss
u = h.sog_rate.unstack()
print("\n== 4. Shots on goal allowed per possession (the defence's own stat) ==")
print(f"league {T.sog.sum() / T.poss.sum():.3f}; team-season spread sd "
      f"{(T.groupby(['def_team', 'season']).sog.sum() / T.groupby(['def_team', 'season']).poss.sum()).std():.3f}; "
      f"split-half r {np.corrcoef(u[0], u[1])[0, 1]:.2f} (n {len(u)})")
