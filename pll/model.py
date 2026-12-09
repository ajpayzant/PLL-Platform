"""PLL projection model v2: games, teams and players from one consistent simulation.

Every piece was chosen by walk-forward testing in research/ (see research/RESULTS.md):

GAME LAYER
    margin  = HOME_EDGE + b * z(shot-share differential)
              shot share = team shots / (shots + opp shots), EWM half-life 4 games, prior seasons carried at
              weight 0.5. b is a ridge fit (alpha 5) on all earlier games. Shot share was the only team
              signal that predicted margin in every season 2021-26; goal differential, FO%, save%, roster
              strength and blends of them did not add out of sample.
    total   = rolling league level (last 120 games) + small ridge on team offence/defence EWMs
    win     = P(margin > 0) with margin ~ Normal(mu, sigma), sigma = training residual sd

PLAYER LAYER
    mean    = empirical-Bayes rate: n*EWM(hl 10 games, all teams/seasons) + k*position prior, / (n + k),
              n = career games (capped 40), k fit per stat x position by Poisson deviance
              x opponent-allowed-to-position multiplier ^ beta   (beta fit per stat on training data)
              x game-context multiplier ^ gamma                 (team projected total / team EWM total)
    dist    = negative binomial, size per stat x position by maximum likelihood on training residuals
    The goal/points means are then scaled so the dressed roster's expected goal-points equal the team's
    projected scores (so props and the game line can't disagree).

SPECIALISTS
    saves   = calibrated blend of EB saves and E[opp SOG] x shrunk save% ; NB distribution
    FO wins = game draws x share x log5(own shrunk FO%, opponent specialist FO%). Game draws = a + b x
              total scores (fitted; a draw opens each quarter and follows every goal) + small residual,
              so in the simulation draws follow the simulated score; share ~ Binomial; wins beta-binomial.

CALIBRATION FIXES (2026-12-08, research/SEGMENTS.md + research/CALIBRATION.md)
    1 players with no PLL games use their roster position and a fitted debut prior (was: all "M")
    2 FO draws tied to the game's scores, home/away specialist parameters kept separate
    5 age: fitted log-linear decline past 30 (AGE_ADJ)
    6 playoffs: total x multiplier from past playoff/regular scoring, shrunk to 1 (PLAYOFF_ADJ)
    roster-sum weight in the game total 0.5 -> 0.25

SIMULATION
    team scores ~ Normal(mu_h, mu_a) with sd from training, rounded, OT sudden victory (+1 to a winner
    drawn with probability ~ win share). Player goals are a multinomial split of the team's simulated
    goals by goal share; assists ~ Binomial(team goals assisted, assist share); shots and other stats NB
    around their means scaled by the team's simulated-vs-projected goal ratio for the scoring stats.
    So player props move with the game: a high-scoring sim gives more goals, points and shots.
"""
from __future__ import annotations

import logging
import math
import os
import warnings
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import betaln, gammaln
from scipy.stats import norm
from sklearn.linear_model import Ridge

warnings.filterwarnings("ignore")
log = logging.getLogger("pll_model")

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "curated_data" / "all_requested_seasons"

# ---------------------------------------------------------------- tuned constants (see research/RESULTS.md)
HOME_EDGE = 0.4          # goals; 2022-26 home teams +0.4 to +0.6 in margin; a fixed value beat estimating it
SS_HALF_LIFE = 4         # games, team shot-share EWM
SS_CARRY = 0.5           # weight on previous seasons' history at a season boundary
MARGIN_ALPHA = 5.0
TOTAL_LEVEL_GAMES = 120
PLAYER_HL = 10           # games
PLAYER_N_CAP = 40
K_GRID = (0.5, 1, 2, 3, 5, 8, 12, 20, 32)
TRAIN_WEEKENDS = 70      # ~3 seasons of player rows for fitting k / beta / gamma / dispersion
STATS = ["goals", "assists", "points", "shots", "shots_on_goal", "two_point_goals", "ground_balls",
         "caused_turnovers", "turnovers", "saves", "faceoffs_won"]
SKATER_POS = ["A", "M", "SSDM", "LSM", "D", "FO"]
SAVE_PRIOR_SHOTS = 400.0
FO_PRIOR_DRAWS = 40.0
N_SIMS_DEFAULT = 10000
AGE_ADJ = bool(int(os.environ.get("PLL_AGE", "1")))             # FIX 5: fitted age multiplier for players past 30 (the 10-game EWM lags their decline)
AGE_STATS = ("goals", "assists", "points", "shots", "shots_on_goal", "two_point_goals", "ground_balls",
             "caused_turnovers", "turnovers")
AGE_SLOPES = (-0.06, -0.04, -0.02, 0.0, 0.02, 0.04)   # per year beyond the knot, log scale; fit picks one
PLAYOFF_ADJ = bool(int(os.environ.get("PLL_PLAYOFF", "1")))   # FIX 6: shrunk playoff multiplier (~0.98); removing it cost points log score -0.0013 (CI excl. 0) and total MAE +0.006 -> ON
PLAYOFF_PRIOR_GAMES = 40
MOM_ADJ = bool(int(os.environ.get("PLL_MOM", "1")))  # FIX 7 (validated: shots MAE -0.6%): shot-volume momentum ((EWM hl3 + .5)/(EWM hl10 + .5))^m
MOM_STATS = ("shots", "shots_on_goal")
MOM_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)
FO_POOL_LOG5 = bool(int(os.environ.get("PLL_FOPOOL", "1")))  # FIX 8: log5 centred on the specialist pool rate, not 0.5
BOTTOM_UP_W = 0.25        # weight of the roster-sum total (0.5 -> 0.25 after the debut-position fix: roster sum adds ~no accuracy, kept for lineup sensitivity)


def _grouped_ewm(x: np.ndarray, start: np.ndarray, hl: float, min_periods: int, shift: bool) -> np.ndarray:
    """pandas ewm(halflife=hl, adjust=True, ignore_na=False).mean() within groups, in one pass over rows
    already ordered by group (start[i] marks a group's first row). NaN rows add nothing but still age
    the weights, exactly as pandas does. shift=True gives the value BEFORE each row."""
    q = 0.5 ** (1.0 / hl)
    out = np.full(len(x), np.nan)
    num = den = 0.0
    cnt = 0
    for i in range(len(x)):
        if start[i]:
            num = den = 0.0
            cnt = 0
        if shift and cnt >= min_periods:
            out[i] = num / den
        num *= q
        den *= q
        v = x[i]
        if v == v:      # not NaN
            num += v
            den += 1.0
            cnt += 1
        if not shift and cnt >= min_periods:
            out[i] = num / den
    return out


def _ewm_grouped(v: pd.Series, key, hl: float, min_periods: int, shift: bool) -> pd.Series:
    """Grouped EWM keeping v's row order (rows are visited in their current order within each group)."""
    keys = [key] if not isinstance(key, list) else key
    kdf = pd.DataFrame({f"k{i}": np.asarray(k) for i, k in enumerate(keys)})
    codes = kdf.groupby(list(kdf.columns), sort=False, dropna=False).ngroup().to_numpy()
    order = np.argsort(codes, kind="stable")
    c = codes[order]
    start = np.r_[True, c[1:] != c[:-1]]
    res = np.empty(len(v))
    res[order] = _grouped_ewm(v.to_numpy(dtype=float)[order], start, hl, min_periods, shift)
    return pd.Series(res, index=v.index)


def _ewm_prior(v: pd.Series, key, hl: float, min_periods: int = 1) -> pd.Series:
    return _ewm_grouped(v, key, hl, min_periods, shift=True)


def _ewm_incl(v: pd.Series, key, hl: float) -> pd.Series:
    """EWM INCLUDING the current row (used for the 'next game' state after the latest game)."""
    return _ewm_grouped(v, key, hl, 1, shift=False)


# ======================================================================== data
def load_data(path: Path = DATA):
    m = pd.read_parquet(path / "game_manifest_all.parquet")
    t = pd.read_parquet(path / "team_game_stats_all.parquet")
    p = pd.read_parquet(path / "player_game_stats_all.parquet")
    num = lambda s: pd.to_numeric(s, errors="coerce")
    g = m[["game_id", "season", "competition_type", "game_date_utc", "start_time_utc", "location",
           "home_team_id", "away_team_id"]].copy()
    g["date"] = pd.to_datetime(g.game_date_utc)
    g["start"] = pd.to_datetime(g.start_time_utc, utc=True, errors="coerce")
    h = t[t.is_home == 1].set_index("game_id")
    a = t[t.is_home == 0].set_index("game_id")
    for side, src in (("h", h), ("a", a)):
        for c in ("scores", "goals", "two_point_goals", "shots", "shots_on_goal", "faceoffs_won", "faceoffs", "saves"):
            g[f"{side}_{c}"] = num(g.game_id.map(src[c]))
    g = g.dropna(subset=["h_scores", "a_scores"]).sort_values(["date", "start", "game_id"]).reset_index(drop=True)
    g["margin"] = g.h_scores - g.a_scores
    g["total"] = g.h_scores + g.a_scores
    g["home_win"] = (g.margin > 0).astype(int)
    wk, cur, start = [], -1, None
    for d in g.date:
        if start is None or (d - start).days > 3:
            cur, start = cur + 1, d
        wk.append(cur)
    g["weekend"] = wk

    rows = []
    for side, opp, tid, oid in (("h", "a", "home_team_id", "away_team_id"), ("a", "h", "away_team_id", "home_team_id")):
        r = pd.DataFrame({"game_id": g.game_id, "season": g.season, "date": g.date, "weekend": g.weekend,
                          "is_home": int(side == "h"), "team_id": g[tid], "opp_id": g[oid]})
        for c in ("scores", "goals", "two_point_goals", "shots", "shots_on_goal", "faceoffs_won", "faceoffs", "saves"):
            r[c] = g[f"{side}_{c}"].to_numpy()
            r[f"opp_{c}"] = g[f"{opp}_{c}"].to_numpy()
        rows.append(r)
    T = pd.concat(rows, ignore_index=True).sort_values(["date", "game_id", "is_home"]).reset_index(drop=True)

    p = p.merge(g[["game_id", "date", "weekend", "home_team_id"]], on="game_id", how="inner")
    p["player_id"] = p.player_id.astype(str)
    p["pos"] = p.position.where(p.position.isin(["A", "M", "SSDM", "LSM", "D", "G", "FO"]), "M")
    for c in STATS + ["one_point_goals", "goals_against", "faceoffs", "two_point_shots"]:
        p[c] = num(p[c])
    p = p.sort_values(["date", "game_id", "player_id"]).reset_index(drop=True)
    return g, T, p


# ======================================================================== result containers
@dataclass
class PlayerLine:
    player_id: str
    name: str
    team_id: str
    pos: str
    mean: Dict[str, float]
    dist: Dict[str, np.ndarray] = field(repr=False, default_factory=dict)  # simulated draws per stat
    extra: Dict[str, float] = field(default_factory=dict)   # FO specialist: win prob p, share of team draws

    def prob_over(self, stat: str, line: float) -> float:
        d = self.dist.get(stat)
        return float(np.mean(d > line)) if d is not None else float("nan")


@dataclass
class GameProjection:
    home: str
    away: str
    date: str
    home_scores: float
    away_scores: float
    home_win_prob: float
    total: float
    margin: float
    sims_home: np.ndarray = field(repr=False, default=None)
    sims_away: np.ndarray = field(repr=False, default=None)
    players: List[PlayerLine] = field(default_factory=list)
    detail: Dict = field(default_factory=dict)

    def prob_total_over(self, line: float) -> float:
        return float(np.mean(self.sims_home + self.sims_away > line))

    def prob_home_cover(self, spread: float) -> float:
        """P(home margin + spread > 0), e.g. spread -1.5 = home wins by 2+."""
        return float(np.mean(self.sims_home - self.sims_away + spread > 0))


# ======================================================================== the model
class PLLModel:
    """fit(as_of) uses only games strictly before as_of; project() then prices any matchup on/after it."""

    def __init__(self, data=None, n_sims: int = N_SIMS_DEFAULT, seed: int = 42):
        self.g, self.T, self.P = data if data is not None else load_data()
        self.n_sims, self.seed = n_sims, seed
        self.fitted = False

    # ------------------------------------------------------------------ fitting
    def fit(self, as_of: Optional[str] = None):
        cut = pd.Timestamp(as_of) if as_of else self.g.date.max() + pd.Timedelta(days=1)
        self.as_of = cut
        self._proj_date = cut
        g = self.g[self.g.date < cut]
        T = self.T[self.T.date < cut]
        P = self.P[self.P.date < cut]
        if len(g) < 40:
            raise ValueError("need at least 40 prior games to fit")
        self._g, self._T, self._P = g, T, P
        if not hasattr(self, "_dob"):
            self._dob = _dobs()
        self._fit_team_state(T)
        self._fit_game(g)
        self._fit_players(P, T)
        self._fit_specialists(P, T, g)
        self.fitted = True
        return self

    # ------------------------------------------------------------------ fitted-state cache
    _DATA_ATTRS = ("g", "T", "P", "_g", "_T", "_P")

    def save_state(self, path) -> None:
        """Write the fitted state without the game data (~0.5 MB gzipped). The refresh workflow saves one
        per upcoming game date so the app loads a fit in milliseconds instead of re-fitting."""
        import gzip
        import pickle
        state = {k: v for k, v in vars(self).items() if k not in self._DATA_ATTRS}
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(path, "wb") as f:
            pickle.dump(state, f, protocol=5)

    @classmethod
    def load_state(cls, path, data=None, n_sims: Optional[int] = None) -> "PLLModel":
        """A fitted model from save_state(), re-attached to the game data (the same date cut as the fit)."""
        import gzip
        import pickle
        m = cls(data=data)
        with gzip.open(path, "rb") as f:
            m.__dict__.update(pickle.load(f))
        cut = m.as_of
        m._g, m._T, m._P = m.g[m.g.date < cut], m.T[m.T.date < cut], m.P[m.P.date < cut]
        if n_sims:
            m.n_sims = n_sims
        return m

    # team shot-share / offence / defence state: value BEFORE each game (for training) and AFTER the last
    # game (for projecting the next one)
    def _team_ewm(self, T: pd.DataFrame):
        T = T.sort_values(["team_id", "date"]).copy()
        cols = ["shots", "opp_shots", "scores", "opp_scores", "shots_on_goal", "opp_shots_on_goal"]
        pre, post = [], {}
        dec = 0.5 ** (1 / SS_HALF_LIFE)
        for tid, d in T.groupby("team_id", sort=False):
            v = d[cols].to_numpy(float)
            seas = d.season.to_numpy()
            num, den = np.zeros(len(cols)), 0.0
            out = np.full_like(v, np.nan)
            for i in range(len(d)):
                if i > 0 and seas[i] != seas[i - 1]:
                    num, den = num * SS_CARRY, den * SS_CARRY
                out[i] = num / den if den > 0 else np.nan
                num = num * dec + np.nan_to_num(v[i])
                den = den * dec + 1
            pre.append(pd.DataFrame(out, columns=[f"e_{c}" for c in cols], index=d.index))
            post[tid] = dict(zip([f"e_{c}" for c in cols], num / den if den > 0 else [np.nan] * len(cols)),
                             last_season=int(seas[-1]))
        E = pd.concat(pre)
        T = T.join(E)
        T["ss"] = T.e_shots / (T.e_shots + T.e_opp_shots)
        return T.sort_values(["date", "game_id", "is_home"]), post

    def _team_post(self, tid: str, season: int) -> Dict:
        st = dict(self._team_state.get(tid, {}))
        if not st:
            return {"ss": 0.5, "e_scores": np.nan, "e_opp_scores": np.nan}
        st["ss"] = st["e_shots"] / (st["e_shots"] + st["e_opp_shots"])
        return st

    def _fit_team_state(self, T):
        self._Tpre, self._team_state = self._team_ewm(T)

    def _fit_game(self, g):
        Tp = self._Tpre
        h = Tp[Tp.is_home == 1].set_index("game_id")
        a = Tp[Tp.is_home == 0].set_index("game_id")
        F = pd.DataFrame({"ss": h.ss - a.ss, "off": h.e_scores + a.e_scores, "dfn": h.e_opp_scores + a.e_opp_scores})
        F = F.join(g.set_index("game_id")[["margin", "total", "date"]]).dropna()
        self._ss_mu, self._ss_sd = F.ss.mean(), F.ss.std()
        X = ((F.ss - self._ss_mu) / self._ss_sd).to_frame()
        mr = Ridge(alpha=MARGIN_ALPHA, fit_intercept=False).fit(X, F.margin - F.margin.mean())
        self._b_ss = float(mr.coef_[0])
        self._margin_sigma = float((F.margin - F.margin.mean() - mr.predict(X)).tail(250).std())
        gg = g.sort_values("date")
        self._total_level = float(gg.total.tail(TOTAL_LEVEL_GAMES).mean())
        F = F.sort_values("date")
        F["lvl"] = gg.set_index("game_id").total.shift(1).rolling(TOTAL_LEVEL_GAMES, min_periods=10).mean().reindex(F.index)
        F2 = F.dropna(subset=["lvl"])
        self._tot_mu = F2[["off", "dfn"]].mean()
        self._tot_sd = F2[["off", "dfn"]].std()
        tr = Ridge(alpha=5.0).fit((F2[["off", "dfn"]] - self._tot_mu) / self._tot_sd, F2.total - F2.lvl)
        self._tot_model = tr
        # team-score sd for the simulation, from home/away residuals around a 50/50 split of the total
        # simulation spreads: total and margin residual sds on training games (total residuals are wider
        # than sqrt(2) x team sd would imply because the league scoring level drifts game to game)
        tres = F2.total - F2.lvl - tr.predict((F2[["off", "dfn"]] - self._tot_mu) / self._tot_sd)
        self._total_sigma = float(tres.tail(250).std())
        # playoff scoring: past playoff totals vs the rolling regular-season level going into them
        gs = g.sort_values("date")
        lvl = gs.total.where(gs.competition_type == "regular").shift(1).rolling(TOTAL_LEVEL_GAMES, min_periods=10).apply(
            lambda x: np.nanmean(x), raw=True)
        po = gs.competition_type == "post"
        ratio_sum, n_po = float((gs.total[po] / lvl[po]).dropna().sum()), int((gs.total[po] / lvl[po]).notna().sum())
        self._playoff_mult = (ratio_sum + PLAYOFF_PRIOR_GAMES) / (n_po + PLAYOFF_PRIOR_GAMES) if PLAYOFF_ADJ else 1.0
        # FO draws per game ~ a + b x total scores (a draw opens each quarter and follows every goal);
        # residual sd for the simulation. (FIX 2: was fixed constants on the league goal level + Poisson.)
        fo = g.h_faceoffs   # team faceoff rows carry the GAME's draw count (h == a), not one side's
        ok = fo.notna() & g.total.notna()
        self._fo_b, self._fo_a = (float(v) for v in np.polyfit(g.total[ok], fo[ok], 1))
        self._fo_sd = float((fo[ok] - self._fo_a - self._fo_b * g.total[ok]).std())

    # ---------------------------------------------------------------- players
    def _player_frame(self, P):
        P = P.sort_values(["player_id", "date", "game_id"]).copy()
        P["n"] = P.groupby("player_id").cumcount().clip(upper=PLAYER_N_CAP)
        P["age"] = (P.date - P.player_id.map(self._dob)).dt.days / 365.25
        for s in STATS:
            P[f"{s}_e"] = _ewm_prior(P[s], P.player_id, PLAYER_HL)
        for s in MOM_STATS:
            P[f"{s}_e3"] = _ewm_prior(P[s], P.player_id, 3, 3)
        return P

    def _fit_players(self, P, T):
        Pf = self._player_frame(P)
        recent_wk = Pf.weekend.max() - TRAIN_WEEKENDS
        tr = Pf[Pf.weekend >= recent_wk]
        # opponent-allowed-to-position ratio and team-context ratio, as they stood before each game
        self._oa_pre, self._oa_post = self._opp_allowed(P)
        self._ctx_pre, self._ctx_post = self._team_context(P)
        tr = tr.merge(self._oa_pre, on=["game_id", "opponent_team_id", "pos"], how="left")
        tr = tr.merge(self._ctx_pre, on=["game_id", "team_id"], how="left")
        self._k, self._prior, self._beta, self._gamma, self._r = {}, {}, {}, {}, {}
        self._debut = {}
        self._roster_pos = _roster_positions()
        self._age_old = {}
        self._mom = {}
        for s in STATS:
            pos_ok = ["G"] if s == "saves" else (["FO"] if s == "faceoffs_won" else SKATER_POS)
            d = tr[tr.pos.isin(pos_ok) & tr[s].notna()]
            if s == "saves":   # starters only (most shots faced for the team that game); backups are not priced
                sf = d.saves + d.goals_against.fillna(0)
                d = d[sf == sf.groupby([d.game_id, d.team_id]).transform("max")].drop_duplicates(["game_id", "team_id"])
            if s == "faceoffs_won":
                d = d[d.faceoffs >= 5]
            prior = d.groupby("pos")[s].mean().to_dict()
            # debut prior: what players actually produced in their first PLL game, by position
            # (falls back to the position prior where there are < 30 debuts)
            db = Pf[(Pf.n == 0) & Pf.pos.isin(pos_ok) & Pf[s].notna()]
            if s == "faceoffs_won":
                db = db[db.faceoffs >= 5]
            dbg = db.groupby("pos")[s].agg(["mean", "size"])
            self._debut[s] = {p_: (m_ if c_ >= 30 else prior.get(p_)) for p_, (m_, c_) in dbg.iterrows()}
            kmap = {}
            for pos, gg in d.groupby("pos"):
                kmap[pos] = min(K_GRID, key=lambda k: _dev(gg[s].to_numpy(), _eb(gg, s, {pos: k}, prior)))
            self._k[s], self._prior[s] = kmap, prior
            base = _eb(d, s, kmap, prior)
            first = (d.n == 0).to_numpy()
            base[first] = d.pos[first].map(self._debut[s]).fillna(d.pos[first].map(prior)).to_numpy(dtype=float)
            oa = d[f"oa_{s}"].fillna(1.0).to_numpy()
            ctx = d[f"ctx_{s}"].fillna(1.0).to_numpy()
            y = d[s].to_numpy()
            beta = min((0, .25, .5, .75, 1.0), key=lambda b: _dev(y, base * oa ** b))
            gam = min((0, .25, .5, .75, 1.0), key=lambda c: _dev(y, base * oa ** beta * ctx ** c))
            self._beta[s], self._gamma[s] = beta, gam
            mu = base * oa ** beta * ctx ** gam
            # age: log-linear decline past 30, slope picked by deviance from a small grid;
            # 0 if no slope beats none. Unknown DOB -> no adjustment.
            if AGE_ADJ and s in AGE_STATS:
                age = d.age.to_numpy(dtype=float)
                old = np.nan_to_num(np.clip(age - 30, 0, None))
                ao = min(AGE_SLOPES, key=lambda a: _dev(y, mu * np.exp(a * old)))
                self._age_old[s] = ao   # (an under-25 term was tested and rejected: wrong sign, within noise)
                mu = mu * np.exp(ao * old)
            # shot-volume momentum: recent (hl 3) vs longer (hl 10) shot rate; exponent fit by deviance,
            # 0 if it does not help on training rows. Needs 3+ prior games.
            if MOM_ADJ and s in MOM_STATS:
                mom = ((d[f"{s}_e3"] + .5) / (d[f"{s}_e"] + .5)).fillna(1.0).to_numpy()
                mexp = min(MOM_GRID, key=lambda x: _dev(y, mu * mom ** x))
                self._mom[s] = mexp
                mu = mu * mom ** mexp
            rr = {}
            for pos in d.pos.unique():
                sel = (d.pos == pos).to_numpy()
                rr[pos] = _fit_r(y[sel], mu[sel]) if sel.sum() > 100 else _fit_r(y, mu)
            self._r[s] = rr
            if s in ("goals", "two_point_goals"):
                d = d.assign(_mu=mu)
                setattr(self, f"_bu_{s}", d.groupby(["game_id", "team_id"])._mu.sum())
        # bottom-up bias: roster-sum goal-points vs actual team scores on recent training games. Rookies and
        # call-ups get position priors that run high, so the raw sum over-projects; scale it back.
        bu = (self._bu_goals.add(self._bu_two_point_goals, fill_value=0)).rename("bu").reset_index()
        bu = bu.merge(T[["game_id", "team_id", "scores", "date"]], on=["game_id", "team_id"]).sort_values("date").tail(240)
        self._bu_scale = float(np.clip(bu.scores.sum() / max(bu.bu.sum(), 1), 0.8, 1.2))
        # each player's latest state (after his last game)
        last = Pf.sort_values("date").groupby("player_id").tail(1)
        st = last[["player_id", "full_name", "team_id", "pos", "date", "season"]].copy()
        st["n"] = (last.n + 1).clip(upper=PLAYER_N_CAP).to_numpy()
        Ps = P.sort_values(["player_id", "date"])
        for s in STATS:
            st[f"{s}_e"] = _ewm_incl(Ps[s], Ps.player_id, PLAYER_HL).groupby(Ps.player_id).last().reindex(st.player_id).to_numpy()
        for s in MOM_STATS:
            e3 = _ewm_incl(Ps[s], Ps.player_id, 3).groupby(Ps.player_id).last().reindex(st.player_id).to_numpy()
            st[f"{s}_e3"] = np.where(st.n.to_numpy() >= 3, e3, np.nan)
        self._pstate = st.set_index("player_id")

    def _opp_allowed(self, P):
        og = P.groupby(["game_id", "date", "opponent_team_id", "pos"])[STATS].sum().reset_index().sort_values("date")
        pre = og[["game_id", "opponent_team_id", "pos"]].copy()
        post = {}
        for s in STATS:
            e = _ewm_prior(og[s], [og.opponent_team_id, og.pos], 10, 3)
            lg = og.groupby("pos")[s].transform(lambda x: x.shift(1).rolling(200, min_periods=20).mean())
            pre[f"oa_{s}"] = (e / lg.replace(0, np.nan)).clip(0.6, 1.6).to_numpy()
            ei = og.groupby(["opponent_team_id", "pos"])[s].apply(lambda x: x.ewm(halflife=10).mean().iloc[-1])
            lgp = og.groupby("pos")[s].apply(lambda x: x.tail(200).mean())
            post[s] = (ei / ei.index.get_level_values(1).map(lgp).to_numpy()).clip(0.6, 1.6).to_dict()
        return pre, post

    def _team_context(self, P):
        tg = P.groupby(["game_id", "team_id", "opponent_team_id", "date"])[STATS].sum().reset_index().sort_values("date")
        pre = tg[["game_id", "team_id"]].copy()
        post = {}
        for s in STATS:
            f = _ewm_prior(tg[s], tg.team_id, 8)
            a = _ewm_prior(tg[s], tg.opponent_team_id, 8)
            lg = tg[s].shift(1).rolling(120, min_periods=10).mean()
            tp = f.fillna(lg) + a.fillna(lg) - lg
            pre[f"ctx_{s}"] = (tp / f.fillna(lg)).replace([np.inf, -np.inf], np.nan).clip(0.7, 1.4).to_numpy()
            fi = tg.groupby("team_id")[s].apply(lambda x: x.ewm(halflife=8).mean().iloc[-1])
            ai = tg.groupby("opponent_team_id")[s].apply(lambda x: x.ewm(halflife=8).mean().iloc[-1])
            post[s] = dict(f=fi.to_dict(), a=ai.to_dict(), lg=float(tg[s].tail(120).mean()))
        return pre, post

    # ---------------------------------------------------------------- specialists
    def _fit_specialists(self, P, T, g):
        gk = P[P.pos == "G"].copy()
        gk["sf"] = gk.saves + gk.goals_against
        self._lg_sv = float(gk.saves.sum() / max(gk.sf.sum(), 1))
        gk = gk.sort_values(["player_id", "date"])
        self._gk_state = gk.groupby("player_id").agg(
            sv=("saves", lambda s: s.ewm(halflife=15).mean().iloc[-1]),
            sf=("sf", lambda s: s.ewm(halflife=15).mean().iloc[-1]),
            n=("saves", "size"))
        Ts = T.sort_values("date")
        self._sog_for = Ts.groupby("team_id").shots_on_goal.apply(lambda s: s.ewm(halflife=6).mean().iloc[-1]).to_dict()
        self._sog_allowed = Ts.groupby("team_id").opp_shots_on_goal.apply(lambda s: s.ewm(halflife=6).mean().iloc[-1]).to_dict()
        self._lg_sog = float(Ts.shots_on_goal.tail(240).mean())
        fo = P[P.faceoffs > 0].copy().sort_values(["player_id", "date"])
        team_fo = P.groupby(["game_id", "team_id"]).faceoffs.sum().rename("team_fo")
        fo = fo.join(team_fo, on=["game_id", "team_id"])
        fo["share"] = fo.faceoffs / fo.team_fo
        self._fo_state = fo.groupby("player_id").agg(
            w=("faceoffs_won", lambda s: s.ewm(halflife=20).mean().iloc[-1]),
            f=("faceoffs", lambda s: s.ewm(halflife=20).mean().iloc[-1]),
            share=("share", lambda s: s.ewm(halflife=6).mean().iloc[-1]),
            n=("faceoffs", "size"))
        # FO beta-binomial concentration: fit on specialists' games (win counts vs their shrunk p)
        main = fo[fo.faceoffs >= 8]
        p = (main.groupby("player_id").faceoffs_won.transform(lambda s: s.shift(1).fillna(0).cumsum()) + 0.5 * FO_PRIOR_DRAWS) / \
            (main.groupby("player_id").faceoffs.transform(lambda s: s.shift(1).fillna(0).cumsum()) + FO_PRIOR_DRAWS)
        w, n, p = main.faceoffs_won.to_numpy(), main.faceoffs.to_numpy(), np.clip(p.to_numpy(), .05, .95)
        nll = lambda lc: -np.sum(gammaln(n + 1) - gammaln(w + 1) - gammaln(n - w + 1)
                                 + betaln(w + p * np.exp(lc), n - w + (1 - p) * np.exp(lc)) - betaln(p * np.exp(lc), (1 - p) * np.exp(lc)))
        self._fo_conc = float(np.exp(minimize_scalar(nll, bounds=(1, 7), method="bounded").x))
        # specialist pool rate: draws-weighted mean shrunk FO% of main specialists (8+ draws) in recent games.
        # Main specialists mostly face each other, so log5 should treat this, not 0.5, as the average opponent.
        recent = (main.date >= main.date.max() - pd.Timedelta(days=3 * 365)).to_numpy()
        self._fo_pool = float(np.average(p[recent], weights=n[recent])) if (FO_POOL_LOG5 and recent.any()) else 0.5

    # ------------------------------------------------------------------ projection
    def project(self, home: str, away: str, date: Optional[str] = None,
                home_players: Optional[List[str]] = None, away_players: Optional[List[str]] = None,
                home_goalie: Optional[str] = None, away_goalie: Optional[str] = None,
                adjust: Optional[Dict[str, Dict[str, float]]] = None, sims: bool = True,
                positions: Optional[Dict[str, str]] = None, playoff: bool = False,
                player_adj: Optional[Dict[str, float]] = None,
                ratings: Optional[Dict[str, Dict[str, float]]] = None,
                team_ratings: Optional[Dict[str, Dict[str, float]]] = None) -> GameProjection:
        """home_players / away_players: player_ids dressing (default: everyone who played for the team in
        its last game). adjust: {team_id: {"off": mult, "def": mult}} manual levers on scores.
        positions: {player_id: pos} for players with no PLL games (gameday / current roster position);
        defaults to the roster tables, then "M".
        player_adj: {player_id: mult} user tweaks to a player's projection (e.g. 0.8 for limited minutes).
        Applied before the roster is reconciled to the team score, so the team total stays the model's
        (use `adjust` to move it) and teammates absorb the share.
        ratings: {player_id: {rating: value}} user inputs that REPLACE the model's own inputs, so the matchup,
        context and team-score steps still run on top: per-game base rates vs an average opponent (goals,
        assists, shots, ground_balls, caused_turnovers), "fo_pct" (faceoff win rate before the matchup) and
        "sv_pct" (goalie save rate).
        team_ratings: {team_id: {"attack": goals, "defence": goals}}: the goals the team scores / allows per game
        against an average team at a neutral site (see team_ratings()). A change moves tonight's scores by the
        difference from the model's rating: attack this team's, defence the opponent's."""
        if not self.fitted:
            raise RuntimeError("call fit() first")
        self._positions = positions or {}
        self._ratings = ratings or {}
        date = date or str(self.as_of.date())
        self._proj_date = pd.Timestamp(date)
        season = pd.Timestamp(date).year
        adjust = adjust or {}
        hs, as_ = self._team_post(home, season), self._team_post(away, season)
        z = ((hs["ss"] - as_["ss"]) - self._ss_mu) / self._ss_sd
        margin = HOME_EDGE + self._b_ss * z
        x = pd.DataFrame([[np.nansum([hs.get("e_scores"), as_.get("e_scores")]),
                           np.nansum([hs.get("e_opp_scores"), as_.get("e_opp_scores")])]], columns=["off", "dfn"])
        x = x.where(x > 0, self._tot_mu, axis=1)
        total = self._total_level + float(self._tot_model.predict((x - self._tot_mu) / self._tot_sd)[0])
        hp = home_players if home_players is not None else self._last_lineup(home)
        ap = away_players if away_players is not None else self._last_lineup(away)
        # bottom-up: the dressed rosters' expected goal-points (unreconciled). Blended 50/50 into the total
        # (walk-forward: total MAE 4.16 -> 4.07); the margin stays top-down (roster margin had no signal).
        self._lineups = {home: hp, away: ap}   # the opponent's dressed FO specialist sets the log5 matchup
        ph = self._player_means(hp, home, away, None, home_goalie)
        bu_h = self._raw_goalpts
        pa = self._player_means(ap, away, home, None, away_goalie)
        bu_a = self._raw_goalpts
        for p_ in ph + pa:
            _apply_player_adj(p_, (player_adj or {}).get(p_.player_id))
        top_total = total
        bu_h, bu_a = bu_h * self._bu_scale, bu_a * self._bu_scale
        if bu_h > 0 and bu_a > 0:
            total = (1 - BOTTOM_UP_W) * total + BOTTOM_UP_W * (bu_h + bu_a)
        if playoff:
            total *= self._playoff_mult
        # team levers: margin (goals, split evenly), pace (both scores), offence / defence (multipliers)
        ah, aa = adjust.get(home, {}), adjust.get(away, {})
        margin += ah.get("margin", 0.0) - aa.get("margin", 0.0)
        total *= ah.get("pace", 1.0) * aa.get("pace", 1.0)
        mu_h, mu_a = (total + margin) / 2, (total - margin) / 2
        mu_h *= ah.get("off", 1.0) * aa.get("def", 1.0)
        mu_a *= aa.get("off", 1.0) * ah.get("def", 1.0)
        # team ratings (attack / defence, goals vs an average team): move the scores by the change
        for tid_, own_home in ((home, True), (away, False)):
            tr_ = (team_ratings or {}).get(tid_) or {}
            if tr_.get("attack") or tr_.get("defence"):
                b_ = self.team_ratings(tid_)
                d_att = float(tr_["attack"]) - b_["attack"] if tr_.get("attack") else 0.0
                d_def = float(tr_["defence"]) - b_["defence"] if tr_.get("defence") else 0.0
                if own_home:
                    mu_h, mu_a = mu_h + d_att, mu_a + d_def
                else:
                    mu_a, mu_h = mu_a + d_att, mu_h + d_def
        # goalie save-rate override / rating: the opponent scores what the new rate allows
        for tid, plist, opp_home in ((home, ph, False), (away, pa, True)):
            sv = adjust.get(tid, {}).get("sv")
            g_ = [p_ for p_ in plist if p_.pos == "G"]
            base_sv = self._goalie_sv_model(g_[0].player_id) if g_ else float(self._lg_sv)
            if not sv and g_ and self._ratings.get(g_[0].player_id, {}).get("sv_pct"):
                sv = self._goalie_sv(g_[0].player_id)
            if sv:
                f_ = (1 - sv) / max(1 - base_sv, 0.05)
                if opp_home:
                    mu_h *= f_
                else:
                    mu_a *= f_
        mu_h, mu_a = max(mu_h, 1.0), max(mu_a, 1.0)
        margin, total = mu_h - mu_a, mu_h + mu_a
        p_home = float(norm.cdf(margin / self._margin_sigma))
        gp = GameProjection(home, away, date, mu_h, mu_a, p_home, total, margin,
                            detail=dict(shot_share_home=hs["ss"], shot_share_away=as_["ss"], z=z,
                                        sigma=self._margin_sigma, total_level=self._total_level,
                                        top_down_total=top_total, bottom_up_home=bu_h, bottom_up_away=bu_a))
        self._reconcile(ph, mu_h)
        self._reconcile(pa, mu_a)
        for tid, plist in ((home, ph), (away, pa)):
            a_ = adjust.get(tid, {})
            if a_.get("fo"):                               # team faceoff-win override for its specialist
                for p_ in plist:
                    if "p" in p_.extra:
                        p_.extra["p"] = float(np.clip(a_["fo"], 0.2, 0.8))
            if a_.get("sv"):
                base_sv = self._starter_sv(plist)
                for p_ in plist:
                    if p_.pos == "G" and "saves" in p_.mean:
                        p_.mean["saves"] *= a_["sv"] / max(base_sv, 0.3)
        for p_ in ph + pa:
            if "p" in p_.extra:
                p_.mean["faceoffs_won"] = (p_.extra["share"] * (self._fo_a + self._fo_b * total) * p_.extra["p"]
                                           * p_.extra.get("fo_mult", 1.0))
        if sims:
            self._simulate(gp, ph, pa)
        else:
            gp.players = ph + pa
        return gp

    def _last_lineup(self, tid: str) -> List[str]:
        """Players who dressed in the team's most recent game. Ordered by start time, not date: some
        game_date_utc values put a Friday-night game on Saturday's date, so a date can hold two games."""
        P = self._P[self._P.team_id == tid]
        if P.empty:
            return []
        order = self._g[self._g.game_id.isin(P.game_id.unique())].sort_values(["date", "start", "game_id"])
        return P[P.game_id == order.game_id.iloc[-1]].player_id.astype(str).tolist()

    def _player_means(self, ids: List[str], tid: str, oid: str, team_scores: float, goalie: Optional[str]):
        out = []
        st = self._pstate
        ctxp = self._ctx_post
        # starting goalie: given, else the dressed goalie with most recent games
        g_ids = [i for i in ids if i in st.index and st.loc[i, "pos"] == "G"]
        if goalie is None and g_ids:
            goalie = max(g_ids, key=lambda i: (st.loc[i, "date"], self._gk_state.n.get(i, 0)))
        fo_main = self._main_fo(ids)
        for pid in ids:
            if pid in st.index:
                r = st.loc[pid]
                # a position change (user override: a midfielder playing attack, an LSM at close D) moves the
                # position he's shrunk toward and the opponent / context factors; his own rates still lead,
                # weighted by how much he has played. Goalie <-> skater changes are not allowed.
                pos_ov = self._positions.get(pid)
                ok = pos_ov and (pos_ov == "G") == (r.pos == "G")
                name, pos, n = r.full_name, (pos_ov if ok else r.pos), float(r.n)
            else:   # no PLL games yet: debut prior for his roster position (FIX 1: was always "M")
                r, name, n = None, pid, 0.0
                pos = self._positions.get(pid) or self._roster_pos.get(pid, "M")
            if pos == "G" and pid != goalie:
                continue
            means = {}
            ur = self._ratings.get(pid, {})
            model_base: Dict[str, float] = {}
            for s in STATS:
                if (s == "saves") != (pos == "G"):
                    if s != "ground_balls" or pos == "G":
                        if s == "saves" or pos == "G":
                            continue
                prior = self._prior[s].get(pos)
                if prior is None:
                    continue
                k = self._k[s].get(pos, 4.0)
                if r is None:
                    base = self._debut[s].get(pos, prior)
                else:
                    e = r[f"{s}_e"] if pd.notna(r[f"{s}_e"]) else prior
                    base = (n * e + k * prior) / (n + k)
                model_base[s] = base
                user = ur.get(s)
                if user is not None:                      # user rating replaces his base rate
                    base = max(float(user), 0.0)
                else:                                     # companions follow the rating they belong to
                    lead = {"shots_on_goal": "shots", "two_point_goals": "goals"}.get(s)
                    if lead in ur and model_base.get(lead, 0) > 0:
                        base *= max(float(ur[lead]), 0.0) / model_base[lead]
                oa = self._oa_post[s].get((oid, pos), 1.0)
                c = ctxp[s]
                f = c["f"].get(tid, c["lg"])
                tp = f + c["a"].get(oid, c["lg"]) - c["lg"]
                ctx = float(np.clip(tp / f if f > 0 else 1.0, 0.7, 1.4))
                means[s] = base * oa ** self._beta[s] * ctx ** self._gamma[s]
                if user is not None:
                    continue
                if s in self._mom and r is not None and pd.notna(r.get(f"{s}_e3")) and pd.notna(r[f"{s}_e"]):
                    means[s] *= float(((r[f"{s}_e3"] + .5) / (r[f"{s}_e"] + .5)) ** self._mom[s])
                if s in self._age_old and pid in self._dob.index:
                    age = (self._proj_date - self._dob[pid]).days / 365.25
                    means[s] *= float(np.exp(self._age_old[s] * max(age - 30, 0)))
            if pos == "G":
                means["saves"] = self._goalie_saves(pid, tid, oid, means.get("saves"))
            extra = {}
            if pid == fo_main:
                means["faceoffs_won"], extra = self._fo_wins(pid, tid, oid, ids)
            elif "faceoffs_won" in means and pos != "FO":
                means.pop("faceoffs_won")
            out.append(PlayerLine(pid, name, tid, pos, means, extra=extra or {}))
        # reconcile scoring to the team's projected scores (goal-points)
        sk = [p for p in out if "goals" in p.mean]
        self._raw_goalpts = sum(p.mean["goals"] + p.mean.get("two_point_goals", 0) for p in sk)
        for p in sk:
            p.mean["points"] = p.mean["goals"] + p.mean.get("two_point_goals", 0) + p.mean.get("assists", 0)
        return out

    @staticmethod
    def _reconcile(out: List[PlayerLine], team_scores: float):
        """Scale the roster so its expected goal-points (1pt + 2 x 2pt = goals + 2pt goals) equal the team's
        projected scores; assists move with goals, shots and SOG with the square root."""
        sk = [p for p in out if "goals" in p.mean]
        gp_sum = sum(p.mean["goals"] + p.mean.get("two_point_goals", 0) for p in sk)
        if gp_sum <= 0:
            return
        kf = team_scores / gp_sum
        for p in sk:
            p.mean["goals"] *= kf
            if "two_point_goals" in p.mean:
                p.mean["two_point_goals"] = min(p.mean["two_point_goals"] * kf, 0.6 * p.mean["goals"])
            if "assists" in p.mean:
                p.mean["assists"] *= kf
            for s_ in ("shots", "shots_on_goal"):
                if s_ in p.mean:
                    p.mean[s_] *= kf ** 0.5
            # PLL points = 1pt goals + 2 x 2pt goals + assists = goals + 2pt goals + assists
            p.mean["points"] = p.mean["goals"] + p.mean.get("two_point_goals", 0) + p.mean.get("assists", 0)
            # coherence: SOG <= shots, goals <= SOG (stats are shrunk separately so tiny samples can cross)
            if "shots" in p.mean and "shots_on_goal" in p.mean:
                p.mean["shots_on_goal"] = min(p.mean["shots_on_goal"], p.mean["shots"])
                p.mean["shots"] = max(p.mean["shots"], p.mean["goals"])
                p.mean["shots_on_goal"] = max(p.mean["shots_on_goal"], min(p.mean["goals"], p.mean["shots"]))

    def player_ratings(self, pid: str, pos: str) -> Dict[str, float]:
        """The model's own inputs for a player (before any user rating): per-game base rates vs an average
        opponent, and his faceoff / save rate. What the Lineups and Teams pages show and let users change."""
        st = self._pstate
        r = st.loc[pid] if pid in st.index else None
        n = float(r.n) if r is not None else 0.0
        out: Dict[str, float] = {"games": n}
        for s in ("goals", "assists", "shots", "ground_balls", "caused_turnovers"):
            prior = self._prior[s].get(pos)
            if prior is None:
                continue
            k = self._k[s].get(pos, 4.0)
            if r is None:
                out[s] = float(self._debut[s].get(pos, prior))
            else:
                e = r[f"{s}_e"] if pd.notna(r[f"{s}_e"]) else prior
                out[s] = float((n * e + k * prior) / (n + k))
        fs = self._fo_state
        if pid in fs.index:
            f_ = fs.loc[pid]
            m_ = min(f_.n, 40)
            out["fo_pct"] = float((f_.w * m_ + 0.5 * FO_PRIOR_DRAWS) / (f_.f * m_ + FO_PRIOR_DRAWS))
        elif pos == "FO":
            out["fo_pct"] = 0.5
        if pos == "G":
            out["sv_pct"] = self._goalie_sv_model(pid)
        return out

    def team_ratings(self, tid: str) -> Dict[str, float]:
        """What the game model believes about a team, in goals: attack = goals it scores per game against an
        average team at a neutral site, defence = goals it allows (lower is better). Built from the same pieces
        as a game projection: shot share sets the margin, recent scoring and goals allowed set the total."""
        st = self._team_post(tid, 0)
        avg_off, avg_def = float(self._tot_mu["off"]) / 2, float(self._tot_mu["dfn"]) / 2
        z = ((float(st.get("ss", 0.5)) - 0.5) - self._ss_mu) / self._ss_sd
        margin = self._b_ss * z
        eo = st.get("e_scores")
        ed = st.get("e_opp_scores")
        x = pd.DataFrame([[(eo if pd.notna(eo) else avg_off) + avg_off, (ed if pd.notna(ed) else avg_def) + avg_def]],
                         columns=["off", "dfn"])
        total = self._total_level + float(self._tot_model.predict((x - self._tot_mu) / self._tot_sd)[0])
        return {"attack": (total + margin) / 2, "defence": (total - margin) / 2}

    def _goalie_sv(self, pid) -> float:
        u = getattr(self, "_ratings", {}).get(pid, {}).get("sv_pct")
        if u:
            return float(np.clip(u, 0.3, 0.8))
        return self._goalie_sv_model(pid)

    def _goalie_sv_model(self, pid) -> float:
        gs = self._gk_state
        if pid in gs.index:
            r = gs.loc[pid]
            n = min(r.n, 40)
            return float((r.sv * n + self._lg_sv * SAVE_PRIOR_SHOTS) / (r.sf * n + SAVE_PRIOR_SHOTS))
        return float(self._lg_sv)

    def _starter_sv(self, plist) -> float:
        g = [p_ for p_ in plist if p_.pos == "G"]
        return self._goalie_sv(g[0].player_id) if g else float(self._lg_sv)

    def _goalie_saves(self, pid, tid, oid, eb_mean):
        svp = self._goalie_sv(pid)
        if eb_mean is not None:                       # his own saves history follows a save-rate rating
            eb_mean *= svp / max(self._goalie_sv_model(pid), 0.3)
        e_sog = self._sog_for.get(oid, self._lg_sog) + self._sog_allowed.get(tid, self._lg_sog) - self._lg_sog
        struct = e_sog * svp
        return 0.5 * struct + 0.5 * (eb_mean if eb_mean is not None else struct)

    def _main_fo(self, ids: List[str]) -> Optional[str]:
        """The dressed player expected to take most draws: recent share of team draws x experience (capped)."""
        fo_ids = [i for i in ids if i in self._fo_state.index]
        if not fo_ids:
            return None
        return max(fo_ids, key=lambda i: self._fo_state.loc[i, "share"] * min(self._fo_state.loc[i, "n"], 10))

    def _fo_wins(self, pid, tid, oid, ids):
        fs = self._fo_state

        def pct(i):
            u = getattr(self, "_ratings", {}).get(i, {}).get("fo_pct")
            if u:
                return float(np.clip(u, 0.25, 0.8))
            if i not in fs.index:
                return 0.5
            r = fs.loc[i]
            n = min(r.n, 40)
            return (r.w * n + 0.5 * FO_PRIOR_DRAWS) / (r.f * n + FO_PRIOR_DRAWS)
        p = pct(pid)
        # opponent specialist: the main FO man in the opponent's dressed lineup (pool rate if none known)
        opp = self._main_fo(getattr(self, "_lineups", {}).get(oid) or self._last_lineup(oid))
        q = pct(opp) if opp is not None else self._fo_pool
        c = self._fo_pool
        lg = lambda x: math.log(x / (1 - x))
        pm = 1 / (1 + math.exp(-(lg(p) - lg(q) + lg(c) - lg(0.5))))   # log5 with the pool as the average opponent
        share = float(np.clip(fs.loc[pid, "share"], 0.3, 1.0)) if pid in fs.index else 0.8
        # provisional mean at the league scoring level; project() re-sets it from this game's projected total
        draws = share * (self._fo_a + self._fo_b * self._total_level)
        return draws * pm, dict(p=pm, share=share)

    # ------------------------------------------------------------------ simulation
    def _simulate(self, gp: GameProjection, ph: List[PlayerLine], pa: List[PlayerLine]):
        rng = np.random.default_rng([self.seed, zlib.crc32(f'{gp.home}|{gp.away}|{gp.date}'.encode())])
        n = self.n_sims
        # correlated-free normal team scores (home/away scores are uncorrelated in PLL data: r = 0.02)
        # total and margin get independent normal shocks with their own training residual sds, so the total
        # distribution and the win probability are each calibrated
        ct = rng.normal(0.0, self._total_sigma, n)
        dm = rng.normal(0.0, self._margin_sigma, n)
        sh = np.maximum(np.round(gp.home_scores + (ct + dm) / 2), 0)
        sa = np.maximum(np.round(gp.away_scores + (ct - dm) / 2), 0)
        tie = sh == sa
        ph_win = gp.home_scores / max(gp.home_scores + gp.away_scores, 1)
        hw = rng.random(n) < ph_win
        sh = sh + (tie & hw)
        sa = sa + (tie & ~hw)
        gp.sims_home, gp.sims_away = sh, sa
        gp.home_win_prob = float(np.mean(sh > sa))   # one distribution for ML / spread / total
        # game faceoffs follow this sim's total scores (+ fitted residual noise), shared by both specialists
        game_fo = np.maximum(np.round(self._fo_a + self._fo_b * (sh + sa) + rng.normal(0, self._fo_sd, n)), 0).astype(int)
        for players, scores, mu in ((ph, sh, gp.home_scores), (pa, sa, gp.away_scores)):
            ratio = scores / max(mu, 0.1)   # how this sim's team output compares with the projection
            self._sim_team(players, ratio, rng, game_fo)
        gp.players = ph + pa

    def _sim_team(self, players: List[PlayerLine], ratio: np.ndarray, rng, game_fo: Optional[np.ndarray] = None):
        n = len(ratio)
        for p in players:
            for s, m in p.mean.items():
                if s == "points":
                    continue
                r = self._r[s].get(p.pos, 50.0)
                # scoring stats move with the team's simulated output; others are independent of it
                if s == "two_point_goals":
                    continue   # drawn below as a thinning of this player's simulated goals
                if s in ("goals", "assists"):
                    mu = m * ratio
                elif s in ("shots", "shots_on_goal"):
                    mu = m * ratio ** 0.5
                else:
                    mu = np.full(n, m)
                mu = np.clip(mu, 1e-3, None)
                if s == "faceoffs_won" and "p" in p.extra and game_fo is not None:
                    fp, sh_ = p.extra["p"], p.extra["share"]
                    draws = rng.binomial(game_fo, sh_)
                    c = self._fo_conc
                    pp = rng.beta(fp * c, (1 - fp) * c, n)
                    p.dist[s] = rng.binomial(draws, pp).astype(float)
                    continue
                # NB: dispersion r is for the total variation around the mean; with the team ratio already
                # adding variance for scoring stats, use Poisson-gamma with r inflated so the marginal
                # variance stays close to the fitted NB
                if s in ("goals", "assists"):
                    r = r * 3.0
                if r >= 5e3:
                    p.dist[s] = rng.poisson(mu).astype(float)
                else:
                    lam = rng.gamma(r, mu / r)
                    p.dist[s] = rng.poisson(lam).astype(float)
            if "goals" in p.dist:
                g_ = p.dist["goals"]
                q = min(p.mean.get("two_point_goals", 0.0) / max(p.mean["goals"], 1e-6), 0.95)
                two = rng.binomial(g_.astype(int), q).astype(float)
                p.dist["two_point_goals"] = two
                p.dist["points"] = p.dist["goals"] + two + p.dist.get("assists", np.zeros(n))
                p.mean["points"] = float(p.dist["points"].mean())


# ======================================================================== helpers
ADJ_GROUPS = {"scoring": ("goals", "assists", "points", "two_point_goals"), "shots": ("shots", "shots_on_goal"),
              "poss": ("ground_balls", "caused_turnovers"), "saves": ("saves",)}


def _apply_player_adj(p: PlayerLine, f) -> None:
    """User player override: a float scales every stat (minutes / role); a dict may hold 'all' plus group
    multipliers 'scoring', 'shots', 'poss' (GB, CT), 'saves', and 'fo' (faceoff wins)."""
    if f is None:
        return
    if not isinstance(f, dict):
        f = {"all": float(f)}
    a = float(f.get("all", 1.0))
    for s_ in p.mean:
        m = a
        for g, stats in ADJ_GROUPS.items():
            if s_ in stats:
                m *= float(f.get(g, 1.0))
        if m != 1.0:
            p.mean[s_] *= m
    if "fo" in f and "p" in p.extra:
        p.extra["fo_mult"] = float(f["fo"])
def _dobs(path: Path = DATA) -> pd.Series:
    try:
        b = pd.read_parquet(path / "player_bios.parquet")
        return pd.Series(pd.to_datetime(b.dob, errors="coerce").to_numpy(), index=b.player_id.astype(str)).dropna()
    except Exception as e:
        log.warning("player DOBs unavailable: %s", e)
        return pd.Series(dtype="datetime64[ns]")


def _roster_positions(path: Path = DATA) -> Dict[str, str]:
    """Roster-listed position per player (latest season roster, else current bio). Used only for players
    with no PLL games, so a debuting defender is not priced as a midfielder."""
    out: Dict[str, str] = {}
    ok = {"A", "M", "SSDM", "LSM", "D", "G", "FO"}
    try:
        b = pd.read_parquet(path / "player_bios.parquet")
        out.update({str(i): p for i, p in zip(b.player_id, b.current_position) if p in ok})
        r = pd.read_parquet(path / "player_season_rosters.parquet").sort_values("season")
        out.update({str(i): p for i, p in zip(r.player_id, r.position) if p in ok})
    except Exception as e:  # tables optional
        log.warning("roster positions unavailable: %s", e)
    return out



def _dev(y, m):
    m = np.clip(m, 1e-3, None)
    return float(np.mean(m - y * np.log(m)))


def _eb(df, s, kmap, prior):
    k = df.pos.map(kmap).fillna(4.0).to_numpy()
    pr = df.pos.map(prior).to_numpy(dtype=float)
    pr = np.where(np.isnan(pr), np.nanmean(list(prior.values())), pr)
    e = df[f"{s}_e"].to_numpy(dtype=float)
    e = np.where(np.isnan(e), pr, e)
    n = df.n.to_numpy(dtype=float)
    return (n * e + k * pr) / (n + k)


def _fit_r(y, mu):
    mu = np.clip(mu, 1e-3, None)

    def nll(lr):
        r = np.exp(lr)
        return -np.sum(gammaln(y + r) - gammaln(r) + r * np.log(r / (r + mu)) + y * np.log(mu / (r + mu)))
    return float(np.exp(minimize_scalar(nll, bounds=(np.log(0.2), np.log(1e4)), method="bounded").x))
