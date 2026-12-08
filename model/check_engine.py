"""Invariant checks for the projection engine: run after any model change.

    python model/check_engine.py

Fits the engine once on the full warehouse, then projects a live matchup (current rosters) and a
past one (historical rosters) and asserts the things that must always hold. Exits non-zero on the
first failure, printing what broke.
"""
from __future__ import annotations

import copy
import logging
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)

import engine as E  # noqa: E402

FAILS = []


def check(name, cond, detail=""):
    print(("PASS  " if cond else "FAIL  ") + name + (f"  ({detail})" if detail else ""))
    if not cond:
        FAILS.append(name)


def team_invariants(tag, r):
    for side, tp, players, psims in (("home", r.home_proj, r.home_players, r.home_player_sims),
                                     ("away", r.away_proj, r.away_players, r.away_player_sims)):
        act = [p for p in players if p.active]
        g = sum(p.proj_goals for p in act)
        t2 = sum(p.proj_2pt_goals for p in act)
        pts = sum(p.proj_1pt_goals + 2 * p.proj_2pt_goals for p in act)
        check(f"{tag} {side}: player goals sum = team goals", abs(g - tp.proj_goals) < 0.02, f"{g:.3f} vs {tp.proj_goals:.3f}")
        check(f"{tag} {side}: player 2pt sum = team 2pt", abs(t2 - tp.proj_2pt_goals) < 0.02, f"{t2:.3f} vs {tp.proj_2pt_goals:.3f}")
        check(f"{tag} {side}: player goal-points sum = team scores", abs(pts - tp.proj_scores) < 0.03, f"{pts:.3f} vs {tp.proj_scores:.3f}")
        check(f"{tag} {side}: team scores = 1pt + 2*2pt",
              abs(tp.proj_scores - (tp.proj_1pt_goals + 2 * tp.proj_2pt_goals)) < 0.01)
        check(f"{tag} {side}: 11-35 active players", 11 <= len(act) <= 35, str(len(act)))
        neg = [p.full_name for p in act for k, v in vars(p).items() if k.startswith("proj_") and isinstance(v, float) and v < 0]
        check(f"{tag} {side}: no negative projections", not neg, ",".join(neg[:3]))
        bad = [p.full_name for p in act if p.proj_sog > p.proj_shots + 1e-9]
        check(f"{tag} {side}: SOG <= shots", not bad, ",".join(bad[:3]))
        for ps in psims:
            for st, d in ps.stat_distributions.items():
                if np.any(np.asarray(d) < 0):
                    check(f"{tag} {side}: {ps.full_name} {st} draws non-negative", False)
    gs = r.game_sim
    check(f"{tag}: P(home)+P(away)=1", abs(gs.home_win_prob + gs.away_win_prob - 1) < 1e-9)
    check(f"{tag}: no tied simulations", float(np.mean(gs.home_scores == gs.away_scores)) == 0.0)
    sim_h = float(np.mean(gs.home_scores > gs.away_scores))
    check(f"{tag}: moneyline prob = share of sims home wins (one distribution)",
          abs(gs.home_win_prob - sim_h) < 1e-9 or E.WINPROB_BLEND != "sim", f"{gs.home_win_prob:.4f} vs {sim_h:.4f}")
    check(f"{tag}: mean sim total ~ projected scores",
          abs(np.mean(gs.total_distribution) - (r.home_proj.proj_scores + r.away_proj.proj_scores)) < 0.6,
          f"{np.mean(gs.total_distribution):.2f} vs {r.home_proj.proj_scores + r.away_proj.proj_scores:.2f}")
    gm = r.game_market
    for lab, odds in (("home ML", gm.home_ml), ("away ML", gm.away_ml), ("over", gm.over_odds)):
        check(f"{tag}: {lab} price is real", abs(int(odds)) < 20000, odds)


def main():
    e = E.ProjectionEngine()
    e.load()
    e.fit()
    teams = sorted(e.team_games.team_id.unique())
    h, a = teams[0], teams[1]

    live = e.project(h, a)
    team_invariants("live", live)
    again = e.project(h, a)
    check("repeat call gives identical result", again.game_sim.home_win_prob == live.game_sim.home_win_prob
          and again.home_proj.proj_goals == live.home_proj.proj_goals)

    last = e.team_games.sort_values("game_date_utc").iloc[-1]
    past = e.project(str(last.team_id), str(last.opponent_team_id), game_date=str(last.game_date_utc)[:10])
    team_invariants("past", past)

    # overrides
    act = [p for p in live.home_players if p.active]
    star = max(act, key=lambda p: p.proj_goals)
    ov = {star.player_id: {"active": False}}
    ov0 = copy.deepcopy(ov)
    r = e.project(h, a, player_overrides=ov)
    check("scratched player is inactive", not any(p.player_id == star.player_id and p.active for p in r.home_players))
    check("caller's override dict not mutated", ov == ov0)
    team_invariants("scratch", r)
    r = e.project(h, a, team_adjustments={h: {"off_mult": 1.10}})
    ratio = r.home_proj.proj_goals / live.home_proj.proj_goals
    check("offence lever x1.10 moves goals x1.10", abs(ratio - 1.10) < 0.01, f"{ratio:.3f}")
    r = e.project(h, a, team_rating_overrides={h: {"bayes_fo_pct": 0.70}})
    check("user team FO% override kept", abs(r.home_proj.proj_faceoff_pct - 0.70) < 1e-6, f"{r.home_proj.proj_faceoff_pct}")

    # faceoff symmetry: the two primary specialists' matchup rates are complementary-ish
    def prim(players):
        fo = [p for p in players if p.active and p.position == "FO"]
        return max(fo, key=lambda p: p.proj_faceoff_wins) if fo else None
    ph, pa = prim(live.home_players), prim(live.away_players)
    if ph and pa:
        rev = e.project(a, h)
        ph2, pa2 = prim(rev.away_players), prim(rev.home_players)
        check("FO matchup rate independent of home/away order",
              abs(ph.proj_faceoff_pct - ph2.proj_faceoff_pct) < 1e-6, f"{ph.proj_faceoff_pct:.4f} vs {ph2.proj_faceoff_pct:.4f}")

    print(f"\n{len(FAILS)} failure(s)")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
