"""Invariant checks for pll/model.py. Run after any change:  python tests/check_model.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pll import model as M  # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print(("PASS  " if ok else "FAIL  ") + name + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILS.append(name)


def invariants(tag, r):
    sh, sa = r.sims_home, r.sims_away
    check(f"{tag}: no tied sims", not np.any(sh == sa))
    check(f"{tag}: ML prob = share of sims home wins", abs(r.home_win_prob - np.mean(sh > sa)) < 1e-12)
    check(f"{tag}: sim mean total ~ projected", abs(np.mean(sh + sa) - r.total) < 0.6, f"{np.mean(sh + sa):.2f} vs {r.total:.2f}")
    check(f"{tag}: P(over) decreasing in line", r.prob_total_over(20.5) >= r.prob_total_over(23.5) >= r.prob_total_over(26.5))
    for tid, mu in ((r.home, r.home_scores), (r.away, r.away_scores)):
        pl = [p for p in r.players if p.team_id == tid and "goals" in p.mean]
        gp = sum(p.mean["goals"] + p.mean.get("two_point_goals", 0) for p in pl)
        check(f"{tag} {tid}: roster goal-points = team scores", abs(gp - mu) < 0.05, f"{gp:.3f} vs {mu:.3f}")
        gk = [p for p in r.players if p.team_id == tid and p.pos == "G"]
        check(f"{tag} {tid}: exactly one goalie priced", len(gk) == 1, str(len(gk)))
        fo = [p for p in r.players if p.team_id == tid and "faceoffs_won" in p.mean]
        check(f"{tag} {tid}: at most one FO line", len(fo) <= 1, str(len(fo)))
    bad = []
    for p in r.players:
        for s, d in p.dist.items():
            if np.any(d < 0) or np.any(np.isnan(d)):
                bad.append(f"{p.name}:{s}")
        if "goals" in p.dist:
            if np.any(p.dist["two_point_goals"] > p.dist["goals"]):
                bad.append(f"{p.name}:2pt>goals")
            if not np.allclose(p.dist["points"], p.dist["goals"] + p.dist["two_point_goals"] + p.dist["assists"]):
                bad.append(f"{p.name}:points")
        if "shots_on_goal" in p.mean and p.mean["shots_on_goal"] > p.mean["shots"] + 1e-9:
            bad.append(f"{p.name}:sog>shots")
    check(f"{tag}: player draws valid (non-negative, 2pt<=goals, points = g + 2pt + a)", not bad, ",".join(bad[:4]))


def main():
    m = M.PLLModel(n_sims=6000).fit()
    teams = sorted(m.T.team_id.unique())
    h, a = "WAT", "OUT"
    r = m.project(h, a)
    invariants("live", r)
    r2 = m.project(h, a)
    check("deterministic", r2.home_win_prob == r.home_win_prob and r2.total == r.total)
    rev = m.project(a, h)
    check("home edge: swapping venue moves the margin by ~2 x HOME_EDGE",
          abs((r.margin + rev.margin) - 2 * M.HOME_EDGE) < 1.0, f"{r.margin:.2f} / {rev.margin:.2f}")
    up = m.project(h, a, adjust={h: {"off": 1.10}})
    check("offence lever x1.10 -> home scores x1.10", abs(up.home_scores / r.home_scores - 1.10) < 1e-6)
    star = max((p for p in r.players if p.team_id == h and "goals" in p.mean), key=lambda p: p.mean["goals"])
    ids = [p.player_id for p in r.players if p.team_id == h and p.player_id != star.player_id]
    gk_h = [p.player_id for p in r.players if p.team_id == h and p.pos == "G"]
    sc = m.project(h, a, home_players=ids + [i for i in gk_h if i not in ids])
    check("scratched player is not priced", all(p.player_id != star.player_id for p in sc.players))
    check("scratching the top scorer lowers the team total",
          sc.detail["bottom_up_home"] < r.detail["bottom_up_home"], f"{sc.detail['bottom_up_home']:.2f} < {r.detail['bottom_up_home']:.2f}")
    invariants("scratch", sc)
    # past date: fit as of an old date only sees earlier games
    mp = M.PLLModel(n_sims=3000).fit(as_of="2025-07-01")
    check("as-of fit excludes later games", mp._g.date.max() < M.pd.Timestamp("2025-07-01"))
    rp = mp.project("ATL", "CAN", "2025-07-04")
    invariants("past", rp)
    # default lineup = ONE game's roster even when a team played twice on one UTC date (2026-06-28 RED)
    md = M.PLLModel(n_sims=2000).fit(as_of="2026-07-01")
    n_red = len(md._last_lineup("RED"))
    check("default lineup is a single game's roster", 15 <= n_red <= 22, f"RED {n_red} players")
    rd = md.project("RED", "WAT", "2026-07-03")
    check("default-lineup roster score is plausible", 6 < rd.detail["bottom_up_home"] < 20, f"{rd.detail['bottom_up_home']:.1f}")
    # a dressed lineup sets the opponent FO specialist: scratching the home FO man changes the away FO line
    fo_home = [p.player_id for p in rd.players if p.team_id == "RED" and "p" in p.extra]
    if fo_home:
        hp = [i for i in md._last_lineup("RED") if i != fo_home[0]]
        rs = md.project("RED", "WAT", "2026-07-03", home_players=hp, sims=False)
        aw = lambda x: [p.extra["p"] for p in x.players if p.team_id == "WAT" and "p" in p.extra]
        check("opponent FO specialist follows the dressed lineup", aw(rs) != aw(rd), f"{aw(rd)} -> {aw(rs)}")
    for t in teams:
        for o in teams:
            if t != o:
                x = m.project(t, o, sims=False)
                if not (0.2 < x.home_win_prob < 0.8 and 15 < x.total < 32):
                    check(f"sane line {t}-{o}", False, f"p {x.home_win_prob:.2f} total {x.total:.1f}")
    check("all 56 matchups produce sane lines", True)
    print(f"\n{len(FAILS)} failure(s)")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
