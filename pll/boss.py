"""BOSS Tool export: one JSON per game with every player prop priced off the model's simulations.

For every player and stat: the balanced O/U line, the X+ milestone ladder, and `ge_probs` — the fair
P(X >= k) for k = 1..K — from which the BOSS Tool re-derives a consistent set of prices after a manual
edit (Over 1.5 and 2+ are the same event).

Changes from the old PLL-Projections export (schema 3):
  * `fair_prob` / `fair_over_prob` are the RAW model probabilities, identical to `ge_probs`; the 2-98%
    clamp now applies only to the quoted odds (schema 2 published clamped values that disagreed with
    `ge_probs`, so a re-derivation drifted from what was displayed).
  * The ladder runs to the top of the simulated range, so no line is silently priced at 0% (schema 2
    capped faceoff wins at 26 and saves at 22).
  * Even money is always +100 (schema 2 flipped between -100 and +100 around 50%).
  * Game markets added: moneyline, spread and total from the same simulation.
Markets resting on fewer than MIN_SIM_SUPPORT sims on either side are exported with offerable=false.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Dict, Optional

import numpy as np

from pll import pricing as PR

SCHEMA_VERSION = 3
STATS: Dict[str, str] = {
    "goals": "Goals", "assists": "Assists", "points": "Points", "shots": "Shots",
    "shots_on_goal": "Shots on Goal", "two_point_goals": "2-Point Goals", "ground_balls": "Ground Balls",
    "caused_turnovers": "Caused Turnovers", "saves": "Saves", "faceoffs_won": "Faceoff Wins",
}
MIN_MEAN = 0.05          # stats projected below this are left out (keeps the file to real markets)


def _stat_block(dist: np.ndarray, mean: float, hold: float) -> Dict[str, Any]:
    n = int(np.isfinite(dist).sum())
    lad = PR.ladder(dist, PR.ladder_len(dist))
    line = PR.balanced_line(lad)
    po = PR.p_over(lad, line)
    ok, why = PR.offerable(po, n)
    o, u = PR.with_hold(po, hold)
    ms = []
    for k, p in enumerate(lad, start=1):
        k_ok, k_why = PR.offerable(p, n)
        y, no = PR.with_hold(p, hold)
        ms.append({"threshold": k, "label": f"{k}+", "fair_prob": round(p, 5),
                   "yes_odds": PR.american(y), "no_odds": PR.american(no),
                   "offerable": k_ok, "suppress_reason": k_why})
    return {"proj": round(float(mean), 3), "n_sims": n, "ge_probs": [round(p, 5) for p in lad],
            "ou": {"line": line, "fair_over_prob": round(po, 5), "over_odds": PR.american(o),
                   "under_odds": PR.american(u), "offerable": ok, "suppress_reason": why},
            "milestones": ms}


def _game_block(gp, hold: float, spread: float, total_line: float) -> Dict[str, Any]:
    h, a = np.asarray(gp.sims_home), np.asarray(gp.sims_away)
    p_home = float(np.mean(h > a))
    p_cover = float(np.mean(h - a + spread > 0))
    p_over = float(np.mean(h + a > total_line))

    def two_way(p):
        y, n = PR.with_hold(p, hold)
        return {"fair_prob": round(p, 5), "yes_odds": PR.american(y), "no_odds": PR.american(n)}
    return {"proj_home": round(gp.home_scores, 2), "proj_away": round(gp.away_scores, 2),
            "proj_total": round(gp.total, 2), "proj_margin": round(gp.margin, 2),
            "moneyline_home": two_way(p_home),
            "spread": {"home_line": spread, **two_way(p_cover)},
            "total": {"line": total_line, **two_way(p_over)}}


def build(gp, names: Dict[str, str] | None = None, hold: float = 0.045,
          hold_by_stat: Optional[Dict[str, float]] = None, game_meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """gp: pll.model.GameProjection with simulations."""
    if gp.sims_home is None:
        raise ValueError("BOSS export needs a simulated projection (sims=True)")
    hold_by_stat = hold_by_stat or {}
    players = []
    for p in gp.players:
        stats = {}
        for s, label in STATS.items():
            d = p.dist.get(s)
            m = p.mean.get(s)
            if d is None or m is None or m < MIN_MEAN:
                continue
            stats[s] = _stat_block(np.asarray(d, dtype=float), m, hold_by_stat.get(s, hold))
        if stats:
            players.append({"player_id": p.player_id, "full_name": (names or {}).get(p.player_id, p.name),
                            "team_id": p.team_id, "position": p.pos, "stats": stats})
    players.sort(key=lambda r: (r["team_id"] != gp.home, r["full_name"]))
    spread = float(np.floor(-gp.margin) + 0.5)          # home line nearest the projected margin
    total_line = float(np.floor(gp.total) + 0.5)
    meta = {"schema_version": SCHEMA_VERSION, "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "home_team": gp.home, "away_team": gp.away, "game_date": gp.date, "hold_pct": hold,
            "hold_by_stat": hold_by_stat, "stat_labels": STATS, "n_sims": int(len(gp.sims_home))}
    meta.update(game_meta or {})
    return {"meta": meta, "game": _game_block(gp, hold, spread, total_line), "players": players}


def to_json(gp, **kw) -> str:
    return json.dumps(build(gp, **kw), indent=2)


def filename(gp) -> str:
    return f"boss_{gp.away}_at_{gp.home}_{gp.date}.json"
