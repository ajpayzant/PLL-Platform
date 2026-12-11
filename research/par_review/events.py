"""PAR review, part 9: event context behind ground balls, turnovers and shots (play-by-play 2021-26).

    - What precedes each ground ball (own missed shot = offensive rebound, opponent missed shot, turnover,
      faceoff, other loose ball), and whether the picker's team then has the ball (possession change)
    - Value of a possession after a turnover vs the average (the TRANSITION premium)
    - 1-point vs 2-point shot value (PAR prices every shot at the league average)
    - Team pace: possessions per game by team-season (per-game stats favour fast teams)

    python research/par_review/events.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from pll import ratings as R  # noqa: E402

pd.set_option("display.width", 200)
E = pd.read_parquet(R.CUR / "pbp_events_clean.parquet").sort_values(["game_slug", "event_index"]).reset_index(drop=True)
P = pd.read_parquet(R.CUR / "pbp_possessions.parquet")
B = pd.read_parquet(R.CUR / "player_game_stats_all.parquet")
team_of = B.drop_duplicates(["player_id", "season"]).set_index(["player_id", "season"]).team_id
pos_of = B.dropna(subset=["position"]).query("position != ''").groupby("player_id").position.agg(lambda x: x.mode().iat[0])
V = P.points.mean()

# ---- ground balls ----
E["prev_type"] = E.groupby("game_slug").eventType.shift(1)
E["prev_team"] = E.groupby("game_slug").teamId.shift(1)
gb = E[E.eventType.eq("groundball")].copy()
gb["team"] = [team_of.get((p, s)) for p, s in zip(gb.gbPlayerId, gb.season)]
gb["pos"] = gb.gbPlayerId.map(pos_of)


def ctx(r):
    if r.prev_type == "shot":
        return "after own team's missed shot" if r.prev_team == r.team else "after opponent's missed shot"
    if r.prev_type == "faceoff":
        return "faceoff"
    if r.prev_type == "turnover":
        return "after a turnover"
    return "other loose ball"


gb["ctx"] = gb.apply(ctx, axis=1)
print("== Ground balls by what came just before (share of each position's GBs) ==")
print((pd.crosstab(gb.pos, gb.ctx, normalize="index") * 100).round(0).to_string())
print(f"\nall GBs: {len(gb)};  shares: {gb.ctx.value_counts(normalize=True).round(2).to_dict()}")

# ---- turnovers: forced vs unforced, possession after ----
to = E[E.eventType.eq("turnover")].copy()
to["caused"] = to.description.str.contains("Caused turnover", na=False)
st = P.merge(E[["game_slug", "event_index", "eventType"]].rename(columns={"event_index": "start_event_index"}),
             on=["game_slug", "start_event_index"], how="left")
# possession that follows each turnover: the next possession of the other team
P2 = P.sort_values(["game_slug", "start_event_index"]).copy()
P2["prev_end"] = P2.groupby("game_slug").end_type.shift(1)
after_to = P2[P2.prev_end.eq("turnover")]
print("\n== Turnovers ==")
print(f"turnovers {len(to)}, caused share {to.caused.mean():.2f}")
print(f"points on the possession after a turnover: {after_to.points.mean():.3f} vs all possessions {V:.3f} "
      f"-> transition premium {after_to.points.mean() - V:+.3f} (PAR uses {R.TRANSITION})")
print(f"PAR credits a caused turnover +{V + R.TRANSITION:.3f} to the defender AND -{V + R.TRANSITION:.3f} to the "
      f"player who lost it: the same ~{V + R.TRANSITION:.2f}-point swing counted twice")

# ---- shots by type ----
sh = E[E.eventType.isin(["shot", "goal"])].copy()
sh["two"] = sh.shotType.astype(str).str.contains("2")
sh["pts"] = np.where(sh.eventType.eq("goal"), np.where(sh.two, 2, 1), 0)
print("\n== Shot value by type ==")
print(sh.groupby("two").agg(shots=("pts", "size"), goal_rate=("eventType", lambda x: x.eq("goal").mean()),
                             pts_per_shot=("pts", "mean")).round(3).to_string())
print(f"league average pts/shot (what PAR credits every shot): {sh.pts.mean():.3f}")

# ---- pace ----
T = pd.read_parquet(R.CUR / "team_game_stats_all.parquet")
pp = P.groupby(["season", "game_slug", "team_id"]).size().groupby(["season", "team_id"]).mean()
print("\n== Pace: possessions per game by team-season (2021-26) ==")
print(pp.describe().round(1).to_string())
print(f"fastest / slowest team-season: {pp.max() / pp.min():.2f}x;  sd / mean = {pp.std() / pp.mean():.2f}")
