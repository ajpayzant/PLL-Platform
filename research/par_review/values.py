"""PAR review, part 1: what is each box-score event worth on the scoreboard, measured from play-by-play?

For every event type we measure the change in expected net points (team minus opponent) it causes, using
possession outcomes 2021-26. Compared with what pll/ratings.py credits.

    python research/par_review/values.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from pll import ratings as R  # noqa: E402

C = R.CUR
pd.set_option("display.width", 200)

E = pd.read_parquet(C / "pbp_events_clean.parquet").sort_values(["game_slug", "event_index"]).reset_index(drop=True)
P = pd.read_parquet(C / "pbp_possessions.parquet")
V = P.points.mean()
E["pts"] = np.where(E.eventType.eq("goal"), np.where(E.shotType.astype(str).str.contains("2"), 2, 1), 0)

# ---- 1. faceoff: net points (winner - loser) from the faceoff until the next faceoff -------------------
E["seg"] = E.eventType.eq("faceoff").groupby(E.game_slug).cumsum()
fo = E[E.eventType.eq("faceoff")][["game_slug", "seg", "teamId"]].rename(columns={"teamId": "win"})
gl = E[E.pts > 0].groupby(["game_slug", "seg", "teamId"]).pts.sum().reset_index()
m = fo.merge(gl, on=["game_slug", "seg"], how="left")
m["net"] = np.where(m.teamId.isna(), 0, np.where(m.teamId == m.win, m.pts, -m.pts))
seg = m.groupby(["game_slug", "seg"]).net.sum()
fo_win_net = seg.mean()          # winner's net points over the faceoff's whole "segment"
# A faceoff WIN vs a LOSS swings this by 2x (the loser's segment is the mirror image); value per win above
# a 50% faceoff man is half the swing = fo_win_net.

# ---- 2. possession start value by how it starts ------------------------------------------------------
ev = E.set_index(["game_slug", "event_index"])
st = P.join(ev[["eventType"]], on=["game_slug", "start_event_index"])
start_val = st.groupby("eventType").points.agg(["mean", "size"])

# ---- 3. what a ground ball is worth: possession change? -------------------------------------------------
# Ground balls that START a possession (a loose ball changed hands) vs those that don't (team kept the ball).
gb = E[E.eventType.eq("groundball")].copy()
starts = set(zip(P.game_slug, P.start_event_index))
gb["starts_poss"] = [(a, b) in starts for a, b in zip(gb.game_slug, gb.event_index)]

print(f"League points per possession V = {V:.3f}")
print("\n== Possession value by how it started ==")
print(start_val.round(3).to_string())
print(f"\n== Faceoff ==\nNet points to the winner before the next faceoff: {fo_win_net:.3f} per faceoff "
      f"(PAR credits FO_W x V = {R.FO_W * V:.3f} per win above a loss, i.e. {R.FO_W * V / 2:.3f} per faceoff at a 1-1 split)")
print("\n== Ground balls ==")
print(f"share of ground balls that start a new possession (ball changed hands): {gb.starts_poss.mean():.2f}")
print(f"PAR credits every non-faceoff GB {R.GB_SHARE} x V = {R.GB_SHARE * V:.3f}")
