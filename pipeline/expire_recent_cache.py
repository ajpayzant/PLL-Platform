"""Drop cached API responses for recent games so the next build re-fetches them.

The builders cache every API response under data/source_data/api_responses/ and never re-fetch a cached
game (pipeline/build_warehouse.py fetch_json_with_cache). PLL publishes stat corrections for a few days
after a game, so without this a correction would never reach the warehouse. Games older than the window
keep their cache (they are settled), which keeps a refresh to a handful of API calls.

    python pipeline/expire_recent_cache.py            # games in the last 10 days (PLL_REFRESH_DAYS)
    python pipeline/expire_recent_cache.py --days 30
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "source_data" / "api_responses"
SCHEDULE = ROOT / "data" / "curated_data" / "all_requested_seasons" / "game_schedule_all.parquet"


def expire(days: int, today: dt.date | None = None) -> list[str]:
    if not SCHEDULE.exists() or not CACHE.exists():
        return []
    today = today or dt.datetime.now(dt.timezone.utc).date()
    s = pd.read_parquet(SCHEDULE, columns=["season", "slug", "game_date_guess"])
    d = pd.to_datetime(s.game_date_guess, utc=True).dt.date
    recent = s[(d <= today) & (d >= today - dt.timedelta(days=days))]
    gone = []
    for r in recent.itertuples():
        p = CACHE / f"season_{int(r.season)}" / f"game_{r.slug}"
        files = list(p.glob("*.json.gz")) if p.exists() else []
        for f in files:            # delete the files, not the folder (Windows can hold a lock on a fresh dir)
            f.unlink()
        if files:
            gone.append(r.slug)
    return gone


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=int(os.environ.get("PLL_REFRESH_DAYS", "10")))
    a = ap.parse_args()
    g = expire(a.days)
    print(f"expired cached API responses for {len(g)} recent games" + (f": {', '.join(g)}" if g else ""))
