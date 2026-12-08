"""Decide whether a scheduled data build should run.

In season (a game within the last 3 days or the next 7) every scheduled run builds.
Out of season only the Monday run does, which still picks up stat corrections,
roster moves and the next season's schedule once it is published. Manual and push
runs always build.

Reads the schedule from the previous release (prev/ after `gh release download`).
Writes `run=true|false` to $GITHUB_OUTPUT.
"""
from __future__ import annotations

import datetime as dt
import os
import sys
import tarfile
from pathlib import Path

import pandas as pd

WINDOW_BEFORE = dt.timedelta(days=3)
WINDOW_AFTER = dt.timedelta(days=7)
SCHEDULE_MEMBER = "curated_data/all_requested_seasons/game_schedule_all.parquet"


def in_season(bundle: Path, now: dt.datetime) -> bool | None:
    if not bundle.exists():
        return None
    with tarfile.open(bundle) as tar:
        try:
            fh = tar.extractfile(SCHEDULE_MEMBER)
        except KeyError:
            return None
        df = pd.read_parquet(fh)
    col = next((c for c in ("game_date_guess", "game_date_utc", "game_date", "start_time_utc") if c in df.columns), None)
    if col is None:
        return None
    dates = pd.to_datetime(df[col], errors="coerce", utc=True).dropna()
    return bool(((dates >= now - WINDOW_BEFORE) & (dates <= now + WINDOW_AFTER)).any())


def main() -> int:
    event = os.environ.get("GITHUB_EVENT_NAME", "workflow_dispatch")
    now = dt.datetime.now(dt.timezone.utc)
    if event != "schedule":
        run, why = True, f"{event} run"
    else:
        season = in_season(Path(sys.argv[1] if len(sys.argv) > 1 else "prev/bundle.tar"), now)
        if season is None:
            run, why = True, "no previous schedule to check"
        elif season:
            run, why = True, "in season"
        else:
            run, why = now.weekday() == 0, "off season: " + ("Monday build" if now.weekday() == 0 else "skipping")
    print(f"run={str(run).lower()} ({why})")
    out = os.environ.get("GITHUB_OUTPUT")
    if out:
        with open(out, "a") as fh:
            fh.write(f"run={str(run).lower()}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
