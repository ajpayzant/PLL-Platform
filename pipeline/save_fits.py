"""Save fitted models for today and the latest game date into data/fits/ (shipped in the release).

Upcoming game dates are already saved by pll/history.snapshot(); these two make the Projections app
open instantly off season and for custom matchups.

    python pipeline/save_fits.py
"""
from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pll import fits, live, model  # noqa: E402

if __name__ == "__main__":
    data = model.load_data()
    s = live.schedule()
    days = {str(dt.date.today())}
    if s.final.any():
        days.add(str(s[s.final].date.max()))
    for day in sorted(days):
        fits.get(day, data)
        print(f"saved fit for {day}")
