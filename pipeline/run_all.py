"""Rebuild the whole PLL data foundation in order.

    python pipeline/run_all.py                    # everything, 2019..current (cached API responses reused)
    python pipeline/run_all.py --skip-warehouse   # only PBP + reference tables + rosters + DuckDB load

Steps:
  1. build_warehouse.py         box scores -> game tables, marts, QC, DuckDB (2019+; PLL_TARGET_SEASONS overrides)
  2. scrape_play_by_play.py     play-by-play for every game in game_manifest_all (exists 2021+; 2019-20 are 404)
  3. build_pbp_tables.py        shots, faceoffs, possessions, player/team PBP aggregates
  4. build_reference.py         standings, season rosters, player bios
  5. pll_current_roster_cache.py, pll_gameday_roster_cache.py   team-page and gameday rosters
  6. load the step 2-4 tables into the DuckDB warehouse (step 1 recreates the file, so this runs every time)

Steps 2-3 and 5 only warn on failure (a play-by-play or roster-site outage keeps the previous files and
must not block box-score data). Needs PLL_BEARER_TOKEN in the environment or .env.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PIPE = ROOT / "pipeline"
CURATED = ROOT / "data" / "curated_data" / "all_requested_seasons"
DUCKDB = ROOT / "data" / "analytics_database" / "pll_warehouse.duckdb"
EXTRA_TABLES = {
    "standings": "marts", "player_season_rosters": "marts", "player_bios": "marts",
    "pbp_scrape_log": "qc",
    "pbp_events": "clean", "pbp_events_clean": "clean", "pbp_shots": "clean", "pbp_faceoffs": "clean",
    "pbp_possessions": "clean", "pbp_player_game": "clean", "pbp_team_game": "clean",
}


def run(script: str, *args: str, required: bool = True) -> bool:
    print(f"\n=== {script} {' '.join(args)}", flush=True)
    env = {**os.environ, "PYTHONUTF8": "1"}
    env.setdefault("PLL_TARGET_SEASONS", ",".join(str(y) for y in range(2019, date.today().year + 1)))
    ok = subprocess.run([sys.executable, str(PIPE / script), *args], env=env, cwd=ROOT).returncode == 0
    if not ok:
        if required:
            raise SystemExit(f"{script} failed")
        print(f"::warning::{script} failed; keeping the previous files", flush=True)
    return ok


def load_duckdb() -> None:
    import duckdb
    con = duckdb.connect(str(DUCKDB))
    for t, schema in EXTRA_TABLES.items():
        f = CURATED / f"{t}.parquet"
        if f.exists():
            con.execute(f"create schema if not exists {schema}")
            con.execute(f"create or replace table {schema}.{t} as select * from read_parquet(?)", [str(f)])
            print(f"  duckdb {schema}.{t}: {con.execute(f'select count(*) from {schema}.{t}').fetchone()[0]:,} rows")
    con.close()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-warehouse", action="store_true")
    a = ap.parse_args(argv)
    if not a.skip_warehouse:
        run("build_warehouse.py")
    if run("scrape_play_by_play.py", required=False):
        run("build_pbp_tables.py", required=False)
    run("build_reference.py")
    run("pll_current_roster_cache.py", required=False)
    run("pll_gameday_roster_cache.py", "--all-weeks", required=False)
    print("\n=== DuckDB load")
    load_duckdb()


if __name__ == "__main__":
    main()
