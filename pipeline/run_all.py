"""Rebuild the whole PLL data foundation in order.

    python pipeline/run_all.py                 # everything, 2019..current (cached API responses reused)
    python pipeline/run_all.py --skip-warehouse   # only PBP + reference tables + DuckDB load

Steps:
  1. build_warehouse.py        box scores -> game tables, marts, QC, DuckDB (2019+; PLL_TARGET_SEASONS overrides)
  2. scrape_play_by_play.py    play-by-play for every game in game_manifest_all (exists 2021+; 2019-20 are 404)
  3. build_pbp_tables.py       shots, faceoffs, possessions, player/team PBP aggregates
  4. build_reference.py        standings, season rosters, player bios
  5. load the step 2-4 tables into the DuckDB warehouse (step 1 recreates the file, so this runs every time)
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


def run(script: str, *args: str) -> None:
    print(f"\n=== {script} {' '.join(args)}", flush=True)
    env = {**os.environ, "PYTHONUTF8": "1"}
    env.setdefault("PLL_TARGET_SEASONS", ",".join(str(y) for y in range(2019, date.today().year + 1)))
    subprocess.run([sys.executable, str(PIPE / script), *args], check=True, env=env, cwd=ROOT)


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
    run("scrape_play_by_play.py")
    run("build_pbp_tables.py")
    run("build_reference.py")
    print("\n=== DuckDB load")
    load_duckdb()


if __name__ == "__main__":
    main()
