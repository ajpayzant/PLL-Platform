"""Build the DuckDB warehouse from the parquet files of the `data` release.

The parquet files under data/curated_data/all_requested_seasons/ hold every
table; data/tables.json (written by pipeline/publish.py) says which schema each
belongs in (clean / marts / qc). Tables missing from tables.json (e.g. the
play-by-play tables, which are built after the warehouse) go into `clean`.

The DB is built under a temporary name and moved into place in one step, so a
running app never opens a half-built file.

Usage:
    python -m pll.db            # build if missing
    python -m pll.db --force    # always rebuild
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from pathlib import Path

logger = logging.getLogger("pll.db")

REPO_ROOT = Path(__file__).resolve().parents[1]
DB_PATH = Path(os.getenv("PLL_DB_PATH", REPO_ROOT / "data" / "analytics_database" / "pll_warehouse.duckdb"))
PARQUET_DIR = REPO_ROOT / "data" / "curated_data" / "all_requested_seasons"
TABLES_JSON = REPO_ROOT / "data" / "tables.json"
SCHEMAS = ("clean", "marts", "qc")
CORE_REQUIRED = ("team_game_stats", "player_game_stats", "game_schedule_all")


def _schema_map() -> dict:
    if TABLES_JSON.exists():
        return json.loads(TABLES_JSON.read_text())
    logger.warning("%s not found; putting every table in `clean`", TABLES_JSON)
    return {}


def bootstrap(force: bool = False, db_path: Path = DB_PATH) -> bool:
    """Rebuild the DuckDB warehouse from parquet. Returns True if it (re)built."""
    if db_path.exists() and not force:
        logger.info("DuckDB already exists at %s; skipping bootstrap", db_path)
        return False

    missing = [t for t in CORE_REQUIRED if not (PARQUET_DIR / f"{t}.parquet").exists()]
    if missing:
        logger.error("Required parquet files missing from %s: %s\n"
                     "Download the data release (pll/cloud.py) or run pipeline/run_all.py.",
                     PARQUET_DIR, missing)
        raise FileNotFoundError(f"missing core parquet: {missing}")

    import duckdb

    schema_of = _schema_map()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = db_path.with_name(db_path.name + ".building")
    for p in (tmp, Path(str(tmp) + ".wal")):
        if p.exists():
            p.unlink()

    t0 = time.time()
    con = duckdb.connect(str(tmp))
    try:
        for s in SCHEMAS:
            con.execute(f"CREATE SCHEMA IF NOT EXISTS {s}")
        n = 0
        for fp in sorted(PARQUET_DIR.glob("*.parquet")):
            name = fp.stem
            schema = schema_of.get(name, "clean")
            con.execute(f'CREATE OR REPLACE TABLE {schema}."{name}" AS SELECT * FROM read_parquet(?)',
                        [fp.as_posix()])
            n += 1
        n_tg = con.execute("SELECT COUNT(*) FROM clean.team_game_stats").fetchone()[0]
        n_pg = con.execute("SELECT COUNT(*) FROM clean.player_game_stats").fetchone()[0]
        logger.info("Loaded %d tables (team_game_stats=%d, player_game_stats=%d)", n, n_tg, n_pg)
        con.execute("CHECKPOINT")
    finally:
        con.close()
    os.replace(tmp, db_path)
    logger.info("Bootstrap complete in %.1fs -> %s", time.time() - t0, db_path)
    return True


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
    parser = argparse.ArgumentParser(description="Bootstrap DuckDB from parquet files")
    parser.add_argument("--force", action="store_true", help="Rebuild even if DB already exists")
    args = parser.parse_args()
    bootstrap(force=args.force)
