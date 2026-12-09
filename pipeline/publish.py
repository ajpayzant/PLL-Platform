"""Pack the warehouse into the `data` release bundle, and unpack it again.

This repo is the single home for PLL data. CI (.github/workflows/refresh.yml)
scrapes the API, builds the warehouse, then runs:

    python pipeline/publish.py pack       # -> dist/bundle.tar + dist/manifest.json
    python pipeline/publish.py validate   # compare with the release currently live

and uploads both files to the release tagged `data`. Both apps download it:
the Projections and Analytics apps (pll/cloud.py). Nothing under data/
is committed any more, so the repo does not grow with each build.

Bundle layout (paths relative to data/):
    curated_data/all_requested_seasons/*.parquet   every warehouse table
    reference_tables/current_rosters.csv           team pages roster scrape
    reference_tables/gameday_rosters/*.csv         weekly gameday rosters
    history/*.parquet                              saved pre-game projections (pll/history.py)
    fits/*.pkl.gz                                  fitted model per upcoming game date (app loads, skips fitting)
    source_data/api_responses/**/*.json.gz         raw API cache (CI restores it so only recent games are re-fetched)
    tables.json                                    {table: schema} for pll/db.py

manifest.json is uploaded last, so an app never sees a manifest that points ahead
of its bundle.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA = REPO_ROOT / "data"
CURATED = DATA / "curated_data" / "all_requested_seasons"
REFERENCE = DATA / "reference_tables"
HISTORY = DATA / "history"
FITS = DATA / "fits"
API_CACHE = DATA / "source_data" / "api_responses"   # raw responses: lets CI skip re-fetching settled games
DB_PATH = DATA / "analytics_database" / "pll_warehouse.duckdb"
TABLES_JSON = DATA / "tables.json"
DIST = REPO_ROOT / "dist"

# Tables an app cannot run without. validate() fails the build if any is missing
# or has shrunk against the live release (a partial scrape must never replace a
# full one).
CORE_TABLES = (
    "game_schedule_all",
    "game_manifest_all",
    "team_game_stats",
    "team_game_stats_all",
    "player_game_stats",
    "player_game_stats_all",
    "player_directory",
    "team_defense_season_stats",
    "team_defense_season_stats_all",
)
# Uniqueness that downstream joins rely on.
UNIQUE_KEYS = {
    "player_game_stats_all": ["game_id", "player_id", "team_id"],
    "team_game_stats_all": ["game_id", "team_id"],
    "game_schedule_all": ["season", "slug"],
}


def _git_sha() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT,
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return os.environ.get("GITHUB_SHA", "")[:7]


def write_tables_json() -> dict:
    """Record which DuckDB schema each table belongs to, read from the built DB."""
    import duckdb
    con = duckdb.connect(str(DB_PATH), read_only=True)
    try:
        rows = con.execute(
            "SELECT table_schema, table_name FROM information_schema.tables "
            "WHERE table_schema IN ('clean', 'marts', 'qc')"
        ).fetchall()
    finally:
        con.close()
    mapping = {name: schema for schema, name in sorted(rows)}
    TABLES_JSON.write_text(json.dumps(mapping, indent=1, sort_keys=True))
    return mapping


def _table_summary() -> dict:
    import pandas as pd
    out = {}
    for t in CORE_TABLES:
        fp = CURATED / f"{t}.parquet"
        if not fp.exists():
            continue
        df = pd.read_parquet(fp)
        info = {"rows": int(len(df))}
        if "competition_type" in df.columns:
            info["by_competition"] = {str(k): int(v) for k, v in df["competition_type"].value_counts().items()}
        out[t] = info
    sched = CURATED / "game_schedule_all.parquet"
    if sched.exists():
        df = pd.read_parquet(sched)
        date_col = next((c for c in ("game_date_guess", "game_date_utc", "game_date", "start_time_utc") if c in df.columns), None)
        out["_seasons"] = sorted(int(s) for s in df["season"].dropna().unique()) if "season" in df.columns else []
        if date_col:
            d = pd.to_datetime(df[date_col], errors="coerce", utc=True)
            out["_first_game"] = str(d.min())[:10]
            out["_last_game"] = str(d.max())[:10]
    return out


# Scrape-time stamps that change on every run without the data changing.
VOLATILE_COLUMNS = {"scraped_at", "extracted_at"}


def _content_digest(files: list[Path], schema_of: dict) -> str:
    """Hash of what the apps read, ignoring QC logs and scrape timestamps.

    Used to skip publishing a build whose data is identical to the live release,
    so the apps do not re-download (and the projection engine does not refit) for
    nothing. Parquet bytes can differ between identical frames, so hash the frames.
    """
    import pandas as pd
    digest = hashlib.sha256()
    for fp in files:
        if fp.suffix == ".parquet":
            if schema_of.get(fp.stem) == "qc":
                continue
            df = pd.read_parquet(fp)
        elif fp.suffix == ".csv":
            df = pd.read_csv(fp, dtype=str, keep_default_na=False)
        else:
            continue
        df = df.drop(columns=[c for c in df.columns if c.lower() in VOLATILE_COLUMNS])
        digest.update(fp.name.encode())
        digest.update(",".join(map(str, df.columns)).encode())
        digest.update(pd.util.hash_pandas_object(df.astype(str), index=False).values.tobytes())
    # saved model fits: their bytes vary run to run, so hash which dates exist and the model code
    # they came from (a model change or a new upcoming date is a real change for the app)
    fit_dates = sorted(fp.name for fp in files if fp.suffix == ".gz" and fp.parent.name == "fits")
    if fit_dates:
        digest.update(",".join(fit_dates).encode())
        digest.update((REPO_ROOT / "pll" / "model.py").read_bytes())
    return digest.hexdigest()


def pack() -> Path:
    if not CURATED.exists():
        sys.exit(f"{CURATED} does not exist; run pipeline/run_all.py first")
    if DB_PATH.exists():
        schema_of = write_tables_json()
    elif TABLES_JSON.exists():
        schema_of = json.loads(TABLES_JSON.read_text())
    else:
        sys.exit("No DuckDB and no tables.json: cannot record table schemas")

    files = sorted(CURATED.glob("*.parquet"))
    if REFERENCE.exists():
        files += sorted(p for p in REFERENCE.rglob("*.csv"))
    if HISTORY.exists():
        files += sorted(HISTORY.glob("*.parquet"))
    if FITS.exists():     # derived from the data: left out of the content digest (non-parquet/csv)
        files += sorted(FITS.glob("*.pkl.gz"))
    if API_CACHE.exists():
        files += sorted(API_CACHE.rglob("*.json.gz"))
    files.append(TABLES_JSON)

    DIST.mkdir(exist_ok=True)
    bundle = DIST / "bundle.tar"
    with tarfile.open(bundle, "w") as tar:
        for fp in files:
            arc = fp.relative_to(DATA).as_posix()
            # fixed mtime: the bundle's bytes depend only on its contents
            info = tar.gettarinfo(str(fp), arcname=arc)
            info.mtime, info.uid, info.gid, info.uname, info.gname = 0, 0, 0, "", ""
            with open(fp, "rb") as fh:
                tar.addfile(info, fh)

    manifest = {
        "built_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "content_sha256": _content_digest(files, schema_of),
        "source_commit": _git_sha(),
        "files": len(files),
        "bundle_bytes": bundle.stat().st_size,
        "tables": _table_summary(),
    }
    (DIST / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"Packed {len(files)} files into {bundle} ({bundle.stat().st_size / 1e6:.1f} MB)")
    return bundle


def unpack(bundle: Path, dest: Path = DATA) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(bundle) as tar:
        for m in tar.getmembers():
            target = (dest / m.name).resolve()
            if not str(target).startswith(str(dest.resolve())) or not (m.isfile() or m.isdir()):
                raise RuntimeError(f"refusing unsafe bundle member {m.name}")
        names = [m.name for m in tar.getmembers() if m.isfile()]
        if (dest / "fits").exists():      # fits belong to the data they were made from: replace, don't merge
            for f in (dest / "fits").glob("fit_*.pkl.gz"):
                f.unlink()
        try:
            tar.extractall(dest, filter="data")
        except TypeError:  # Python < 3.12
            tar.extractall(dest)
    # members carry mtime 0 (reproducible bundles); stamp them now so caches keyed on file times refresh
    now = time.time()
    for n in names:
        try:
            os.utime(dest / n, (now, now))
        except OSError:
            pass
    print(f"Unpacked {bundle} into {dest}")


def validate(previous_manifest: Path | None) -> int:
    """Fail (exit 1) when the new build is missing tables, breaks a key, or shrank."""
    import pandas as pd
    problems = []
    new = json.loads((DIST / "manifest.json").read_text())

    for t in CORE_TABLES:
        if t not in new["tables"]:
            problems.append(f"missing core table {t}")
    for t, key in UNIQUE_KEYS.items():
        fp = CURATED / f"{t}.parquet"
        if fp.exists():
            df = pd.read_parquet(fp, columns=[c for c in key])
            dups = int(df.duplicated().sum())
            if dups:
                problems.append(f"{t}: {dups} duplicate rows on {key}")

    # Every game needs exactly two team rows (catches half-scraped games).
    tg = CURATED / "team_game_stats_all.parquet"
    if tg.exists():
        per_game = pd.read_parquet(tg, columns=["game_id", "team_id"]).groupby("game_id")["team_id"].nunique()
        bad = per_game[per_game != 2]
        if len(bad):
            problems.append(f"team_game_stats_all: {len(bad)} games without exactly two teams")

    if previous_manifest and previous_manifest.exists():
        old = json.loads(previous_manifest.read_text())
        for t, info in old.get("tables", {}).items():
            if t.startswith("_") or t not in new["tables"]:
                continue
            before, after = info["rows"], new["tables"][t]["rows"]
            if after < before:
                problems.append(f"{t} shrank from {before} to {after} rows")
        print(f"Compared with release built {old.get('built_at')}")
        new["unchanged"] = old.get("content_sha256") == new["content_sha256"]
    else:
        print("No previous manifest to compare against (first release)")
        new["unchanged"] = False

    (DIST / "manifest.json").write_text(json.dumps(new, indent=1))
    for t, info in new["tables"].items():
        if not t.startswith("_"):
            print(f"  {t:34s} {info['rows']:>7}  {info.get('by_competition', '')}")
    if problems:
        print("VALIDATION FAILED:\n  " + "\n  ".join(problems))
        return 1
    print("Validation passed" + (" (content unchanged)" if new["unchanged"] else ""))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("pack")
    u = sub.add_parser("unpack")
    u.add_argument("bundle", type=Path)
    v = sub.add_parser("validate")
    v.add_argument("--previous", type=Path, default=None, help="manifest.json of the live release")
    args = ap.parse_args()
    if args.cmd == "pack":
        pack()
    elif args.cmd == "unpack":
        unpack(args.bundle)
    elif args.cmd == "validate":
        return validate(args.previous)
    return 0


if __name__ == "__main__":
    sys.exit(main())
