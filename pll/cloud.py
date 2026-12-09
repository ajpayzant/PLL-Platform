"""Keep the app's warehouse in step with the `data` release.

CI (.github/workflows/refresh.yml) builds the warehouse and publishes it to this
repo's release tagged `data`:

    manifest.json   {"built_at": ..., "content_sha256": ..., "tables": {...}}
    bundle.tar      parquet for every table + rosters + tables.json

`ensure_data()` runs at the top of both apps. At most every
CHECK_SECONDS it reads the remote manifest; when built_at differs from ours (or the
DB is missing) it downloads the bundle, unpacks it, rebuilds DuckDB and clears the
caches. Offline, or before the first release exists, it keeps whatever is on disk.

Sync is on by default. Set PLL_DATA_SYNC=0 to work on locally built data
(pipeline/run_all.py) without it being replaced.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
DB_PATH = Path(os.getenv("PLL_DB_PATH", DATA / "analytics_database" / "pll_warehouse.duckdb"))
LOCAL_MANIFEST = DATA / "manifest.json"
DEFAULT_REPO = "ajpayzant/PLL-Platform"
TAG = "data"
CHECK_SECONDS = 600

_lock = threading.Lock()
_last_check = 0.0


def _secret(name: str) -> str | None:
    v = os.environ.get(name.upper())
    if v:
        return v
    try:
        import streamlit as st
        return st.secrets.get(name)
    except Exception:
        return None


def enabled() -> bool:
    return os.environ.get("PLL_DATA_SYNC", "1") != "0"


def _url(name: str) -> str:
    base = os.environ.get("PLL_DATA_BASE_URL")  # testing: serve a bundle from elsewhere
    if base:
        return f"{base.rstrip('/')}/{name}"
    return f"https://github.com/{_secret('data_repo') or DEFAULT_REPO}/releases/download/{TAG}/{name}"


def local_manifest() -> dict:
    try:
        return json.loads(LOCAL_MANIFEST.read_text())
    except Exception:
        return {}


def _download(name: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(_url(name), stream=True, timeout=120) as r:
        r.raise_for_status()
        fd, tmp = tempfile.mkstemp(dir=dest.parent)
        with os.fdopen(fd, "wb") as fh:
            shutil.copyfileobj(r.raw, fh, length=1 << 20)
    os.replace(tmp, dest)


def _install(remote: dict, before_swap=None, duckdb: bool = True) -> None:
    sys.path.insert(0, str(ROOT / "pipeline"))
    try:
        import publish
    finally:
        sys.path.pop(0)
    from pll import db as bootstrap_db
    DATA.mkdir(parents=True, exist_ok=True)       # fresh checkout (Streamlit Cloud): no data/ yet
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=DATA) as tmp:
        bundle = Path(tmp) / "bundle.tar"
        _download("bundle.tar", bundle)
        publish.unpack(bundle, DATA)
    if duckdb:
        staged = DB_PATH.with_name(DB_PATH.name + ".new")
        bootstrap_db.bootstrap(force=True, db_path=staged)
        if before_swap:
            before_swap()  # close open connections first (Windows cannot replace an open file)
        os.replace(staged, DB_PATH)
    LOCAL_MANIFEST.write_text(json.dumps({**remote, "duckdb": duckdb}))


def ensure_data(before_swap=None, force: bool = False, duckdb: bool = True) -> bool:
    """Download the release if it is newer than our copy. Returns True when it installed one.
    duckdb=False (the Projections app reads parquet only) skips building the DuckDB file."""
    global _last_check
    if not enabled():
        return False

    def have() -> bool:
        return DB_PATH.exists() if duckdb else LOCAL_MANIFEST.exists()
    if not force and have() and time.time() - _last_check < CHECK_SECONDS:
        return False
    with _lock:
        if not force and have() and time.time() - _last_check < CHECK_SECONDS:
            return False
        _last_check = time.time()
        try:
            remote = requests.get(_url("manifest.json"), timeout=20).json()
        except Exception:
            return False  # offline or no release yet: keep what we have
        local = local_manifest()
        if have() and remote.get("built_at") == local.get("built_at"):
            return False
        try:
            _install(remote, before_swap, duckdb=duckdb or DB_PATH.exists())
        except Exception as exc:
            print(f"[cloud] data sync failed, keeping current data: {exc}", file=sys.stderr)
            return False
        return True


if __name__ == "__main__":
    print("installed" if ensure_data(force=True) else "already current (or offline)")
    print(local_manifest().get("built_at"))
