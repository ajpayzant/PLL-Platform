"""Where user lineup / goalie overrides live.

On Streamlit Cloud the container disk is wiped on every redeploy, so overrides go to a secret GitHub
gist (one shared set for every visitor), configured in Streamlit secrets:

    gist_id      = "<id of a secret gist that has a file named pll_lineups.json>"
    github_token = "<fine-grained token with Gists: read and write>"

Without those secrets (running locally) overrides are the file data/overrides/pll_lineups.json.
Keys are "<game_id>|<team_id>"; entries for games more than KEEP_DAYS past are dropped on save.
"""
from __future__ import annotations

import json
import datetime as dt
import os
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
FILE = Path(os.environ.get("PLL_OVERRIDES_FILE", ROOT / "data" / "overrides" / "pll_lineups.json"))
GIST_FILE = "pll_lineups.json"
KEEP_DAYS = int(os.environ.get("PLL_KEEP_DAYS", "10"))   # saved lineups older than this are dropped
CACHE_SECS = 10        # a page renders several times per click; don't hit the API each time
_cache: dict = {"at": 0.0, "data": None}


def _secret(name: str) -> str | None:
    v = os.environ.get(name.upper())
    if v:
        return v
    try:
        import streamlit as st
        return st.secrets.get(name)
    except Exception:
        return None


def backend() -> str:
    return "gist" if _secret("gist_id") and _secret("github_token") else "file"


def on_cloud() -> bool:
    return str(ROOT).startswith("/mount/src")


def _headers() -> dict:
    return {"Authorization": f"Bearer {_secret('github_token')}", "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28"}


def load() -> dict:
    if backend() == "file":
        return json.loads(FILE.read_text()) if FILE.exists() else {}
    if _cache["data"] is not None and time.time() - _cache["at"] < CACHE_SECS:
        return dict(_cache["data"])
    r = requests.get(f"https://api.github.com/gists/{_secret('gist_id')}", headers=_headers(), timeout=20)
    r.raise_for_status()
    f = r.json().get("files", {}).get(GIST_FILE) or {}
    content = f.get("content") or "{}"
    if f.get("truncated") and f.get("raw_url"):
        content = requests.get(f["raw_url"], headers=_headers(), timeout=20).text
    data = json.loads(content or "{}")
    _cache.update(at=time.time(), data=data)
    return dict(data)


def save(data: dict) -> None:
    cutoff = str(dt.date.today() - dt.timedelta(days=min(KEEP_DAYS, 3650)))
    data = {k: v for k, v in data.items() if (v or {}).get("date", "9999") >= cutoff}
    if backend() == "file":
        FILE.parent.mkdir(parents=True, exist_ok=True)
        FILE.write_text(json.dumps(data, indent=1))
        return
    body = {"files": {GIST_FILE: {"content": json.dumps(data, indent=1)}}}
    r = requests.patch(f"https://api.github.com/gists/{_secret('gist_id')}", headers=_headers(), json=body, timeout=20)
    r.raise_for_status()
    _cache.update(at=time.time(), data=data)


def key(game_id: str, team_id: str) -> str:
    return f"{game_id}|{team_id}"


def get(game_id: str, team_id: str) -> dict | None:
    return load().get(key(game_id, team_id))


def put(game_id: str, team_id: str, entry: dict | None) -> None:
    """entry = {"date": "YYYY-MM-DD", "players": [ids], "goalie": id|None, "positions": {id: pos},
    "off": mult, "def": mult}; None clears the override."""
    data = load()
    k = key(game_id, team_id)
    if entry is None:
        data.pop(k, None)
    else:
        data[k] = entry
    save(data)
