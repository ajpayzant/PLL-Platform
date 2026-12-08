"""Shared access to the PLL stats API (api.stats.premierlacrosseleague.com/api/v4).

The token comes from PLL_BEARER_TOKEN in the environment (the GitHub secret in CI) or the repo's
.env file locally (never committed). It is never printed.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://api.stats.premierlacrosseleague.com/api/v4"


def load_env() -> None:
    """Put .env values into os.environ (without overriding anything already set)."""
    f = ROOT / ".env"
    if not f.exists():
        return
    for line in f.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def token() -> str:
    load_env()
    t = os.environ.get("PLL_BEARER_TOKEN", "").strip()
    if t.lower().startswith("bearer "):
        t = t[7:].strip()
    if not t:
        raise RuntimeError("PLL_BEARER_TOKEN missing: add it to .env (local) or the repo secret (CI)")
    return t


def session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"authorization": f"Bearer {token()}", "authsource": "stats",
                      "origin": "https://stats.premierlacrosseleague.com",
                      "referer": "https://stats.premierlacrosseleague.com/",
                      "accept": "application/json", "user-agent": "Mozilla/5.0"})
    return s


def get(path: str, s: requests.Session | None = None, tries: int = 3, **params):
    """GET BASE + path; returns (status, json or None)."""
    s = s or session()
    for i in range(tries):
        try:
            r = s.get(f"{BASE}{path}", params=params, timeout=30)
            try:
                return r.status_code, r.json()
            except ValueError:
                return r.status_code, None
        except requests.RequestException:
            time.sleep(1 + 2 * i)
    return 0, None
