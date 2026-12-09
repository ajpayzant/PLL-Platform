"""Fitted models per projection date, saved to data/fits/ and shipped in the data release.

Fitting takes a few seconds (longer on Streamlit Cloud); a saved fit loads in milliseconds. The refresh
workflow fits every upcoming game date once (via pll/history.snapshot) and the app loads those; any
other date (past games, custom matchups) is fitted on demand and saved locally for next time.
A fit is only valid for the data it was made from, so the workflow clears the folder each build.
"""
from __future__ import annotations

from pathlib import Path

from pll import model as M

FITS = Path(__file__).resolve().parents[1] / "data" / "fits"


def path(date: str) -> Path:
    return FITS / f"fit_{date}.pkl.gz"


def clear() -> None:
    if FITS.exists():
        for f in FITS.glob("fit_*.pkl.gz"):
            f.unlink()


def get(date: str, data=None, n_sims: int = 10000, save: bool = True) -> M.PLLModel:
    """The model fitted on games before `date`: the saved fit if there is one, else fit (and save)."""
    p = path(date)
    data_file = M.DATA / "player_game_stats_all.parquet"
    if p.exists() and data_file.exists() and p.stat().st_mtime < data_file.stat().st_mtime - 1:
        p.unlink(missing_ok=True)   # fitted on older data
    if p.exists():
        try:
            return M.PLLModel.load_state(p, data=data, n_sims=n_sims)
        except Exception:      # saved by an older model version: refit
            p.unlink(missing_ok=True)
    m = M.PLLModel(data=data, n_sims=n_sims).fit(date)
    if save:
        try:
            m.save_state(p)
        except OSError:
            pass               # read-only disk: fine, just slower next time
    return m
