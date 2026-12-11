"""PLL Analytics: league, team and player history from the warehouse. No projections.

    streamlit run analytics_app.py

A reference to keep open next to the Projections app when setting lineups or overrides. Pages live in
analytics/pages/; shared logic (queries, metric definitions, formatting) in analytics/. Data comes from
the `data` release (pll/cloud.py); set PLL_DATA_SYNC=0 to use locally built data.
"""
from __future__ import annotations

import os
from pathlib import Path

import streamlit as st

from analytics import page as P
from pll import cloud, ui

st.set_page_config(page_title="PLL Analytics", page_icon="🥍", layout="wide", initial_sidebar_state="expanded")
ui.setup()


def _close_db():
    from analytics.db import get_connection
    try:
        get_connection().close()
    except Exception:
        pass
    get_connection.clear()


@st.cache_data(ttl=600, show_spinner="Checking for new data...")
def _sync() -> bool:
    return cloud.ensure_data(before_swap=_close_db)


if _sync():
    st.cache_data.clear()

PAGE_DIR = Path(__file__).resolve().parent / "analytics" / "pages"
_start = os.environ.get("APP_PAGE", "home")   # headless tests pick the page to open
SECTIONS = {
    "League": [("home", "home.py", "Home", ":material/home:"),
               ("league", "league_overview.py", "League overview", ":material/leaderboard:"),
               ("schedule", "schedule.py", "Schedule & results", ":material/calendar_month:"),
               ("game", "game_centre.py", "Game Center", ":material/scoreboard:"),
               ("leaderboards", "leaderboards.py", "Leaderboards", ":material/emoji_events:")],
    "Teams": [("teams", "team_profiles.py", "Team profiles", ":material/groups:"),
              ("styles", "team_styles.py", "Team styles", ":material/insights:"),
              ("possessions", "possessions.py", "Possessions & shooting", ":material/timer:"),
              ("compare_teams", "compare_teams.py", "Compare teams", ":material/compare_arrows:"),
              ("matchup", "matchup_preview.py", "Matchup history", ":material/sports:")],
    "Players": [("ratings", "player_ratings.py", "Player ratings (PAR)", ":material/format_list_numbered:"),
                ("players", "player_profiles.py", "Player profiles", ":material/person:"),
                ("assists", "assist_network.py", "Assist network", ":material/hub:"),
                ("specialists", "specialists.py", "Goalies & faceoffs", ":material/shield:"),
                ("compare_players", "compare_players.py", "Compare players", ":material/people:")],
    "Reference": [("guide", "data_guide.py", "Stat definitions", ":material/menu_book:"),
                  ("rankings", "player_rankings.py", "Role percentiles (old)", ":material/history:"),
                  ("qa", "data_qa.py", "Data checks", ":material/fact_check:")],
}
P.PAGES.update({k: st.Page(PAGE_DIR / f, title=t, icon=ic, url_path=k, default=_start == k)
                for items in SECTIONS.values() for k, f, t, ic in items})
st.navigation({sec: [P.PAGES[k] for k, *_ in items] for sec, items in SECTIONS.items()}, expanded=True).run()
