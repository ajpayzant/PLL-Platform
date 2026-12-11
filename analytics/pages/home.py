"""PLL Analytics home: the state of the latest season (champion, standouts, leaders) and where to go next."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from analytics import analysis
from analytics import metrics as M
from analytics import page as P
from analytics import pbp, people
from analytics import segments
from analytics import ui
from analytics.db import query_df, schedule_display_table, startup_counts

ctx = P.init_page(
    "PLL Analytics",
    "Player and team analysis for the Premier Lacrosse League — regular and "
    "advanced stats, on offence and defence.",
)

season = ctx.latest_season

# ============================================================
# SEASON STATE
# ============================================================

teams = pd.DataFrame()
if season is not None:
    teams = query_df("SELECT * FROM marts.team_season_stats WHERE season = ?", [season])
    teams = analysis.add_per_100_possessions(teams)

counts = startup_counts()
schedule = schedule_display_table()
season_schedule = (schedule[schedule["season"] == season].copy()
                   if season is not None else pd.DataFrame())
# The schedule holds every fixture, playoffs included, while `played` below counts
# the games in the selected scope — so the denominator has to be narrowed to the
# same scope or "18 of 23 games played" compares two different seasons.
season_schedule = segments.filter_frame(season_schedule)

played = 0
if season is not None:
    played = int(query_df(
        "SELECT COUNT(DISTINCT game_id) AS n FROM clean.game_manifest WHERE season = ?",
        [season],
    )["n"].iloc[0])

k = st.columns(4)
with k[0]:
    ui.stat_card(
        "Season", str(season) if season is not None else "—",
        sub=(f"{played:,} of {len(season_schedule):,} games played"
             if len(season_schedule) else None),
    )
with k[1]:
    ui.stat_card("Seasons Covered", f"{len(ctx.seasons):,}",
                 sub=(f"{min(ctx.seasons)}–{max(ctx.seasons)}" if ctx.seasons else None))
with k[2]:
    ui.stat_card("Players", f"{counts['players']:,}")
with k[3]:
    league_eff = (pd.to_numeric(teams.get("scores_per_100_poss"), errors="coerce").mean()
                  if len(teams) else np.nan)
    ui.stat_card("League Scores/100 Poss",
                 M.format_value("scores_per_100_poss", league_eff),
                 sub="pace-adjusted")

# ============================================================
# WHO IS PLAYING WELL
# ============================================================

if len(teams):
    ui.section(
        f"{season} at a glance",
        "Best in the league on each side of the ball, per 100 offensive sequences "
        "where possible so pace doesn't flatter the fast teams.",
    )

    highlights = [
        ("scores_per_100_poss", "Best offence"),
        ("scores_against_per_100_poss", "Best defence"),
        ("shot_pct_calc", "Best shooting"),
        ("faceoff_pct_calc", "Best at the faceoff"),
    ]
    available = [(m, h) for m, h in highlights if m in teams.columns]
    if available:
        cards = st.columns(len(available))
        for col, (metric, headline) in zip(cards, available):
            ranked = M.sort_df(teams, metric)
            top = ranked.iloc[0] if len(ranked) else None
            with col:
                ui.stat_card(
                    headline,
                    str(top.get("team_name", "—")) if top is not None else "—",
                    sub=(f"{M.label(metric)} "
                         f"{M.format_value(metric, top.get(metric) if top is not None else np.nan)}"),
                )

# ============================================================
# CHAMPION, STANDOUT PLAYERS, LEADERS
# ============================================================

sched = pbp.schedule()
final_game = sched[(sched.season == season) & sched.final & sched.slug.astype(str).str.contains("championship")]
if season is not None and len(final_game):
    g = final_game.iloc[-1]
    won_home = g.home_score > g.away_score
    champ, loser = (g.home_team_name, g.away_team_name) if won_home else (g.away_team_name, g.home_team_name)
    hi, lo = int(max(g.home_score, g.away_score)), int(min(g.home_score, g.away_score))
    st.markdown(
        f"<div class='stat-card' style='margin:.4rem 0 1rem 0'><div class='stat-label'>{season} PLL champion</div>"
        f"<div class='stat-value'>🏆 {champ}</div><div class='stat-sub'>beat {loser} {hi}-{lo} on "
        f"{g.date:%b %d} at {g.venue}</div></div>", unsafe_allow_html=True)

par_season_df = pbp.ratings()[0]
if season is not None and len(par_season_df):
    from pll import ratings as R
    board = pbp.ranked(par_season_df[par_season_df.season == season], R.MIN_GAMES_RANKED)
    board = board[board.ranked].sort_values("par_rep", ascending=False)
    if len(board):
        ui.section(f"Top players of {season}",
                   "By PAR: points added per game above a replacement player at the same position.")
        people._css()
        cols = st.columns(5)
        for col, r in zip(cols, board.head(5).itertuples()):
            with col:
                st.markdown(
                    f"<div class='stat-card' style='text-align:center'>"
                    f"<div style='display:flex;justify-content:center'>{people.photo_html(r.player_id, r.name, True)}"
                    f"</div><div class='stat-value' style='font-size:1.05rem;margin-top:6px'>{r.name}</div>"
                    f"<div class='stat-sub'>{r.team} · {people.POS_NAME.get(r.pos, r.pos)}<br>"
                    f"<b>{r.par_rep:+.2f} PAR/g</b> · #{int(r.pos_rank)} {r.pos}</div></div>",
                    unsafe_allow_html=True)
        P.link_to("ratings", "Full player ratings →")

    ps = query_df("SELECT full_name, player_id, teams, points, goals, assists, ground_balls, caused_turnovers, "
                  "saves, save_pct_calc, faceoff_pct_calc, faceoffs FROM marts.player_season_stats "
                  "WHERE season = ?", [season])
    if len(ps):
        ui.section(f"{season} leaders")
        leaders = [("Points", "points", None), ("Goals", "goals", None), ("Assists", "assists", None),
                   ("Ground balls", "ground_balls", None), ("Caused TOs", "caused_turnovers", None),
                   ("Saves", "saves", None)]
        cols = st.columns(len(leaders))
        for col, (lab, key, _) in zip(cols, leaders):
            top = ps.sort_values(key, ascending=False).head(3)
            lines = "".join(f"<div class='mini-line'>{i + 1}. {r.full_name} <span class='section-note'>"
                            f"{r.teams}</span> <b style='float:right'>{int(getattr(r, key))}</b></div>"
                            for i, r in enumerate(top.itertuples()))
            col.markdown(f"<div class='mini-card'><div class='mini-title'>{lab}</div>{lines}</div>",
                         unsafe_allow_html=True)
        P.link_to("leaderboards", "All leaderboards →")

# ============================================================
# NEXT GAMES
# ============================================================

if {"status_display", "game_date_guess"}.issubset(season_schedule.columns):
    pending = season_schedule[season_schedule["status_display"] == "scheduled"].copy()
    # Two forms of the same timestamp: the feed's own offset for display (a US
    # league's fans want local time), UTC for the comparison below.
    pending["kickoff_local"] = pd.to_datetime(pending["game_date_guess"],
                                              errors="coerce")
    pending["kickoff"] = pd.to_datetime(pending["game_date_guess"], errors="coerce",
                                        utc=True)
    # Filter by date, not game number: a game whose stats have not landed yet is
    # still flagged `scheduled`, so ordering by game number surfaces games that
    # have already been played and reads as though they were next.
    now = pd.Timestamp.now(tz="UTC")
    upcoming = pending[pending["kickoff"] >= now].sort_values("kickoff")
    awaiting = pending[pending["kickoff"] < now]

    if len(upcoming):
        ui.section("Next up", "Open Matchup history for a head-to-head breakdown.")
        for _, row in upcoming.head(3).iterrows():
            slot = st.columns([3, 1])
            kickoff = row.get("kickoff_local")
            when = "" if pd.isna(kickoff) else kickoff.strftime("%a %d %b, %H:%M %Z")
            slot[0].markdown(
                f"**{row.get('away_team_name', '?')}** at "
                f"**{row.get('home_team_name', '?')}**  \n"
                f"<span class='section-note'>{when}</span>",
                unsafe_allow_html=True,
            )
            with slot[1]:
                P.link_to("matchup", "Preview →", full_width=True)

        if len(awaiting):
            st.caption(
                f"{len(awaiting)} earlier game(s) are still marked scheduled — their "
                "stats have not landed in the warehouse yet, so they are excluded "
                "from every figure on this page."
            )

# ============================================================
# WHERE TO GO
# ============================================================

ui.section("Find what you need")

# (question, page key, link label, what the page does)
DESTINATIONS = [
    ("How good is this player?", "players", "Player profiles",
     "Career, season and recent form, ranked against players at the same position."),
    ("Who are the best players overall?", "ratings", "Player ratings (PAR)",
     "One value scale for every position: points added per game above replacement."),
    ("Who is good this season, and why?", "league", "League overview",
     "Standings with pace- and opponent-adjusted efficiency, offence versus defence."),
    ("How good is this team?", "teams", "Team profiles",
     "Team production and results on both sides of the ball."),
    ("Who wins this matchup?", "matchup", "Matchup history",
     "Head-to-head results, form and the stat edges between two teams."),
    ("Who leads the league?", "leaderboards", "Leaderboards",
     "Every count and rate stat, by season, position and games played."),
    ("How did a game unfold?", "game", "Game Center",
     "Scoring flow, runs, box score and shot map for any game."),
    ("Faceoffs and goaltending?", "specialists", "Goalies & faceoffs",
     "The specialist roles headline production stats hide."),
    ("Player A or player B?", "compare_players", "Compare players",
     "Side by side on the same stats, with PAR."),
]

cols = st.columns(3)
for i, (question, key, link_label, blurb) in enumerate(DESTINATIONS):
    with cols[i % 3]:
        ui.nav_card(question, blurb)
        P.link_to(key, f"{link_label} →", full_width=True)

st.divider()
st.caption(
    f"{counts['player_game_rows']:,} player-game and {counts['team_game_rows']:,} "
    f"team-game rows across {len(ctx.seasons)} seasons. Possession-based rates "
    "depend on provider tracking — see Data checks for coverage."
)
