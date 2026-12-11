"""
Compare Players — two to six players side by side.

The sidebar filters are not requested: every query here is driven by the player
multiselect and the context radio in the main panel.

The default selection now honours a player chosen on another page, so following a
name from the Rankings or Leaderboards lands with that player already loaded
instead of on whichever two happened to sort first.

The Last 5 / Last 10 contexts compared different eras. They read
`marts.player_last5_stats`, whose rows are each player's last five games played
in any season: 195 of the 400 players in it have windows that end before 2026 and
88 span two seasons. Putting Matt Abbott (last played August 2022) next to an
active player under the heading "Last 5" compared 2022 form against 2026 form
with nothing on screen saying so. Both contexts now read the season-scoped marts
and take a season, so the two sides of the comparison cover the same stretch of
lacrosse.
"""

from __future__ import annotations

import plotly.express as px
import streamlit as st

import pandas as pd

from analytics import page as P
from analytics import people
from analytics.db import query_df
from analytics.ui import (
    safe_bar_chart, display_comparison_matrix, pretty_col,
    profile_summary_cards, clean_chart_x, standardize_chart,
)

ctx = P.init_page(
    "Compare players",
    "Two to six players side by side: PAR, production, recent form and season trends.",
)

seasons = ctx.seasons
player_names = ctx.player_names

# A player picked elsewhere leads the default pair; otherwise fall back to the
# first two names so the page has something to show on a cold open.
incoming = P.selected_player()
featured = [n for n in people.featured_players(4) if n in player_names]
if incoming in player_names:
    default_players = [incoming] + [n for n in featured if n != incoming][:1]
else:   # cold open: the season's top two players by PAR, not the first two names alphabetically
    default_players = featured[:2] or player_names[:2]

selected_compare_players = st.multiselect(
    "Select 2–6 players",
    options=player_names,
    default=default_players,
    key="compare_players"
)

if len(selected_compare_players) < 2:
    st.info("Select at least two players to compare.")
else:
    player_ids = ctx.player_ids_for(selected_compare_players)
    placeholders = ", ".join(["?"] * len(player_ids))

    compare_context = st.radio(
        "Comparison context",
        options=["Career", "Last 5", "Last 10", "Season"],
        horizontal=True,
        key="player_compare_context"
    )

    if compare_context == "Career":
        compare_df = query_df(f"""
            SELECT * FROM marts.player_career_stats
            WHERE player_id IN ({placeholders})
            ORDER BY points DESC NULLS LAST
        """, player_ids)

    elif compare_context in ("Last 5", "Last 10"):
        # Season-scoped, and the season is explicit. The league-wide last5 mart
        # holds each player's last games in any season, so this comparison used to
        # put one player's 2026 window beside another's 2022 window.
        form_season = st.selectbox(
            "Season for the form window",
            options=seasons,
            index=ctx.season_default_index(),
            key="player_compare_form_season",
            help="Both players' windows come from this season, so the comparison "
                 "covers the same stretch of lacrosse.",
        )
        form_table = ("marts.player_season_last5_stats" if compare_context == "Last 5"
                      else "marts.player_season_last10_stats")
        compare_df = query_df(f"""
            SELECT * FROM {form_table}
            WHERE player_id IN ({placeholders}) AND season = ?
            ORDER BY points_per_game DESC NULLS LAST
        """, player_ids + [form_season])

        missing = [n for n in selected_compare_players
                   if n not in set(compare_df.get("full_name", []))]
        if missing:
            st.info(f"No {form_season} games for: {', '.join(missing)}. "
                    "Pick a season they all played, or use Career.")

    else:
        selected_compare_season = st.selectbox(
            "Season",
            options=seasons,
            index=ctx.season_default_index(),
            key="player_compare_season"
        )
        compare_df = query_df(f"""
            SELECT * FROM marts.player_season_stats
            WHERE player_id IN ({placeholders})
              AND season = ?
            ORDER BY points DESC NULLS LAST
        """, player_ids + [selected_compare_season])

    # PAR for each player in the same window as the rest of the page (career, or the chosen season).
    par_season = (None if compare_context == "Career" else
                  (form_season if compare_context in ("Last 5", "Last 10") else selected_compare_season))
    par_rows = {}
    for pid in compare_df.get("player_id", []):
        r = people.par_career(pid) if par_season is None else people.par_season(pid, int(par_season))
        if r is not None:
            par_rows[pid] = r
    if len(compare_df):
        compare_df = compare_df.copy()
        compare_df["par_rep"] = compare_df["player_id"].map(lambda p: par_rows[p].par_rep if p in par_rows else pd.NA)
        compare_df["par_total"] = compare_df["player_id"].map(
            lambda p: par_rows[p].par_total if p in par_rows else pd.NA)

    st.markdown("### Selected Player Snapshot")
    people._css()
    snap = st.columns(max(1, min(3, len(compare_df))))
    for i, (_, r) in enumerate(compare_df.reset_index(drop=True).iterrows()):
        pid = r.get("player_id")
        par = par_rows.get(pid)
        par_txt = (f"{par.par_rep:+.2f} PAR/g" + (f" · #{int(par.overall_rank)} overall" if pd.notna(
            par.get("overall_rank")) else "")) if par is not None else "PAR n/a"
        sub = f"{r.get('position', '')} · {r.get('teams', '')} · {int(r.get('games', 0) or 0)} games"
        with snap[i % len(snap)]:
            st.markdown(
                f'<div class="mini-card">{people.mini_card(pid, str(r.get("full_name", "")), sub)}'
                f'<div class="mini-line" style="margin-top:8px"><b>{par_txt}</b> · '
                f'{r.get("points_per_game", 0) or 0:.2f} pts/g · {r.get("goals_per_game", 0) or 0:.2f} G/g · '
                f'{r.get("assists_per_game", 0) or 0:.2f} A/g</div></div>', unsafe_allow_html=True)
    if compare_context in ("Last 5", "Last 10"):
        st.caption(f"PAR is each player's full {par_season} season; the other figures are the form window.")

    st.markdown("### Comparison Matrix")

    player_compare_metrics = [
        "par_rep", "par_total", "games", "points", "goals", "assists", "shots", "ground_balls",
        "turnovers", "caused_turnovers", "touches", "total_passes",
        "points_per_game", "goals_per_game", "assists_per_game",
        "shots_per_game", "ground_balls_per_game", "turnovers_per_game",
        "caused_turnovers_per_game", "shot_pct_calc", "shots_on_goal_rate_calc",
        # Phase 2 new metrics (present only after warehouse rebuild)
        "assist_conv_rate", "two_pt_conversion", "clean_save_rate",
        "assist_opportunities", "assist_opp_per_game",
    ]

    display_comparison_matrix(compare_df, "full_name", player_compare_metrics, height=500)

    st.markdown("### Visual Comparison")

    chart_metric = st.selectbox(
        "Chart metric",
        options=[m for m in player_compare_metrics if m in compare_df.columns],
        index=0,
        format_func=pretty_col,
        key="player_compare_chart_metric"
    )

    safe_bar_chart(
        compare_df.sort_values(chart_metric),
        x_col="full_name",
        y_col=chart_metric,
        color_col="full_name",
        title=f"{compare_context} Comparison — {pretty_col(chart_metric)}",
        orientation="h"
    )

    st.markdown("### Season Trend")

    compare_seasons = query_df(f"""
        SELECT season, full_name, position, games, points, goals, assists, shots,
               ground_balls, caused_turnovers, points_per_game, goals_per_game,
               assists_per_game, shots_per_game
        FROM marts.player_season_stats
        WHERE player_id IN ({placeholders})
        ORDER BY season, full_name
    """, player_ids)

    trend_metric = st.selectbox(
        "Season trend metric",
        options=[c for c in ["points_per_game", "goals_per_game", "assists_per_game", "shots_per_game"] if c in compare_seasons.columns],
        format_func=pretty_col,
        key="player_compare_trend_metric"
    )

    if len(compare_seasons) > 0 and trend_metric:
        plot_df = clean_chart_x(compare_seasons, "season")
        fig = px.line(
            plot_df, x="season", y=trend_metric, color="full_name", markers=True,
            title=f"Player Season Trend — {pretty_col(trend_metric)}",
            labels={c: pretty_col(c) for c in plot_df.columns}
        )
        fig = standardize_chart(fig, category_x=True)
        st.plotly_chart(fig, width="stretch")
