"""Game Center: one game in depth. Score flow and win probability, runs, quarter scores, team box,
who drove it (points added), and how each side's shots went. Play-by-play from 2021; earlier games get
the box score only.
"""
from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from analytics import page as P
from analytics import pbp
from analytics import ui

P.init_page("Game Center", "Any game in depth: how it unfolded, the runs that decided it, and who drove it.",
            scope=False)

TEAMS = pbp.team_names()
sched = pbp.schedule()
sched = sched[sched.final]
seasons = sorted(sched.season.unique())[::-1]

c = st.columns([0.8, 1.2, 3])
season = c[0].selectbox("Season", seasons, key="gc_season")
team = c[1].selectbox("Team", ["All teams"] + sorted(TEAMS.values()), key="gc_team")
g = sched[sched.season == season]
if team != "All teams":
    tid = next(k for k, v in TEAMS.items() if v == team)
    g = g[(g.home_team_id == tid) | (g.away_team_id == tid)]
g = g.sort_values("date", ascending=False)
if g.empty:
    st.info("No completed games for that selection.")
    st.stop()


def _label(r):
    d = r.date.strftime("%b %d") if pd.notna(r.date) else ""
    rnd = f" · {r.round_label}" if r.competition_type == "post" and isinstance(r.round_label, str) else ""
    return f"{d} · {r.away_team_name} {int(r.away_score)} @ {r.home_team_name} {int(r.home_score)}{rnd}"


labels = {r.slug: _label(r) for r in g.itertuples()}
slug = c[2].selectbox("Game", list(labels), format_func=labels.get, key="gc_game")
G = g[g.slug == slug].iloc[0]
home, away = G.home_team_id, G.away_team_id
ui.scoreboard(G.away_team_name, G.away_score, G.home_team_name, G.home_score,
              meta=f"{G.date:%a %b %d, %Y}" + "".join(f"\n{x}" for x in (G.venue, G.get("location"))
                                                       if isinstance(x, str) and x)
              if pd.notna(G.date) else "")

tg = pbp.read("team_game_stats_all")
box = tg[tg.game_slug == slug].set_index("team_id")
pgs = pbp.ratings()[2]
pg = pgs[pgs.game_id.isin(tg[tg.game_slug == slug].game_id.unique())]
ev = pbp.game_events(slug) if pbp.has_pbp() else pd.DataFrame()

flow_tab, box_tab, players_tab, shots_tab = st.tabs(["Flow", "Team box", "Players", "Shots"], key="gc_tabs",
                                                     on_change="rerun")

if flow_tab.open:
    with flow_tab:
        if ev.empty:
            st.info("No play-by-play for this game (play-by-play starts in 2021). See the Team box tab.")
        else:
            goals = pbp.scoring(ev)
            start = pd.DataFrame({"elapsed_seconds": [0], "run_home_score": [0], "run_away_score": [0]})
            end = pd.DataFrame({"elapsed_seconds": [max(3600, int(ev.elapsed_seconds.max()))],
                                "run_home_score": [G.home_score], "run_away_score": [G.away_score]})
            flow = pd.concat([start, goals[["elapsed_seconds", "run_home_score", "run_away_score"]], end])
            flow["minute"] = flow.elapsed_seconds / 60
            long = flow.melt(id_vars="minute", value_vars=["run_home_score", "run_away_score"], var_name="side",
                             value_name="score")
            long["Team"] = long.side.map({"run_home_score": G.home_team_name, "run_away_score": G.away_team_name})
            score = alt.Chart(long).mark_line(interpolate="step-after", strokeWidth=2.5).encode(
                x=alt.X("minute:Q", title="Minute", scale=alt.Scale(domain=[0, max(60, flow.minute.max())])),
                y=alt.Y("score:Q", title="Score"), color=alt.Color("Team:N", legend=alt.Legend(orient="top")),
                tooltip=["Team", "minute:Q", "score:Q"])
            rules = alt.Chart(pd.DataFrame({"m": [15, 30, 45]})).mark_rule(strokeDash=[3, 3], opacity=0.4).encode(x="m:Q")
            st.altair_chart((score + rules).properties(height=280), width="stretch")

            if "wp_max" in ev and ev.wp_max.notna().any():
                wp = ev[["elapsed_seconds", "pre_margin_home"]].copy()
                wp["minute"] = wp.elapsed_seconds / 60
                # wp_max is the current leader's win probability; turn it into the home side's
                lead = ev.pre_margin_home.astype(float)
                wp["home_wp"] = ev.wp_max.where(lead >= 0, 1 - ev.wp_max)
                st.altair_chart(alt.Chart(wp).mark_area(opacity=0.35, interpolate="step-after").encode(
                    x=alt.X("minute:Q", title="Minute"),
                    y=alt.Y("home_wp:Q", title=f"{G.home_team_name} win prob.", scale=alt.Scale(domain=[0, 1]),
                            axis=alt.Axis(format="%")), tooltip=[alt.Tooltip("home_wp:Q", format=".0%")]
                ).properties(height=150), width="stretch")
                lead_changes = int(((lead.shift() * lead) < 0).sum())
                ties = int(((lead == 0) & (lead.shift() != 0) & (ev.elapsed_seconds > 0)).sum())
            else:
                lead_changes = ties = 0

            r = pbp.runs(goals)
            c1, c2, c3 = st.columns(3)
            best = {t: r[r.team == t].points.max() if (r.team == t).any() else 0 for t in (home, away)}
            c1.metric(f"Longest {G.home_team_name} run", f"{int(best[home])} pts")
            c2.metric(f"Longest {G.away_team_name} run", f"{int(best[away])} pts")
            c3.metric("Lead changes / ties", f"{lead_changes} / {ties}")

            q = goals.assign(team=goals.teamId.map(lambda t: TEAMS.get(t, t)))
            q = q.pivot_table(index="team", columns="period", values="points", aggfunc="sum", fill_value=0)
            q.columns = [f"Q{int(c)}" if c <= 4 else "OT" for c in q.columns]
            q["Total"] = q.sum(axis=1)
            st.markdown("##### By quarter")
            st.dataframe(q, width="stretch")
            with st.expander("Scoring runs (3+ unanswered points)"):
                rr = r[r.points >= 3].assign(Team=lambda d: d.team.map(TEAMS),
                                             From=lambda d: (d.from_s // 60).astype(int).astype(str) + "'",
                                             To=lambda d: (d.to_s // 60).astype(int).astype(str) + "'")
                st.dataframe(rr[["Team", "points", "goals", "From", "To"]].rename(columns={"points": "Points",
                             "goals": "Goals"}), hide_index=True, width="stretch")

if box_tab.open:
    with box_tab:
        rows = {"Score": "scores", "Goals (2-pt)": "two_point_goals", "Shots": "shots", "Shots on goal": "shots_on_goal",
                "Shot %": "shot_pct", "Assists": "assists", "Ground balls": "ground_balls", "Turnovers": "turnovers",
                "Caused turnovers": "caused_turnovers", "Faceoffs won": "faceoffs_won", "Faceoff %": "faceoff_pct",
                "Saves": "saves", "Save %": "save_pct", "Man-up": "power_play_goals", "Times man-up": "times_man_up",
                "Penalties": "num_penalties", "Clear %": "clear_pct", "Shot-clock violations": "shot_clock_expirations"}
        if box.empty:
            st.info("No team box score for this game.")
        else:
            t = pd.DataFrame({TEAMS.get(tm, tm): [box.at[tm, c] if c in box.columns else None for c in rows.values()]
                              for tm in (away, home) if tm in box.index}, index=list(rows))
            st.dataframe(t, width="stretch", height=670)

if players_tab.open:
    with players_tab:
        P_ = pbp.read("player_game_stats_all")
        pb = P_[P_.game_slug == slug]
        pb = pb.merge(pg[["player_id", "par"]], on="player_id", how="left")
        st.caption("Points added = what each player's play was worth in this game, in goals: shot value and "
                   "finishing, assists, ground balls, turnovers, faceoffs, saves, team defence and penalties "
                   "(before the replacement adjustment). See Player ratings, How it works.")
        for tm in (away, home):
            d = pb[pb.team_id == tm].sort_values("par", ascending=False)
            st.markdown(f"##### {TEAMS.get(tm, tm)}")
            st.dataframe(d[["full_name", "position", "par", "points", "goals", "two_point_goals", "assists", "shots",
                            "shots_on_goal", "ground_balls", "turnovers", "caused_turnovers", "faceoffs_won",
                            "faceoffs_lost", "saves", "goals_against"]].rename(columns={
                "full_name": "Player", "position": "Pos", "par": "Pts added", "points": "Pts", "goals": "G",
                "two_point_goals": "2PG", "assists": "A", "shots": "Sh", "shots_on_goal": "SOG", "ground_balls": "GB",
                "turnovers": "TO", "caused_turnovers": "CT", "faceoffs_won": "FOW", "faceoffs_lost": "FOL",
                "saves": "Sv", "goals_against": "GA"}), hide_index=True, width="stretch",
                column_config={"Pts added": st.column_config.NumberColumn(format="%+.2f")})

if shots_tab.open:
    with shots_tab:
        s = pbp.game_shots(slug) if pbp.has_pbp() else pd.DataFrame()
        if s.empty:
            st.info("No shot-level play-by-play for this game.")
        else:
            s = s.assign(Team=s.team_id.map(TEAMS), kind=s.shotType.map({"1_PT": "1-point", "2_PT": "2-point",
                                                                          "MU": "Man-up", "MU_2_PT": "Man-up 2-pt"}))
            summ = s.groupby(["Team", "kind"]).agg(Shots=("is_goal", "size"), Goals=("is_goal", "sum"),
                                                   On_goal=("is_on_goal", "sum")).reset_index()
            summ["Shot %"] = summ.Goals / summ.Shots
            st.dataframe(summ.rename(columns={"kind": "Type", "On_goal": "On goal"}), hide_index=True, width="stretch",
                         column_config={"Shot %": st.column_config.NumberColumn(format="percent")})
            s["minute"] = s.elapsed_seconds / 60
            s["Result"] = s.is_goal.map({True: "Goal", False: "No goal"}).where(s.is_goal | ~s.is_saved, "Saved")
            st.altair_chart(alt.Chart(s).mark_tick(thickness=3, size=22).encode(
                x=alt.X("minute:Q", title="Minute"), y=alt.Y("Team:N", title=None),
                color=alt.Color("Result:N", scale=alt.Scale(domain=["Goal", "Saved", "No goal"],
                                                            range=["#2e7d32", "#f9a825", "#9e9e9e"])),
                tooltip=["Team", "kind", "Result", alt.Tooltip("minute:Q", format=".1f")]).properties(height=140),
                width="stretch")
            nm = pbp.names()
            top = s.groupby(["Team", "shooterId"]).agg(Shots=("is_goal", "size"), Goals=("is_goal", "sum"),
                                                       Points=("shot_points", lambda x: x[s.loc[x.index, "is_goal"]].sum()))
            top = top.reset_index().assign(Player=lambda d: d.shooterId.map(nm)).sort_values("Shots", ascending=False)
            st.dataframe(top[["Team", "Player", "Shots", "Goals", "Points"]], hide_index=True, width="stretch")
