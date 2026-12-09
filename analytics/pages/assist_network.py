"""Assist network (play-by-play, 2021 on): who feeds whom. Each team's passer -> shooter pairs, how
concentrated its offence is, and each player's creation profile.
"""
from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from analytics import page as P
from analytics import pbp

P.init_page("Assist network", "Who sets up whom: passer → shooter connections, from play-by-play (2021 onward).",
            scope=False)
if not pbp.has_pbp():
    st.info("Play-by-play data is not in this build.")
    st.stop()

TEAMS = pbp.team_names()
nm = pbp.names()
s = pbp.read("pbp_shots")
goals = s[s.is_goal].copy()
goals["pts"] = goals.shot_points
c = st.columns([1, 1.4, 2.6])
season = c[0].selectbox("Season", sorted(goals.season.unique())[::-1], key="an_season")
team = c[1].selectbox("Team", sorted(TEAMS.values()), key="an_team")
tid = next(k for k, v in TEAMS.items() if v == team)
g = goals[(goals.season == season) & (goals.team_id == tid)]
if g.empty:
    st.info("No goals for that selection.")
    st.stop()

m = st.columns(4)
m[0].metric("Goals", len(g))
m[1].metric("Assisted", f"{g.shotAssistId.notna().mean():.0%}",
            f"league {goals[goals.season == season].shotAssistId.notna().mean():.0%}", delta_color="off")
fed = g.dropna(subset=["shotAssistId"]).groupby("shotAssistId").size().sort_values(ascending=False)
top2 = fed.head(2).sum() / max(fed.sum(), 1)
m[2].metric("Top-2 passers' share of assists", f"{top2:.0%}")
sc = g.groupby("shooterId").size().sort_values(ascending=False)
m[3].metric("Different goal scorers", int(sc.size))

pairs = g.dropna(subset=["shotAssistId"]).groupby(["shotAssistId", "shooterId"]).agg(
    Goals=("pts", "size"), Points=("pts", "sum")).reset_index()
pairs["Passer"] = pairs.shotAssistId.map(nm)
pairs["Shooter"] = pairs.shooterId.map(nm)

left, right = st.columns([1.3, 1])
with left:
    st.markdown("##### Passer → shooter (assisted goals)")
    top_p = fed.head(10).index.map(nm).tolist()
    top_s = sc.head(12).index.map(nm).tolist()
    hm = pairs[pairs.Passer.isin(top_p) & pairs.Shooter.isin(top_s)]
    st.altair_chart((alt.Chart(hm).mark_rect().encode(
        x=alt.X("Shooter:N", sort=top_s, title="Shooter"), y=alt.Y("Passer:N", sort=top_p, title="Passer"),
        color=alt.Color("Goals:Q", scale=alt.Scale(scheme="greens"), legend=None),
        tooltip=["Passer", "Shooter", "Goals", "Points"])
        + alt.Chart(hm).mark_text(fontSize=12).encode(x=alt.X("Shooter:N", sort=top_s), y=alt.Y("Passer:N", sort=top_p),
                                                      text="Goals:Q")).properties(height=360), width="stretch")
with right:
    st.markdown("##### Top connections")
    st.dataframe(pairs.sort_values(["Goals", "Points"], ascending=False)[["Passer", "Shooter", "Goals", "Points"]].head(15),
                 hide_index=True, width="stretch", height=360)

st.markdown("##### Creation profile")
assists = fed.rename("Assists")
scored = g.groupby("shooterId").agg(Goals=("pts", "size"), Unassisted=("shotAssistId", lambda x: x.isna().sum()))
prof = pd.concat([scored, assists], axis=1).fillna(0).astype(int)
prof["Player"] = prof.index.map(nm)
prof["Assisted %"] = 1 - prof.Unassisted / prof.Goals.where(prof.Goals > 0)
prof["Top target"] = [pairs[pairs.shotAssistId == p].sort_values("Goals").Shooter.iloc[-1]
                      if (pairs.shotAssistId == p).any() else "" for p in prof.index]
prof["Top feeder"] = [pairs[pairs.shooterId == p].sort_values("Goals").Passer.iloc[-1]
                      if (pairs.shooterId == p).any() else "" for p in prof.index]
prof = prof.sort_values(["Goals", "Assists"], ascending=False)
st.dataframe(prof[["Player", "Goals", "Unassisted", "Assisted %", "Assists", "Top target", "Top feeder"]],
             hide_index=True, width="stretch", column_config={"Assisted %": st.column_config.NumberColumn(format="percent")})
st.caption("From play-by-play goal events (the credited assist). Self-created = unassisted goals.")

st.markdown("##### League: share of goals assisted, by team")
lg = goals[goals.season == season].groupby("team_id").shotAssistId.apply(lambda x: x.notna().mean()).rename("Assisted")
lg = lg.reset_index().assign(Team=lambda d: d.team_id.map(TEAMS))
st.altair_chart(alt.Chart(lg).mark_bar().encode(
    x=alt.X("Assisted:Q", axis=alt.Axis(format="%"), title="Share of goals assisted"),
    y=alt.Y("Team:N", sort="-x", title=None),
    color=alt.condition(alt.datum.Team == team, alt.value("#1565c0"), alt.value("#b0bec5")),
    tooltip=["Team", alt.Tooltip("Assisted:Q", format=".0%")]).properties(height=240), width="stretch")
