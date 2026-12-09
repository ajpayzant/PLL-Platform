"""Possessions & shooting (play-by-play, 2021 on): how efficiently each team scores and stops scoring per
possession, how its possessions end, and how shooting changes with the situation (2-pointers, man-up,
score state, late and close).
"""
from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from analytics import page as P
from analytics import pbp

P.init_page("Possessions & shooting", "Efficiency per possession, how possessions end, and shooting by "
            "situation. Play-by-play, 2021 onward.", scope=False)
if not pbp.has_pbp():
    st.info("Play-by-play data is not in this build.")
    st.stop()

TEAMS = pbp.team_names()
tp = pbp.team_possessions()
seasons = sorted(tp.season.unique())[::-1]
c = st.columns([1, 1.4, 3])
season = c[0].selectbox("Season", seasons, key="ps_season")
seg = c[1].radio("Games", ["Regular season", "Playoffs", "All"], horizontal=True, key="ps_seg")

eff_tab, end_tab, shoot_tab, shooter_tab = st.tabs(["Team efficiency", "How possessions end", "Shooting by situation",
                                                    "Shooters"], key="ps_tabs", on_change="rerun")


def _seg(d: pd.DataFrame) -> pd.DataFrame:
    if seg == "Regular season":
        return d[d.regular]
    if seg == "Playoffs":
        return d[~d.regular]
    return d


def _combine(t: pd.DataFrame) -> pd.DataFrame:
    sums = ["games", "poss", "pts", "shots", "opp_poss", "opp_pts"]
    w = ["secs", "goal", "turnover", "shot_clock", "change"]
    agg = t.groupby("team_id").apply(lambda d: pd.Series({**{c: d[c].sum() for c in sums},
                                                           **{c: (d[c] * d.poss).sum() / d.poss.sum() for c in w},
                                                           "opp_secs": (d.opp_secs * d.opp_poss).sum() / d.opp_poss.sum()}),
                                     include_groups=False).reset_index()
    agg["poss_g"] = agg.poss / agg.games
    agg["ppp"] = agg.pts / agg.poss
    agg["opp_ppp"] = agg.opp_pts / agg.opp_poss
    agg["net_ppp"] = agg.ppp - agg.opp_ppp
    agg["shots_poss"] = agg.shots / agg.poss
    agg["Team"] = agg.team_id.map(TEAMS)
    return agg


t = _seg(tp[tp.season == season])
if t.empty:
    st.info("No possessions for that selection.")
    st.stop()
T = _combine(t).sort_values("net_ppp", ascending=False)

if eff_tab.open:
    with eff_tab:
        show = T[["Team", "games", "poss_g", "ppp", "opp_ppp", "net_ppp", "shots_poss", "secs", "opp_secs"]].rename(
            columns={"games": "GP", "poss_g": "Poss/g", "ppp": "Pts/poss", "opp_ppp": "Opp pts/poss",
                     "net_ppp": "Net/poss", "shots_poss": "Shots/poss", "secs": "Sec/poss", "opp_secs": "Opp sec/poss"})
        st.dataframe(show, hide_index=True, width="stretch", column_config={
            "Poss/g": st.column_config.NumberColumn(format="%.1f"),
            **{k: st.column_config.NumberColumn(format="%.3f") for k in ["Pts/poss", "Opp pts/poss", "Shots/poss"]},
            "Net/poss": st.column_config.NumberColumn(format="%+.3f"),
            **{k: st.column_config.NumberColumn(format="%.1f") for k in ["Sec/poss", "Opp sec/poss"]}})
        st.caption("Points per possession strips out pace: a team that plays fast gets more possessions, not "
                   "necessarily better ones. Net/poss × possessions per game ≈ scoring margin per game.")
        lg = T.pts.sum() / T.poss.sum()
        st.altair_chart((alt.Chart(T).mark_circle(size=180).encode(
            x=alt.X("ppp:Q", title="Offence: points per possession", scale=alt.Scale(zero=False)),
            y=alt.Y("opp_ppp:Q", title="Defence: opponent points per possession (lower is better)",
                    scale=alt.Scale(zero=False, reverse=True)),
            tooltip=["Team", alt.Tooltip("ppp:Q", format=".3f"), alt.Tooltip("opp_ppp:Q", format=".3f")])
            + alt.Chart(T).mark_text(dy=-14).encode(x="ppp:Q", y="opp_ppp:Q", text="Team:N")
            + alt.Chart(pd.DataFrame({"v": [lg]})).mark_rule(strokeDash=[4, 4], opacity=0.4).encode(x="v:Q")
            + alt.Chart(pd.DataFrame({"v": [lg]})).mark_rule(strokeDash=[4, 4], opacity=0.4).encode(y="v:Q")
        ).properties(height=380, title="Top right = good at both ends"), width="stretch")

        st.markdown("##### Net efficiency by season")
        hist = pd.concat([_combine(_seg(tp[tp.season == s])).assign(season=s) for s in sorted(tp.season.unique())])
        st.altair_chart(alt.Chart(hist).mark_line(point=True).encode(
            x=alt.X("season:O", title=None), y=alt.Y("net_ppp:Q", title="Net points per possession"),
            color="Team:N", tooltip=["Team", "season", alt.Tooltip("net_ppp:Q", format="+.3f")]).properties(height=260),
            width="stretch")

if end_tab.open:
    with end_tab:
        e = T.melt(id_vars="Team", value_vars=["goal", "change", "turnover", "shot_clock"], var_name="end",
                   value_name="share")
        e["How it ended"] = e.end.map({"goal": "Goal", "change": "Shot, possession lost (save/miss)",
                                       "turnover": "Turnover", "shot_clock": "Shot-clock violation"})
        st.altair_chart(alt.Chart(e).mark_bar().encode(
            y=alt.Y("Team:N", sort=T.sort_values("goal", ascending=False).Team.tolist(), title=None),
            x=alt.X("share:Q", stack="normalize", axis=alt.Axis(format="%"), title="Share of possessions"),
            color=alt.Color("How it ended:N", scale=alt.Scale(
                domain=["Goal", "Shot, possession lost (save/miss)", "Turnover", "Shot-clock violation"],
                range=["#2e7d32", "#90a4ae", "#c62828", "#ef6c00"]), legend=alt.Legend(orient="top")),
            tooltip=["Team", "How it ended", alt.Tooltip("share:Q", format=".1%")]).properties(height=320),
            width="stretch")
        tbl = T[["Team", "goal", "change", "turnover", "shot_clock"]].sort_values("goal", ascending=False)
        st.dataframe(tbl.rename(columns={"goal": "Goal", "change": "Shot, lost", "turnover": "Turnover",
                                         "shot_clock": "Shot clock"}), hide_index=True, width="stretch",
                     column_config={k: st.column_config.NumberColumn(format="percent")
                                    for k in ["Goal", "Shot, lost", "Turnover", "Shot clock"]})
        st.caption("'Shot, possession lost' covers saves and misses the defence recovered. Turnovers and "
                   "shot-clock violations are possessions that never produced a shot.")

if shoot_tab.open:
    with shoot_tab:
        s = pbp.shots_situational()
        s = _seg(s[s.season == season])
        s = s[~s.is_garbage_time] if st.toggle("Exclude garbage time", True, key="ps_garb") else s
        s["Team"] = s.team_id.map(TEAMS)
        dim = st.radio("Split by", ["Shot type", "Score state", "Quarter", "Late & close (Q4/OT within 2)"],
                       horizontal=True, key="ps_dim")
        col = {"Shot type": "kind", "Score state": "state", "Quarter": "period",
               "Late & close (Q4/OT within 2)": "late_close"}[dim]
        lg = s.groupby(col, observed=True).agg(shots=("is_goal", "size"), goals=("is_goal", "sum"),
                                               pts=("shot_points", lambda x: x[s.loc[x.index, "is_goal"]].sum()))
        lg["Shot %"] = lg.goals / lg.shots
        lg["Pts/shot"] = lg.pts / lg.shots
        lg["Share of shots"] = lg.shots / lg.shots.sum()
        st.markdown("##### League")
        st.dataframe(lg.rename_axis(dim).reset_index(), hide_index=True, width="stretch", column_config={
            "Shot %": st.column_config.NumberColumn(format="percent"),
            "Share of shots": st.column_config.NumberColumn(format="percent"),
            "Pts/shot": st.column_config.NumberColumn(format="%.3f")})
        st.markdown("##### By team: points per shot")
        bt = s.groupby(["Team", col], observed=True).apply(
            lambda d: d.shot_points[d.is_goal].sum() / len(d) if len(d) else None, include_groups=False)
        bt = bt.unstack(col)
        bt.columns = [str(c) for c in bt.columns]
        st.dataframe(bt, width="stretch",
                     column_config={c: st.column_config.NumberColumn(format="%.3f") for c in bt.columns})

if shooter_tab.open:
    with shooter_tab:
        s = pbp.shots_situational()
        s = _seg(s[s.season == season])
        nm = pbp.names()
        min_sh = st.slider("Min shots", 10, 120, 40, 5, key="ps_minsh")
        s["pts"] = s.shot_points.where(s.is_goal, 0)
        g = s.groupby("shooterId").agg(
            Shots=("is_goal", "size"), Goals=("is_goal", "sum"), Points=("pts", "sum"),
            On_goal=("is_on_goal", "mean"), Two_pt_share=("is_two_point", "mean"),
            Two_pt_goals=("is_two_point", lambda x: (x & s.loc[x.index, "is_goal"]).sum()),
            Man_up=("is_man_up", "sum"), Assisted=("shotAssistId", lambda x: x.notna().mean()))
        lc = s[s.late_close].groupby("shooterId").agg(LC_shots=("is_goal", "size"), LC_goals=("is_goal", "sum"))
        g = g.join(lc).fillna({"LC_shots": 0, "LC_goals": 0})
        g = g[g.Shots >= min_sh]
        lg_pps = s.pts.sum() / len(s)
        g["Pts/shot"] = g.Points / g.Shots
        g["Above expected"] = g.Points - g.Shots * lg_pps
        g["Player"] = g.index.map(nm)
        g = g.sort_values("Above expected", ascending=False)
        st.dataframe(g[["Player", "Shots", "Goals", "Points", "Pts/shot", "Above expected", "On_goal", "Two_pt_share",
                        "Two_pt_goals", "Man_up", "Assisted", "LC_shots", "LC_goals"]].rename(columns={
            "On_goal": "On goal %", "Two_pt_share": "2-pt share", "Two_pt_goals": "2-pt goals", "Man_up": "Man-up shots",
            "Assisted": "Assisted %", "LC_shots": "Late&close shots", "LC_goals": "Late&close goals"}),
            hide_index=True, width="stretch", height=560, column_config={
                "Pts/shot": st.column_config.NumberColumn(format="%.3f"),
                "Above expected": st.column_config.NumberColumn(format="%+.1f"),
                **{k: st.column_config.NumberColumn(format="percent") for k in ["On goal %", "2-pt share", "Assisted %"]}})
        st.caption(f"Above expected = points scored minus shots × league points per shot ({lg_pps:.3f}). Finishing "
                   "is mostly noise season to season (split-half r ≈ 0.07), so treat big numbers as what happened, "
                   "not what will.")
