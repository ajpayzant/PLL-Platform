"""Player ratings: PAR (points added per game above replacement), one scale for every position.

Replaces the old composite ranking, which averaged within-role percentiles: every position's #1 looked
equally valuable, a 4-game player could top the board, and the weights were chosen rather than measured.
PAR values each box-score event in scoreboard points (pll/ratings.py), shrinks each component by how
much it repeats, and was checked out of sample (research/ratings_eval.py).
"""
from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from analytics import page as P
from analytics import people
from analytics import pbp
from pll import ratings as R

P.init_page("Player ratings", "Points added per game above a replacement player at the same position: one "
            "scale for attackmen, poles, faceoff men and goalies.", scope=False)

season_df, career, games, k = pbp.ratings()
COMP = {c: R.COMPONENTS[c] for c in ["c_shoot", "c_finish", "c_assist", "c_gb", "c_ct", "c_to", "c_fo", "c_goalie",
                                     "c_pen"]}
POS_NAME = {"A": "Attack", "M": "Midfield", "FO": "Faceoff", "SSDM": "SSDM", "LSM": "LSM", "D": "Defense", "G": "Goalie"}
seasons = sorted(season_df.season.unique())

board_tab, player_tab, career_tab, method_tab = st.tabs(
    ["Season board", "Player card", "Career", "How it works"], key="par_tabs", on_change="rerun")


def _fmt(d: pd.DataFrame) -> pd.DataFrame:
    out = d.rename(columns={"overall_rank": "Rank", "pos_rank": "Pos rank", "name": "Player", "team": "Team",
                            "pos": "Pos", "games": "GP", "par_rep": "PAR/g", "par_total": "PAR total",
                            "par_g": "Value/g", **COMP})
    return out


CFG = {"PAR/g": st.column_config.NumberColumn(format="%+.2f", help="Points added per game above replacement"),
       "PAR total": st.column_config.NumberColumn(format="%+.1f", help="PAR/g x games played"),
       **{v: st.column_config.NumberColumn(format="%+.2f") for v in COMP.values()},
       "Rank": st.column_config.NumberColumn(format="%d"), "Pos rank": st.column_config.NumberColumn(format="%d")}

if board_tab.open:
    with board_tab:
        c = st.columns([1, 2.6, 1, 1.2])
        season = c[0].selectbox("Season", seasons[::-1], key="par_season")
        pos = c[1].pills("Position", list(POS_NAME), selection_mode="multi", default=list(POS_NAME),
                         format_func=lambda p: POS_NAME[p], key="par_pos")
        min_g = c[2].number_input("Min games", 1, 20, R.MIN_GAMES_RANKED, key="par_min")
        sort = c[3].radio("Sort by", ["PAR/g", "PAR total"], horizontal=True, key="par_sort")
        d = pbp.ranked(season_df[season_df.season == season], min_g)
        d = d[d.ranked & d.pos.isin(pos or list(POS_NAME))]
        d = d.sort_values("par_rep" if sort == "PAR/g" else "par_total", ascending=False)

        if len(d):
            # Photo cards rather than st.metric, which truncated names ("Michael S...") at seven columns.
            top = d.groupby("pos").head(1).set_index("pos")
            people._css()
            cols = st.columns(len(top))
            for col, (p_, r) in zip(cols, top.reindex([p for p in POS_NAME if p in top.index]).iterrows()):
                col.markdown(
                    f"<div class='stat-card' style='text-align:center;padding:10px 6px'>"
                    f"<div class='stat-label'>Best {POS_NAME[p_]}</div>"
                    f"<div style='display:flex;justify-content:center;margin:6px 0'>"
                    f"{people.photo_html(r.player_id, r['name'], True)}</div>"
                    f"<div style='font-weight:700;font-size:.92rem;line-height:1.2'>{r['name']}</div>"
                    f"<div class='stat-sub'>{r.team} · {r.par_rep:+.2f} PAR/g</div></div>",
                    unsafe_allow_html=True)

        show = ["overall_rank", "pos_rank", "name", "team", "pos", "games", "par_rep", "par_total"] + list(COMP)
        st.dataframe(_fmt(d[show]), hide_index=True, width="stretch", height=560, column_config=CFG)
        st.caption(f"{len(d)} players with {min_g}+ games. Each component is points per game, shrunk toward the "
                   "position average by how much it repeats; PAR/g is their sum minus the position's replacement "
                   "level (20th percentile of regulars). Finishing is actual minus expected points on shots, "
                   "heavily shrunk because it barely carries over.")

        st.markdown("##### Where the value comes from")
        mix = d.head(40).melt(id_vars=["name"], value_vars=list(COMP), var_name="c", value_name="v")
        mix["Component"] = mix.c.map(COMP)
        order = d.head(40).name.tolist()
        chart = alt.Chart(mix).mark_bar().encode(
            y=alt.Y("name:N", sort=order, title=None), x=alt.X("sum(v):Q", title="Points per game (before replacement)"),
            color=alt.Color("Component:N", scale=alt.Scale(scheme="tableau10")),
            tooltip=["name", "Component", alt.Tooltip("v:Q", format="+.2f")]).properties(height=14 * len(order) + 40)
        st.altair_chart(chart, width="stretch")

if player_tab.open:
    with player_tab:
        nm = season_df.sort_values("season").groupby("player_id").name.last()
        opts = season_df.sort_values("par_total", ascending=False).drop_duplicates("player_id").player_id.tolist()
        pref = P.selected_player()
        pid_pref = next((p for p in opts if nm.get(p) == pref), opts[0] if opts else None)
        pid = st.selectbox("Player", opts, index=opts.index(pid_pref) if pid_pref in opts else 0,
                           format_func=lambda p: nm.get(p, p), key="par_player")
        if pid:
            P.select_player(nm.get(pid))
            hist = pbp.ranked(season_df, R.MIN_GAMES_RANKED)
            h = hist[hist.player_id == pid].sort_values("season")
            last = h.iloc[-1]
            cr = career[career.player_id == pid]
            people.player_card(pid, nm.get(pid, pid), people.jersey_team(pid) or POS_NAME.get(last.pos, last.pos))
            m = st.columns(5)
            m[0].metric("Position", POS_NAME.get(last.pos, last.pos))
            m[1].metric(f"{int(last.season)} PAR/g", f"{last.par_rep:+.2f}")
            m[2].metric(f"{int(last.season)} rank", f"#{int(last.overall_rank)} overall" if pd.notna(last.overall_rank)
                        else "unranked", f"#{int(last.pos_rank)} {last.pos}" if pd.notna(last.pos_rank) else None,
                        delta_color="off")
            if len(cr):
                m[3].metric("Career PAR/g", f"{cr.par_rep.iat[0]:+.2f}", f"{int(cr.games.iat[0])} games", delta_color="off")
                m[4].metric("Career PAR total", f"{cr.par_total.iat[0]:+.1f}")

            left, right = st.columns([1.2, 1])
            with left:
                st.markdown("##### By season")
                st.dataframe(_fmt(h[["season", "team", "games", "par_rep", "par_total", "overall_rank", "pos_rank"]
                                    + list(COMP)]), hide_index=True, width="stretch", column_config=CFG)
            with right:
                st.markdown(f"##### {int(last.season)} components vs position average")
                pos_avg = season_df[(season_df.season == last.season) & (season_df.pos == last.pos)
                                    & (season_df.games >= R.MIN_GAMES_RANKED)][list(COMP)].mean()
                comp = pd.DataFrame({"Component": list(COMP.values()), "vs average": last[list(COMP)].astype(float).values
                                     - pos_avg.values})
                st.altair_chart(alt.Chart(comp).mark_bar().encode(
                    y=alt.Y("Component:N", sort=None, title=None), x=alt.X("vs average:Q", title="Points per game"),
                    color=alt.condition("datum['vs average'] > 0", alt.value("#2e7d32"), alt.value("#c62828")),
                    tooltip=[alt.Tooltip("vs average:Q", format="+.3f")]), width="stretch")

            st.markdown("##### Game log (raw points added, before shrinkage)")
            gl = games[games.player_id == pid].sort_values("game_date_utc", ascending=False)
            gl = gl.assign(date=pd.to_datetime(gl.game_date_utc).dt.date)[["date", "team_id", "opponent_team_id", "par"]
                                                                            + R.GAME_COMPONENTS]
            gl = gl.rename(columns={"team_id": "Team", "opponent_team_id": "Opp", "par": "Points added", **COMP})
            roll = gl.iloc[::-1].assign(**{"Last 5 avg": lambda x: x["Points added"].rolling(5, min_periods=1).mean()})
            st.altair_chart(alt.Chart(roll.reset_index(drop=True).reset_index()).mark_line(point=True).encode(
                x=alt.X("index:Q", title="Career game"), y=alt.Y("Last 5 avg:Q", title="Points added, 5-game avg"),
                tooltip=["date:T", "Opp", alt.Tooltip("Points added:Q", format="+.2f")]).properties(height=200),
                width="stretch")
            st.dataframe(gl.head(40), hide_index=True, width="stretch",
                         column_config={c: st.column_config.NumberColumn(format="%+.2f")
                                        for c in ["Points added", *COMP.values()]})

if career_tab.open:
    with career_tab:
        c = st.columns([2.6, 1, 1.2])
        pos = c[0].pills("Position", list(POS_NAME), selection_mode="multi", default=list(POS_NAME),
                         format_func=lambda p: POS_NAME[p], key="car_pos")
        min_g = c[1].number_input("Min games", 1, 100, 20, key="car_min")
        sort = c[2].radio("Sort by", ["PAR total", "PAR/g"], horizontal=True, key="car_sort")
        d = career[(career.games >= min_g) & career.pos.isin(pos or list(POS_NAME))]
        d = d.sort_values("par_total" if sort == "PAR total" else "par_rep", ascending=False)
        d = d.assign(overall_rank=range(1, len(d) + 1))
        st.dataframe(_fmt(d[["overall_rank", "name", "team", "pos", "games", "par_rep", "par_total"] + list(COMP)]),
                     hide_index=True, width="stretch", height=600, column_config=CFG)
        st.caption(f"Box-score seasons {int(min(seasons))}-{int(max(seasons))}. Team = most recent.")

if method_tab.open:
    with method_tab:
        V = pbp.read("pbp_possessions", ["season", "points"])
        v = (V.groupby("season").points.mean()).round(3) if len(V) else pd.Series(dtype=float)
        st.markdown(f"""
**One currency: scoreboard points.** A possession is worth about **{v.mean():.2f} points** (play-by-play,
{', '.join(f"{int(s)}: {x}" for s, x in v.items())}). Each event is valued by how it changes that:

| Event | Value |
|---|---|
| Shot | its *expected* value (league points per shot) minus the possession it uses; after a miss the offence keeps the ball {R.KEEP_AFTER_MISS:.0%} of the time |
| Finishing | actual minus expected points on his shots, shrunk by shots / (shots + {R.FINISH_K}); finishing barely repeats |
| Assist | {R.ASSIST_SHARE:.0%} of an assisted goal's value above a possession, taken back from the shooters so a goal is never counted twice |
| Ground ball | {R.GB_SHARE:.0%} of a possession, excluding ground balls off his own faceoff wins |
| Caused turnover / turnover | ± (a possession + {R.TRANSITION} for the transition chance) |
| Faceoff | {R.FO_W:.0%} of a possession per win above losses (a 50% specialist adds nothing); see below |
| Goalie | points saved vs a league-average save rate on the shots on goal he faced |
| Penalty | minus the league man-up conversion rate |

**Shrinkage.** Each component is pulled toward the position average by how much it repeats from one half of a
season to the other. Faceoff rate, assists and shot volume are trusted after a few games; save rate and
finishing need dozens. That is why a hot goalie or a 60%-shooting month moves the rating less than raw stats.

**Replacement.** PAR is shown above the 20th percentile of regulars at the position, so 0 is a freely
available player and positions share one scale.

**Faceoffs (reviewed December 2026).** A single faceoff win is worth about 0.12 points before the next faceoff,
but over a whole game or season a faceoff edge barely moves the score, because the other team gets the ball back
soon. PAR credits a quarter of a possession per net win (about 0.06 points). That predicts game results better
than the old half-possession value, which put four or five faceoff men in every season's top 25. Elite faceoff
men still rate near the top. This is the least certain number in PAR: values from 0.10 to 0.35 of a possession
fit the data about equally well.

**Two-way players.** Every position gets credit for offence and defence. A short-stick defensive midfielder's
shots and assists count the same as a midfielder's; since December 2026 they are trusted after about 8-15 games
(they repeat like real skill), not shrunk toward the near-zero SSDM average, so two-way SSDMs rate where their
play puts them.

**What it can't see.** Box scores don't record on-ball defence, slides or off-ball movement. When a regular
short-stick defensive midfielder misses a game his team loses about as much as when an attackman does, far more
than his PAR says, so pure defensive SSDMs and cover defenders are likely under-rated. Midfield ratings repeat
least from season to season, so read them with the most caution.

**Does it work?** Checked out of sample (`research/ratings_eval.py`):
- Roster PAR before each game predicts the margin better than points or the old composite (correlation 0.20 vs
  0.11 and 0.15 across 248 games, 2021-26), and picks the winner 58% of the time.
- A team's first-half PAR predicts its second-half scoring margin (r 0.26) better than its own first-half
  margin (0.18); first-half points don't (0.00).
- Season PAR repeats from one half to the other: LSM 0.65, D 0.63, FO 0.53, SSDM 0.50, A 0.40, G 0.25, M 0.18.
""")
        st.markdown("##### Shrinkage strength: games of evidence for half trust, position × component")
        st.dataframe(k.rename(columns=R.COMPONENTS).round(1), width="stretch")
