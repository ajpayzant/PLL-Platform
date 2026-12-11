"""Player ratings: PAR (points added per game above replacement), one scale for every position.

Replaces the old composite ranking, which averaged within-role percentiles: every position's #1 looked
equally valuable, a 4-game player could top the board, and the weights were chosen rather than measured.
PAR values each box-score event in scoreboard points (pll/ratings.py). This page shows the PERFORMANCE
version: what a player's games were actually worth, no shrinkage, checked by how well it accounts for real
game scores (research/par_review/performance.py). The Projections app keeps a separate predictive version.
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

season_df, career, games = pbp.ratings()
COMP = {c: R.COMPONENTS[c] for c in ["c_shoot", "c_finish", "c_assist", "c_gb", "c_ct", "c_to", "c_fo", "c_goalie",
                                     "c_def", "c_pen"]}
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
        # Default: 75% of the games teams have played that season (median team), so early in a season 4 games ->
        # 3 and a full season 12 -> 9. Keyed by season so each season opens on its own default; still editable.
        team_gp = games[games.season == season].groupby("team_id").game_id.nunique()
        auto_min = max(1, int(0.75 * team_gp.median())) if len(team_gp) else R.MIN_GAMES_RANKED
        min_g = c[2].number_input("Min games", 1, 20, min(auto_min, 20), key=f"par_min_{season}",
                                  help="Defaults to 75% of the games teams have played this season.")
        sort = c[3].radio("Sort by", ["PAR/g", "PAR total"], horizontal=True, key="par_sort")
        d = pbp.ranked(season_df[season_df.season == season], min_g)
        d = d[d.ranked & d.pos.isin(pos or list(POS_NAME))]
        d = d.sort_values("par_rep" if sort == "PAR/g" else "par_total", ascending=False)

        if len(d):
            # Photo cards rather than st.metric, which truncated names ("Michael S...") at seven columns.
            # One position picked: its top 3. Several: the best at each.
            one = d.pos.nunique() == 1
            if one:
                top = d.head(3).assign(label=[f"#{i} {POS_NAME[p_]}" for i, p_ in enumerate(d.head(3).pos, 1)])
            else:
                top = d.groupby("pos").head(1).set_index("pos")
                top = top.reindex([p for p in POS_NAME if p in top.index]).reset_index()
                top["label"] = "Best " + top.pos.map(POS_NAME)
            people._css()
            cols = st.columns(len(top))
            for col, (_, r) in zip(cols, top.iterrows()):
                col.markdown(
                    f"<div class='stat-card' style='text-align:center;padding:10px 6px'>"
                    f"<div class='stat-label'>{r.label}</div>"
                    f"<div style='display:flex;justify-content:center;margin:6px 0'>"
                    f"{people.photo_html(r.player_id, r['name'], True)}</div>"
                    f"<div style='font-weight:700;font-size:.92rem;line-height:1.2'>{r['name']}</div>"
                    f"<div class='stat-sub'>{r.team} · {r.par_rep:+.2f} PAR/g</div></div>",
                    unsafe_allow_html=True)

        show = ["overall_rank", "pos_rank", "name", "team", "pos", "games", "par_rep", "par_total"] + list(COMP)
        st.dataframe(_fmt(d[show]), hide_index=True, width="stretch", height=560, column_config=CFG)
        st.caption(f"{len(d)} players with {min_g}+ games. Each component is the points per game his play "
                   "actually added; PAR/g is their sum minus the position's replacement level (20th percentile "
                   "of regulars). Finishing is actual minus expected points on his shots (a goalie shares the "
                   "result of a shot on goal, so no goal counts twice). Small samples swing: check games played.")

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

            st.markdown("##### Game log (points added each game)")
            gl = games[games.player_id == pid].sort_values("game_date_utc", ascending=False)
            gl = gl.assign(date=pd.to_datetime(gl.game_date_utc).dt.date)[["date", "team_id", "opponent_team_id", "par"]
                                                                            + list(COMP)]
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
        min_g = c[1].number_input("Min games", 1, 100, 25, key="car_min")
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
**What PAR is.** A record of real performance: the goals of margin a player's play actually added per game,
above what a replacement-level player at his position adds. Nothing is projected or pulled toward an average,
so a season PAR is exactly that season's games and a career PAR is every game. It is a measure of what
happened, not a forecast. (The Projections app uses its own predictive version for roster changes.)

**One currency: scoreboard points.** A possession is worth about **{v.mean():.2f} points** (play-by-play,
{', '.join(f"{int(s)}: {x}" for s, x in v.items())}). Each event is valued by how it changes that:

| Event | Value |
|---|---|
| Shot | its *expected* value (league points per shot; 2-point attempts at the 2-point rate) minus the possession it uses; after a miss the offence keeps the ball {R.KEEP_AFTER_MISS:.0%} of the time |
| Finishing | actual minus expected points on his shots: all of the credit for putting shots on goal, and {R.SHOOTER_SHARE:.0%} of the result once the shot is on goal (the goalie owns the other {1 - R.SHOOTER_SHARE:.0%}) |
| Assist | {R.ASSIST_SHARE:.0%} of an assisted goal's value above a possession, taken back from the shooters so a goal is never counted twice |
| Ground ball | {R.GB_SHARE:.0%} of a possession, excluding ground balls off his own faceoff wins |
| Caused turnover / turnover | a turnover costs a possession + {R.TRANSITION} for the transition chance. When a defender caused it, the play is split: {R.CT_SHARE:.0%} credit to him, {1 - R.CT_SHARE:.0%} charged to the player who lost the ball (unforced turnovers are charged in full) |
| Faceoff | {R.FO_W:.0%} of a possession per win above losses (a 50% specialist adds nothing); see below |
| Goalie | {(1 - R.SHOOTER_SHARE) * (1 - R.SAVE_DEF_SHARE):.0%} of the goals saved vs a league-average save rate on the shots on goal he faced (2-point goals count 2) |
| Team defence | the other {(1 - R.SHOOTER_SHARE) * R.SAVE_DEF_SHARE:.1%} of those goals saved, split equally among the game's defenders, LSMs and SSDMs |
| Penalty | minus the league man-up conversion rate |

**Shooter vs goalie.** Every goal is both the shooter beating the goalie and the goalie being beaten. Giving each
side full credit counted every goal twice and made goalies look like the most valuable players in the league.
Splitting the result of a shot on goal evenly accounts for real game scores best. A caused turnover is the same kind
of play (one defender's win is one ball carrier's loss), so it is split the same way.

**Goalie vs defence.** A save rate is partly the goalie and partly the shots his defence lets through. In a model of
12,983 shots on goal (2021-26) with a term for the goalie, the defence and the shooter, the defence explained more
of the variation than the goalie did, and when two goalies shared one defence the gap between them elsewhere barely
carried over. So {R.SAVE_DEF_SHARE:.0%} of a goalie's save credit goes to the poles and SSDMs who played in front of
him, shared equally because the box score can't say which defender forced a bad shot. That is the cautious end of
what the data supports: elite goalies stay near the top. Team totals don't change.

**Replacement.** PAR is shown above the 20th percentile of regulars at the position (at least
{R.MIN_GAMES_RANKED} games) over this season and the two before, so 0 is a freely available player and every
position shares one scale. Three seasons, not one: a single season has only about 12 goalies and 9 faceoff men,
and its 20th percentile jumped by up to 0.4 a game from one year to the next on chance alone. The level matches
what teams actually got from fill-ins when a regular was out.

**Goalie ground balls.** A goalie who picks up his own rebound gets the same ground-ball credit as a defender
would. It averages about 0.03 a game (at most 0.12), and two-thirds of rebounds are won by the defence either way.

**Faceoffs (reviewed December 2026).** A single faceoff win is worth about 0.12 points before the next faceoff,
but over a whole game a faceoff edge moves the score far less, because the other team gets the ball back soon.
PAR credits a quarter of a possession per net win (about 0.06 points). At that value, team faceoff PAR shows up
on the scoreboard at close to face value; the old half-possession value put four or five faceoff men in every
season's top 25.

**Two-way players.** Every position gets credit for offence and defence: a short-stick defensive midfielder's
shots and assists count the same as anyone's.

**What it can't see.** Box scores don't record on-ball defence, slides or off-ball movement. When a regular
short-stick defensive midfielder misses a game his team loses about as much as when an attackman does, far more
than his PAR says, so pure defensive SSDMs and cover defenders are likely under-rated. Small samples swing: a
goalie's four-game hot streak is real performance, but set the minimum games before comparing.

**Does it add up?** Summed over each team's players, PAR tracks real game margins (2021-26, 554 team-games):
""")
        st.dataframe(pd.DataFrame({
            "Check": ["Team PAR difference vs game margin: correlation", "Goals of margin per point of PAR (1.00 = face value)",
                      "Per position: A / M / FO", "Per position: SSDM / LSM / D / G"],
            "Result": ["0.93", "0.90", "0.85 / 0.86 / 0.88", "0.70 / 0.75 / 0.63 / 1.15"]}),
            hide_index=True, width="stretch")
        st.caption("Poles and SSDMs show up on the scoreboard at less than face value per point: their PAR comes from "
                   "ground balls, caused turnovers and penalties, which box scores record unevenly. "
                   "Script: research/par_review/performance.py.")
