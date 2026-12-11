"""
Data Guide — what each stat means, how each score is built, and what not to trust.

The previous version was three hand-maintained tables of prose. Its ranking
weights ("Offense: 62% Base Impact + 20% Role Context + 10% Usage + 8% Goal
Value") matched neither the Player Rankings page nor the warehouse that computes
the number, and its metric definitions were a 30-row subset while the registry
carried definitions for far more.

So this page no longer stores its own copy of anything. Definitions come from
`shared/metrics.py` — the same source the tables and charts format from, meaning a
definition here is the definition in use. Score weights come from
`analytics/scoring.py`, and the check at the bottom of the Rankings tab re-derives
the score from the mart's component columns to prove the two still agree.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from analytics import metrics as M
from analytics import page as P
from analytics import roles
from analytics import scoring
from analytics import ui
from analytics.db import query_df, table_exists

ctx = P.init_page(
    "Stat definitions",
    "Definitions, formulas and the data's known limits — read from the same "
    "registry the rest of the app formats with.",
    # This page covers every segment on its own terms, so the sidebar's
    # regular/playoffs selector would be decorative here.
    scope=False,
)

# One representative value per unit, so the glossary can show how a metric renders
# rather than naming an internal format code the reader has no way to interpret.
EXAMPLE_VALUES = {
    M.UNIT_INT: 1234,
    M.UNIT_NUM1: 12.34,
    M.UNIT_NUM2: 12.3,
    M.UNIT_AUTO: 12.34,
    M.UNIT_PCT01: 0.283,
    M.UNIT_PCT100: 28.3,
    M.UNIT_SCORE: 84.2,
    M.UNIT_SEC: 1275,
    M.UNIT_SEC_TOTAL: 4830,
    M.UNIT_TEXT: "text",
}

tab_glossary, tab_rankings, tab_styles, tab_limits = st.tabs(
    ["Glossary", "Player Rankings", "Team Styles", "Known limits"]
)

# ============================================================
# GLOSSARY
# ============================================================

with tab_glossary:
    st.markdown(
        "Every metric the app knows about, grouped by what it measures. "
        "The direction column says which way is good, which is what drives sorting "
        "and the colour scales elsewhere."
    )

    defined = [k for k, m in M.METRICS.items() if m.definition]
    grouped = M.by_family(defined)

    search = st.text_input(
        "Filter", placeholder="save, faceoff, possession…", key="guide_search",
    ).strip().lower()

    family_options = [M.FAMILY_LABELS.get(f, f.title()) for f in grouped]
    chosen = st.multiselect(
        "Families", options=family_options, default=[], key="guide_families",
        help="Leave empty to show every family.",
    )

    shown_any = False
    for fam, keys in grouped.items():
        label = M.FAMILY_LABELS.get(fam, fam.title())
        if chosen and label not in chosen:
            continue
        rows = []
        for key in keys:
            metric = M.METRICS[key]
            haystack = f"{key} {metric.label} {metric.definition}".lower()
            if search and search not in haystack:
                continue
            rows.append({
                "metric": metric.label,
                "column": key,
                "definition": metric.definition,
                "direction": M.direction_note(key),
                "format": M.format_as(metric.unit,
                                      EXAMPLE_VALUES.get(metric.unit, 12.34)),
            })
        if not rows:
            continue
        shown_any = True
        ui.section(label)
        st.dataframe(
            pd.DataFrame(rows).rename(columns={
                "metric": "Metric", "column": "Warehouse Column",
                "definition": "Definition", "direction": "Direction",
                "format": "Shown As",
            }),
            width="stretch", hide_index=True,
            height=min(520, 40 + 35 * len(rows)),
        )

    if not shown_any:
        st.info("No metrics match that filter.")

    undefined = [k for k, m in M.METRICS.items() if not m.definition]
    st.caption(
        f"{len(defined):,} of {len(M.METRICS):,} registered metrics carry a written "
        f"definition. The remaining {len(undefined):,} are self-explanatory counts "
        "and identity columns (team name, games, goals) that are labelled and "
        "formatted but not described."
    )

# ============================================================
# PLAYER RANKINGS
# ============================================================

with tab_rankings:
    # Loaded once and reused: the compression note quotes the mart's own peer-pool
    # sizes, and the check at the bottom re-derives the score from the same rows.
    profiles = (query_df("SELECT * FROM marts.player_ranking_profiles")
                if table_exists("marts", "player_ranking_profiles")
                else pd.DataFrame())

    st.markdown(
        "**Overall Score** blends two components. Both are on a 0–100 scale where "
        "50 is average *for the player's own role* in the ranking context, so the "
        "two are comparable before they are weighted."
    )

    for key, (name, blurb) in scoring.COMPONENTS.items():
        st.markdown(f"**{name}** — {blurb}")

    ui.section("Weights by role",
               "The weighted blend the warehouse applies. Defenders and specialists "
               "lean harder on their role score because there is less cross-role "
               "production to measure them by.")

    weights = scoring.weights_frame()
    st.dataframe(
        weights.rename(columns={
            "role_group": "Role",
            "role_performance": "Role Performance",
            "cross_role_impact": "Cross-Role Impact",
            "role_performance_inputs": "Role Performance is built from",
        }).style.format({
            "Role Performance": "{:.0%}",
            "Cross-Role Impact": "{:.0%}",
        }),
        width="stretch", hide_index=True, height=190,
    )

    # Career is the widest pool, and the one the note quotes. Pools halve in a
    # single-season context, which the limits tab shows in full.
    career = (profiles[profiles["ranking_context"] == "Career"]
              if "ranking_context" in profiles.columns else profiles)
    ui.note_box("Two-way players", scoring.TWO_WAY_NOTE)
    ui.note_box("Small samples", scoring.SHRINKAGE_NOTE)
    ui.note_box("Comparing roles", scoring.RPS_NORMALIZATION_NOTE)
    ui.note_box(
        "Specialist compression",
        scoring.transfer_note(scoring.peer_sizes_from_mart(career), "the career view"),
    )
    ui.note_box("Scale calibration", scoring.CALIBRATION_NOTE)
    ui.note_box("Do not compare scores across contexts",
                scoring.CONTEXT_COMPARABILITY_NOTE)
    ui.note_box("Peer Standing is shown but not scored", scoring.PSS_METHOD_NOTE)

    ui.section("Score tiers", "How to read a score at a glance.")
    st.dataframe(
        pd.DataFrame(scoring.SCORE_TIERS, columns=["Score", "Tier", "Meaning"]),
        width="stretch", hide_index=True, height=220,
    )

    # The weights above are asserted by this page; this check proves them.
    ui.section("Formula check",
               "The weights on this page are re-applied to the mart's own component "
               "columns and compared against its published score. Agreement means "
               "this page still describes what the warehouse actually does.")

    if len(profiles):
        results = []
        contexts = (profiles["ranking_context"].dropna().unique()
                    if "ranking_context" in profiles.columns else [None])
        for context in contexts:
            subset = (profiles if context is None
                      else profiles[profiles["ranking_context"] == context])
            check = scoring.verify_against_mart(subset)
            results.append({
                "context": context or "All",
                "players_checked": check["checked"],
                "agrees": "yes" if check["matches"] else "no",
                "spread": check["spread"],
                "calibration_shift": check.get("median_shift"),
                "clipped": check.get("clipped", 0),
            })
        frame = pd.DataFrame(results)
        st.dataframe(
            frame.rename(columns={
                "context": "Ranking Context", "players_checked": "Players Checked",
                "agrees": "Agrees", "spread": "Spread",
                "calibration_shift": "Calibration Shift",
                "clipped": "Excluded (at 0/100)",
            }).style.format({"Spread": "{:.4f}", "Calibration Shift": "{:+.3f}"},
                            na_rep="—"),
            width="stretch", hide_index=True, height=180,
        )
        st.caption(
            "Spread is the range of the difference between the rebuilt and published "
            "scores within a context. It is not zero because the warehouse shifts "
            "each context's median toward 50 after blending — a constant offset, "
            "shown in the calibration column. A spread near zero means only that "
            "constant separates them. The last column counts players whose score the "
            "warehouse clipped to 0 or 100; for them the difference is the clip "
            "rather than the shift, so they sit outside the comparison."
        )
        if any(r["agrees"] == "no" for r in results):
            st.error(
                "The weights on this page no longer reproduce the mart's score. "
                "`analytics/scoring.py` needs updating against "
                "`scripts/build_warehouse.py`."
            )
    else:
        st.info("The ranking mart is not present in this warehouse build.")

# ============================================================
# TEAM STYLES
# ============================================================

with tab_styles:
    st.markdown(
        "Team style scores describe **how** a team plays rather than how well. "
        "There are six, each a 0–100 blend of per-game rates, and one overall score "
        "that blends the six."
    )

    ui.section("What each score measures",
               "And what it is built from, with each input's weight inside that "
               "score. The first column's weight is the score's share of Overall "
               "Style.")

    style_weights = scoring.style_weights_frame()
    st.dataframe(
        style_weights.rename(columns={
            "style_score": "Style Score",
            "weight_in_overall": "Share of Overall",
            "built_from": "Built From",
            "definition": "Measures",
        }).style.format({"Share of Overall": "{:.0%}"}),
        width="stretch", hide_index=True, height=250,
    )

    ui.note_box("Style is not quality", scoring.STYLE_QUALITY_NOTE)
    ui.note_box("Scores are relative to the teams shown", scoring.STYLE_SCALING_NOTE)

    ui.section("Label bands",
               "The text profiles (Pace, Offensive Profile, Defensive Profile, "
               "Possession Profile) are these bands applied to the matching score.")
    st.dataframe(
        pd.DataFrame(scoring.STYLE_LABEL_BANDS, columns=["Score", "Band"]),
        width="stretch", hide_index=True, height=220,
    )

    ui.section("Formula check",
               "The shares above are re-applied to the mart's component scores and "
               "compared against its published Overall Style.")
    if table_exists("marts", "team_style_profiles"):
        style_check = scoring.verify_style_overall(
            query_df("SELECT * FROM marts.team_style_profiles"))
        if style_check["checked"]:
            st.caption(
                f"{style_check['checked']:,} team-context rows checked — "
                f"largest difference {style_check['max_diff']:.4f}."
            )
            if not style_check["matches"]:
                st.error(
                    "The style weights on this page no longer reproduce the mart's "
                    "Overall Style. `analytics/scoring.py` needs updating against "
                    "`scripts/build_warehouse.py`."
                )
        else:
            st.info("The style mart does not carry the component score columns.")
    else:
        st.info("The team style mart is not present in this warehouse build.")

# ============================================================
# KNOWN LIMITS
# ============================================================

with tab_limits:
    st.markdown(
        "What this data cannot tell you. Each of these affects how a number on "
        "another page should be read."
    )

    current = max(ctx.seasons) if ctx.seasons else None

    # The scope selector is the newest thing a reader can get wrong, so it is
    # explained before the older caveats.
    ui.note_box(
        "Regular season, playoffs, or both",
        "Every page except this one, the Schedule and Data checks carries a **Games "
        "included** selector in the sidebar, and it decides which games each stat "
        "counts:\n\n"
        "* **Regular season** — the default, and what the league reports its "
        "leaders on. Unchanged from before playoff games were ingested.\n"
        "* **Regular + playoffs** — one combined sample. Per-game rates move "
        "least; totals, career figures and last-5/last-10 windows move most, "
        "because a playoff game is the most recent game a team played.\n"
        "* **Playoffs only** — a four-to-five-game sample per team at most. Ranks "
        "and composite scores built on it are not comparable with regular-season "
        "ones, and the ranking pool is small enough that a single game moves a "
        "player several places.\n\n"
        "The three are stored as separate tables, so a page never mixes them. "
        "Where a scope has no table — no playoff games of that kind exist yet — "
        "the page shows no rows rather than regular-season rows under a playoff "
        "heading. Data checks lists which scoped tables the current build wrote.",
    )

    ui.note_box(
        "Playoff games are a different game",
        "Format aside, the postseason field is a different competitive sample: "
        "shorter benches, tighter defence, and only the better teams are in it. "
        "Combining it with 18 regular-season games is defensible for a career "
        "total and misleading for a rate. Champions Series and the All-Star Game "
        "are excluded entirely — a different format, and the All-Star Game sits "
        "mid-season where it would renumber every game after it.",
    )

    ui.note_box(
        "Completed games versus scheduled games",
        "Every average and total in the app is built from games whose stats have "
        "landed in the warehouse. A game that has been played but not yet scraped "
        "is still flagged `scheduled` and contributes nothing — see the Schedule "
        "page, which separates the two, and Data checks for coverage by season.",
    )

    if current is not None:
        ui.note_box(
            f"{current} is in progress",
            "Early-season ranks, trends and composite scores rest on few games. The "
            "ranking scores compress specialists harder in small samples for exactly "
            "this reason, but a ten-game sample is still a ten-game sample.",
        )

    ui.note_box(
        "Possession data is provider-tracked",
        "Possession time and the offensive-sequence proxy come from the provider "
        "feed and are not consistent across every historical game. Everything "
        "per-100-possessions depends on them, so check coverage on Data checks before "
        "leaning on a pace-adjusted figure.",
    )

    ui.note_box(
        "Offensive sequences are a proxy, not a possession count",
        "The league does not publish a possession count the way basketball does. "
        "`offensive_sequence_proxy` is estimated, so per-100 rates are good for "
        "comparing teams within a season and poor for precise claims about a rate's "
        "absolute level.",
    )

    ui.note_box(
        "Scores and goals are different things",
        "A two-point goal is one goal and two scores. Any comparison of scoring "
        "needs to pick one and stay with it — the registry's labels say which is "
        "which, and the Glossary tab spells out both.",
    )

    ui.note_box(
        "\"Career\" starts in 2022, not 2019",
        "The league's first season was 2019; this warehouse holds 2022 onward. The "
        "Career context is therefore a five-season window, not a full career, and it "
        "undercounts anyone who debuted before 2022. Each ranking context carries a "
        "`ranking_context_season_span` column saying exactly which seasons it draws "
        "on.",
    )

    ui.note_box(
        "A score means nothing outside its own context",
        scoring.CONTEXT_COMPARABILITY_NOTE,
    )

    ui.note_box(
        "Composite scores are opinions",
        "Overall Score, the role scores and the style scores are weighted blends "
        "chosen by this project, not league-official figures. The Role percentiles "
        "tab shows every weight so the opinion is inspectable and arguable.",
    )

    ui.note_box(
        "A rank is only as wide as its pool",
        "Specialist ranks and all-player ranks answer different questions. The "
        "pools below are what a player is actually compared against in each "
        "ranking context — a season pool is roughly half a career pool, so "
        "\"third among goalies\" means less in one than the other.",
    )

    pools = scoring.peer_sizes_frame(profiles)
    if len(pools):
        ui.section("Peer-pool sizes by ranking context")
        ui.display_table(
            pools.rename(columns={"ranking_context": "Ranking Context"}), height=280)
    else:
        counted = roles.role_counts(ctx.players)
        if len(counted):
            ui.section("Players by role")
            ui.display_table(counted, height=200)

st.divider()
nav = st.columns(3)
with nav[0]:
    P.link_to("rankings", "Player rankings →")
with nav[1]:
    P.link_to("styles", "Team styles →")
with nav[2]:
    P.link_to("qa", "Data checks →")
