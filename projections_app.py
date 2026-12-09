"""PLL game projections: Slate · Game · Props · Lineups · History · How it works.

    streamlit run projections_app.py

Every game is simulated from the dressed lineups (PLL gameday roster, else the team's last game minus
Out/IR players, else whatever the user saved on Lineups). Data comes from the `data` release
(pll/cloud.py); set PLL_DATA_SYNC=0 to use locally built data.
"""
from __future__ import annotations

import datetime as dt
import html
import json
import os
import threading
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from pll import boss, cloud, history
from pll import live as L
from pll import model as M
from pll import pricing as PR
from pll import store, ui

st.set_page_config(page_title="PLL Projections", page_icon="🥍", layout="wide")
ui.setup()
PROJ, ACT, MUTED = "#2a78d6", "#eb6834", "#8a8984"
N_SIMS = int(os.environ.get("PLL_SIMS", "10000"))
ROOT = Path(__file__).resolve().parent
BACKTEST = ROOT / "research" / "results" / "backtest_final_summary.csv"

# stat -> short column label
SHORT = {"points": "PTS", "goals": "G", "assists": "A", "two_point_goals": "2PG", "shots": "Shots",
         "shots_on_goal": "SOG", "ground_balls": "GB", "caused_turnovers": "CT", "turnovers": "TO",
         "saves": "SV", "faceoffs_won": "FOW"}
LONG = {"points": "Points", "goals": "Goals", "assists": "Assists", "two_point_goals": "2-point goals",
        "shots": "Shots", "shots_on_goal": "Shots on goal", "ground_balls": "Ground balls",
        "caused_turnovers": "Caused turnovers", "turnovers": "Turnovers", "saves": "Saves",
        "faceoffs_won": "Faceoff wins"}
POS_ORDER = {"A": 0, "M": 1, "FO": 2, "SSDM": 3, "LSM": 4, "D": 5, "G": 6}


@st.cache_data(ttl=600, show_spinner="Checking for new data...")
def _sync() -> bool:
    """Pull the newest data release (no-op with PLL_DATA_SYNC=0 or offline)."""
    return cloud.ensure_data()


if _sync():
    st.cache_resource.clear()
if not (M.DATA / "game_manifest_all.parquet").exists():
    _sync.clear()
    st.warning("No PLL data yet. The app downloads it from this repo's `data` release, which the "
               "**Refresh PLL data** workflow publishes; reload in a minute, or build locally with "
               "`python pipeline/run_all.py`.")
    st.stop()


# ---------------------------------------------------------------- data + model

def _mtime() -> float:
    f = M.DATA / "game_manifest_all.parquet"
    return f.stat().st_mtime if f.exists() else 0.0


def built_at() -> str:
    b = cloud.local_manifest().get("built_at")
    return b or dt.datetime.fromtimestamp(_mtime(), dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def fresh() -> str:
    return ui.fresh(pd.Timestamp(built_at()).tz_convert(None).isoformat())


@st.cache_resource(max_entries=1, show_spinner=False)
def _data(mtime: float):
    return M.load_data()


@st.cache_resource(max_entries=1, show_spinner=False)
def _schedule(mtime: float) -> pd.DataFrame:
    return L.schedule()


def schedule() -> pd.DataFrame:
    return _schedule(_mtime())


@st.cache_resource(max_entries=6, show_spinner="Fitting the model to every game before this date...")
def _fitted(date: str, mtime: float):
    """A model fitted on games before `date`. project() mutates the model, so callers hold the lock."""
    return M.PLLModel(data=_data(mtime), n_sims=N_SIMS).fit(date), threading.Lock()


def fitted(date: str):
    return _fitted(date, _mtime())


@st.cache_resource(max_entries=1, show_spinner=False)
def _players(date: str, mtime: float) -> pd.DataFrame:
    m, _ = fitted(date)
    return L.player_table(m)


def players(date: str) -> pd.DataFrame:
    return _players(date, _mtime())


def lineups(date: str, game_id, home: str, away: str) -> tuple[L.Lineup, L.Lineup]:
    m, _ = fitted(date)
    return L.lineup(m, game_id, home, date), L.lineup(m, game_id, away, date)


def _lu_key(lu: L.Lineup) -> str:
    return json.dumps([lu.team_id, lu.players, lu.goalie, lu.positions, lu.off, lu.dfn, lu.source])


@st.cache_data(max_entries=48, show_spinner="Simulating the game...")
def _project(date: str, home_key: str, away_key: str, playoff: bool, game_id, mtime: float) -> dict:
    """Projection summary for one (game, lineups): player means and P(X >= k) ladders, score sims as
    int16, and the BOSS file. Raw player simulations (~25 MB a game) are not kept."""
    h, a = (L.Lineup(*json.loads(k)[:4], off=json.loads(k)[4], dfn=json.loads(k)[5], source=json.loads(k)[6])
            for k in (home_key, away_key))
    m, lock = fitted(date)
    with lock:
        gp = L.project(m, h, a, date, playoff=playoff, n_sims=N_SIMS)
        nm = L.names(m)
    rows = []
    for p in gp.players:
        r = {"player_id": p.player_id, "Player": nm.get(p.player_id, p.name), "Team": p.team_id, "Pos": p.pos}
        for s, d in p.dist.items():
            r[s] = float(p.mean[s])
            r[f"{s}_lad"] = PR.ladder(d, PR.ladder_len(d))
        if "p" in p.extra:
            r["fo_pct"] = float(p.extra["p"])
        rows.append(r)
    meta = {"game_id": game_id, "playoff": playoff}
    return {"home": gp.home, "away": gp.away, "date": gp.date, "mu_h": gp.home_scores, "mu_a": gp.away_scores,
            "sh": np.asarray(gp.sims_home, dtype=np.int16), "sa": np.asarray(gp.sims_away, dtype=np.int16),
            "players": pd.DataFrame(rows), "detail": gp.detail,
            "boss": boss.to_json(gp, names=nm, game_meta=meta), "boss_name": boss.filename(gp)}


def project(date: str, game_id, home: str, away: str, playoff: bool) -> tuple[dict, L.Lineup, L.Lineup]:
    h, a = lineups(date, game_id, home, away)
    return _project(date, _lu_key(h), _lu_key(a), playoff, game_id, _mtime()), h, a


# ---------------------------------------------------------------- formatting

def american(p) -> str:
    if p is None or not np.isfinite(p) or p <= 0 or p >= 1:
        return "—"
    return PR.american(min(max(p, 0.005), 0.995))


def odds_mode() -> bool:
    return st.session_state.get("prob_view", "%") == "Fair odds"


def odds_toggle():
    st.sidebar.segmented_control("Probabilities", ["%", "Fair odds"], default="%", key="prob_view",
                                 help="Fair odds = the no-vig American price implied by the model's probability.")


def ge(lad, k: int) -> float:
    """P(X >= k) from a ladder (k >= 1); 0 beyond the simulated range."""
    return float(lad[k - 1]) if isinstance(lad, list) and k - 1 < len(lad) else 0.0


def esc(x) -> str:
    return html.escape(str(x))


# prop columns: header -> (stat, k) meaning P(stat >= k), i.e. the over on k - 0.5
PROPS = {f"o{k - 0.5:g} {SHORT[s]}": (s, k) for s, ks in {
    "points": (1, 2, 3, 4), "goals": (1, 2, 3), "assists": (1, 2), "two_point_goals": (1,),
    "shots": (3, 5, 7), "shots_on_goal": (2, 3, 4), "ground_balls": (1, 2, 3, 5), "caused_turnovers": (1, 2)}.items()
    for k in ks}
VIEWS = {
    "Overview": ["PTS", "G", "A", "Shots", "SOG", "GB", "o0.5 PTS", "o1.5 PTS", "o2.5 PTS", "o0.5 G", "o1.5 G"],
    "Scoring": ["PTS", "G", "2PG", "A", "o0.5 PTS", "o1.5 PTS", "o2.5 PTS", "o3.5 PTS", "o0.5 G", "o1.5 G", "o2.5 G",
                "o0.5 A", "o1.5 A", "o0.5 2PG"],
    "Shooting": ["Shots", "SOG", "G", "o2.5 Shots", "o4.5 Shots", "o6.5 Shots", "o1.5 SOG", "o2.5 SOG", "o3.5 SOG"],
    "Defence & possession": ["GB", "CT", "TO", "o0.5 GB", "o1.5 GB", "o2.5 GB", "o4.5 GB", "o0.5 CT", "o1.5 CT"],
}
ID_COLS = ["Team", "Pos", "Player"]


def player_table(p: pd.DataFrame) -> pd.DataFrame:
    """Field players (goalies have their own table) in position order, means + prop probabilities."""
    q = p[p.Pos != "G"].copy()
    q["_o"] = q.Pos.map(POS_ORDER).fillna(9)
    q = q.sort_values(["Team", "_o", "points"], ascending=[True, True, False])
    out = q[["Team", "Pos", "Player"]].copy()
    for s, lab in SHORT.items():
        if s in q and s not in ("saves", "faceoffs_won"):
            out[lab] = q[s]
    for h, (s, k) in PROPS.items():
        out[h] = [ge(x, k) for x in q[f"{s}_lad"]] if f"{s}_lad" in q else np.nan
    return out.reset_index(drop=True)


def show(t: pd.DataFrame, view: str | None = None, height="auto"):
    t = t.copy()
    if view:
        t = t[[c for c in ID_COLS if c in t] + [c for c in VIEWS[view] if c in t]]
    pcols = [c for c in t.columns if c in PROPS]
    if odds_mode():
        for c in pcols:
            t[c] = t[c].map(american)
        pcols = []
    else:
        t[pcols] = (t[pcols] * 100).round()
    cfg = {c: st.column_config.NumberColumn(c, format="%.2f", width="small") for c in SHORT.values()}
    cfg |= {c: st.column_config.ProgressColumn(c, format="%d%%", min_value=0, max_value=100, width=78) for c in pcols}
    cfg["Team"] = st.column_config.TextColumn("Team", width=50, pinned=True)
    cfg["Pos"] = st.column_config.TextColumn("Pos", width=52, pinned=True)
    cfg["Player"] = st.column_config.TextColumn("Player", width=160, pinned=True)
    st.dataframe(t, hide_index=True, column_config=cfg, width="stretch", height=height)


def view_picker(key: str) -> str:
    return st.segmented_control("View", list(VIEWS), default="Overview", key=key,
                                help="Which stats to show. Probabilities are for the over.") or "Overview"


# ---------------------------------------------------------------- game markets

def markets(pr: dict) -> dict:
    sh, sa = pr["sh"].astype(int), pr["sa"].astype(int)
    tot, mar = sh + sa, sh - sa
    p_home = float((mar > 0).mean())
    total_line = float(np.floor(np.median(tot)) + 0.5)
    fav_home = pr["mu_h"] >= pr["mu_a"]
    fm = mar if fav_home else -mar                       # favourite's margin
    spread = max(1.5, float(np.floor(np.median(fm)) + 0.5)) if np.median(fm) > 1 else 1.5
    alt_tot = {t: float((tot > t).mean()) for t in np.arange(total_line - 4, total_line + 5)}
    alt_spr = {k: float((fm > k).mean()) for k in np.arange(0.5, 6.0)}
    return dict(p_home=p_home, total=total_line, p_over=float((tot > total_line).mean()), fav_home=fav_home,
                spread=spread, p_fav_cover=float((fm > spread).mean()), alt_tot=alt_tot, alt_spr=alt_spr)


BOARD_CSS = """<style>
.gb{font-family:"Source Sans Pro","Segoe UI",sans-serif;max-width:860px;border:1px solid var(--line);border-radius:10px;
    padding:10px 12px 8px;background:var(--card);color:var(--ink)}
.gb .bar{display:flex;height:6px;border-radius:3px;overflow:hidden;margin:2px 0 4px}
.gb .bar span{display:block}
.gb .barlab{display:flex;justify-content:space-between;font-size:11px;color:var(--ink2);margin-bottom:6px}
.gb table{width:100%;border-collapse:separate;border-spacing:4px 4px}
.gb th{font-size:11px;font-weight:600;color:var(--ink2);text-align:center;padding:0 4px;text-transform:uppercase;letter-spacing:.03em}
.gb td{text-align:center;border-radius:7px;padding:4px 6px;background:var(--cell);line-height:1.15}
.gb td.t{text-align:left;background:none;padding-left:0;white-space:nowrap}
.gb td.fav{background:var(--tint)}
.gb .o{font-weight:700;font-size:15px}.gb .p{font-size:11px;color:var(--ink2)}
.gb .tm{font-weight:700;font-size:15px}.gb .xg{font-size:11px;color:var(--ink2)}
.gb.sm{padding:8px 9px 6px}.gb.sm .o,.gb.sm .tm{font-size:13px}.gb.sm td{padding:3px 4px}
.gb .ttl{font-size:12px;font-weight:600;color:var(--ink2);margin-bottom:2px}
</style>"""


def _cell(label: str, p: float) -> str:
    return (f"<td class='{'fav' if p >= 0.5 else ''}'><div class='o'>{label}{' ' if label else ''}{american(p)}</div>"
            f"<div class='p'>{p:.0%}</div></td>")


def board_html(pr: dict, small: bool = False, title: str = "") -> str:
    """Sportsbook-style card: win-probability bar, then away / home rows with fair moneyline, spread, total."""
    mk = markets(pr)
    ph, pa = mk["p_home"], 1 - mk["p_home"]
    rows = ""
    for side, team, mu, pw in (("away", pr["away"], pr["mu_a"], pa), ("home", pr["home"], pr["mu_h"], ph)):
        fav = (side == "home") == mk["fav_home"]
        spr = _cell(f"-{mk['spread']:g}", mk["p_fav_cover"]) if fav else _cell(f"+{mk['spread']:g}", 1 - mk["p_fav_cover"])
        tot = _cell(f"o{mk['total']:g}", mk["p_over"]) if side == "away" else _cell(f"u{mk['total']:g}", 1 - mk["p_over"])
        rows += (f"<tr><td class='t'><span class='tm'>{esc(L.team_name(team))}</span> "
                 f"<span class='xg'>{mu:.1f} proj</span></td>{_cell('', pw)}{spr}{tot}</tr>")
    bar = (f"<div class='bar'><span style='width:{pa:.1%};background:{ACT}'></span>"
           f"<span style='width:{ph:.1%};background:{PROJ}'></span></div>"
           f"<div class='barlab'><span>{pr['away']} {pa:.0%}</span><span>win probability</span>"
           f"<span>{ph:.0%} {pr['home']}</span></div>")
    ttl = f"<div class='ttl'>{esc(title)}</div>" if title else ""
    return (f"<div class='gb{' sm' if small else ''}'>{ttl}{bar}<table><tr><th></th><th>Moneyline</th><th>Spread</th>"
            f"<th>Total</th></tr>{rows}</table></div>")


def alt_lines(pr: dict):
    mk = markets(pr)
    fav, dog = (pr["home"], pr["away"]) if mk["fav_home"] else (pr["away"], pr["home"])
    c1, c2 = st.columns(2)
    t = pd.DataFrame([{"Total": f"{k:g}", "Over": p, "Under": 1 - p} for k, p in mk["alt_tot"].items() if 0 < k])
    s = pd.DataFrame([{"Spread": f"{fav} -{k:g} / {dog} +{k:g}", f"{fav} covers": p, f"{dog} covers": 1 - p}
                      for k, p in mk["alt_spr"].items()])
    for col, df in ((c1, t), (c2, s)):
        pc = list(df.columns[1:])
        if odds_mode():
            df[pc] = df[pc].map(american)
            cfg = {}
        else:
            df[pc] = (df[pc] * 100).round()
            cfg = {c: st.column_config.ProgressColumn(c, format="%d%%", min_value=0, max_value=100) for c in pc}
        col.dataframe(df, hide_index=True, width="stretch", column_config=cfg)


# ---------------------------------------------------------------- sidebar pickers

def _season_dates() -> list[str]:
    """Upcoming game dates, then the latest season's dates (most recent first) so the app has
    something to show off season. Past dates are projected as of that morning."""
    s = schedule()
    today = str(dt.date.today())
    up = sorted(s[(~s.final) & (s.date >= today)].date.unique())
    past = sorted(s[(s.season == s.season.max()) & (s.date < today)].date.unique(), reverse=True)
    return up + [d for d in past if d not in up]


def _fmt_day(d: str) -> str:
    s = schedule()
    done = bool(s[s.date == d].final.all())
    return f"{pd.Timestamp(d):%a %b %d, %Y}".replace(" 0", " ") + (" · final" if done else "")


def pick_day() -> str:
    days = _season_dates()
    if not days:
        st.warning("No schedule data yet. Run `python pipeline/run_all.py` or wait for the data release.")
        st.stop()
    return st.sidebar.selectbox("Date", days, format_func=_fmt_day, key="day")


CUSTOM = "custom"


def pick_game(day: str):
    """Returns (game_id or None, home, away, playoff, schedule row or None)."""
    g = schedule()
    g = g[g.date == day]
    label = {r.game_id: f"{r.away_team_id} @ {r.home_team_id}" for r in g.itertuples()}
    label[CUSTOM] = "Custom matchup…"
    gid = st.sidebar.selectbox("Game", list(label), format_func=label.get, key=f"game_{day}")
    if gid == CUSTOM:
        teams = list(L.TEAMS)
        away = st.sidebar.selectbox("Away", teams, index=0, format_func=L.team_name, key="c_away")
        home = st.sidebar.selectbox("Home", [t for t in teams if t != away], format_func=L.team_name, key="c_home")
        playoff = st.sidebar.toggle("Playoff game", value=False, key="c_po")
        return None, home, away, playoff, None
    r = g[g.game_id == gid].iloc[0]
    return gid, r.home_team_id, r.away_team_id, r.competition_type == "post", r


def no_fit(day: str) -> bool:
    try:
        fitted(day)
        return False
    except ValueError as e:
        st.info(f"Can't project {day}: {e}.")
        return True


# ---------------------------------------------------------------- Slate

def page_slate():
    day = pick_day()
    odds_toggle()
    games = schedule()
    games = games[games.date == day]
    ui.header(f"Slate · {pd.Timestamp(day):%A, %B %d}".replace(" 0", " "), kicker="Today",
              sub=f"{len(games)} game{'s' * (len(games) != 1)} · every dressed player, simulated {N_SIMS:,} times",
              meta=fresh())
    if games.empty or no_fit(day):
        st.info("No games on this date.")
        return
    prs, cards = [], []
    for r in games.itertuples():
        pr, h, a = project(day, r.game_id, r.home_team_id, r.away_team_id, r.competition_type == "post")
        prs.append(pr)
        title = f"{r.away_team_id} @ {r.home_team_id} · {ui.et(r.start, '%I:%M %p ET').lstrip('0')}"
        if r.final:
            title += f" · final {int(r.away_score)}-{int(r.home_score)}"
        src = {h.source, a.source}
        title += f" · lineups: {', '.join(sorted(src))}"
        cards.append(board_html(pr, small=True, title=title))
    for i in range(0, len(cards), 2):
        cols = st.columns(2)
        for c, h_ in zip(cols, cards[i:i + 2]):
            with c:
                st.html(ui.CSS + BOARD_CSS + h_)
    p = pd.concat([x["players"] for x in prs], ignore_index=True)
    tab_p, tab_s = st.tabs(["Players", "Goalies & faceoffs"])
    with tab_p:
        c1, c2, c3 = st.columns([2, 1.6, 1.2])
        teams = c1.multiselect("Teams", sorted(p.Team.unique()), placeholder="All teams", key="sl_teams")
        pos = c2.multiselect("Position", [x for x in POS_ORDER if x != "G"], placeholder="All", key="sl_pos")
        search = c3.text_input("Find player", placeholder="Name", key="sl_find")
        view = view_picker("slate_view")
        t = player_table(p)
        t = t[t.Team.isin(teams)] if teams else t
        t = t[t.Pos.isin(pos)] if pos else t
        if search:
            t = t[t.Player.str.contains(search, case=False, na=False)]
        sortable = [c for c in VIEWS[view] if c in t]
        sort = st.selectbox("Sort by", sortable, key=f"sl_sort_{view}", width=200)
        t = t.sort_values(sort, ascending=False)
        show(t, view, height=min(760, ui.fit_height(len(t))))
        st.caption(f"{len(t)} players · probabilities are for the over; switch the sidebar to Fair odds for no-vig prices.")
        st.download_button("Download all columns (CSV)", t.to_csv(index=False), f"pll_projections_{day}.csv", "text/csv")
    with tab_s:
        specialists(p)


def specialists(p: pd.DataFrame):
    """Goalie saves and faceoff wins: mean, balanced line, fair over / under."""
    rows = []
    for r in p.itertuples():
        for s in ("saves", "faceoffs_won"):
            lad = getattr(r, f"{s}_lad", None)
            mean = getattr(r, s, np.nan)
            if not isinstance(lad, list) or not np.isfinite(mean) or mean < (1 if s == "faceoffs_won" else 0):
                continue
            if s == "faceoffs_won" and r.Pos != "FO" and mean < 3:
                continue
            line = PR.balanced_line(lad)
            po = PR.p_over(lad, line)
            rows.append({"Team": r.Team, "Player": r.Player, "Pos": r.Pos, "Stat": LONG[s], "Proj": mean,
                         "FO%": getattr(r, "fo_pct", np.nan) if s == "faceoffs_won" else np.nan,
                         "Line": line, "Over": po, "Under": None if po is None else 1 - po})
    if not rows:
        st.info("No goalies or faceoff specialists projected.")
        return
    t = pd.DataFrame(rows).sort_values(["Stat", "Team"], ascending=[False, True])
    if odds_mode():
        t["Over"], t["Under"] = t.Over.map(american), t.Under.map(american)
        pc = {}
    else:
        t["Over"], t["Under"] = (t.Over * 100).round(), (t.Under * 100).round()
        pc = {c: st.column_config.ProgressColumn(c, format="%d%%", min_value=0, max_value=100) for c in ("Over", "Under")}
    t["FO%"] = [f"{x:.1%}" if pd.notna(x) else "" for x in t["FO%"]]
    st.dataframe(t, hide_index=True, width="stretch", height=ui.fit_height(len(t)), column_config={
        "Proj": st.column_config.NumberColumn(format="%.1f"), "Line": st.column_config.NumberColumn(format="%.1f"),
        "FO%": st.column_config.TextColumn("FO%", help="Projected win rate against tonight's opposing specialist"),
        **pc})
    st.caption("Line = the half-point line closest to 50/50. Faceoff wins follow each simulated game's draw count.")


# ---------------------------------------------------------------- Game

def team_panel(team: str, lu: L.Lineup, p: pd.DataFrame, nm: dict, score: float):
    tp = p[p.Team == team]
    st.markdown(f"#### {esc(L.team_name(team))}")
    pills = ui.pill(f"Lineup: {lu.source}", "green" if lu.source != "last game" else "grey")
    g = tp[tp.Pos == "G"]
    if len(g):
        pills += ui.pill(f"G {g.Player.iloc[0]}")
    if lu.off != 1 or lu.dfn != 1:
        pills += ui.pill(f"Levers off ×{lu.off:.2f} / def ×{lu.dfn:.2f}", "amber")
    st.markdown(pills, unsafe_allow_html=True)
    if lu.removed:
        st.caption("Left out (current roster): " + ", ".join(f"{nm.get(k, k)} ({v})" for k, v in lu.removed.items()))
    a, b, c, d = st.columns(4)
    a.metric("Score", f"{score:.1f}", help="Projected score (2-point goals count 2)")
    b.metric("Shots", f"{tp.shots.sum():.1f}")
    c.metric("Ground balls", f"{tp.ground_balls.sum():.1f}")
    fo = tp[tp.Pos == "FO"]
    d.metric("FO%", f"{fo.fo_pct.iloc[0]:.0%}" if len(fo) and "fo_pct" in fo and pd.notna(fo.fo_pct.iloc[0]) else "—")


def actual_box(game_id: str) -> pd.DataFrame:
    _, _, P = _data(_mtime())
    return P[P.game_id == game_id]


def page_game():
    day = pick_day()
    if no_fit(day):
        return
    gid, home, away, playoff, row = pick_game(day)
    odds_toggle()
    pr, hl, al = project(day, gid, home, away, playoff)
    p = pr["players"]
    m, _ = fitted(day)
    nm = L.names(m)
    sub = ui.et(row.start) if row is not None else f"Custom matchup on {day}"
    if row is not None and row.final:
        sub += f" · Final: {away} {int(row.away_score)} – {home} {int(row.home_score)}"
    if playoff:
        sub += " · playoffs"
    ui.header(f"{L.team_name(away)} @ {L.team_name(home)}", kicker="Game", sub=esc(sub), meta=fresh())
    st.html(ui.CSS + BOARD_CSS + board_html(pr))
    with st.expander("Alternate totals and spreads"):
        alt_lines(pr)
    left, right = st.columns(2, gap="large")
    with left:
        team_panel(away, al, p, nm, pr['mu_a'])
    with right:
        team_panel(home, hl, p, nm, pr['mu_h'])
    st.divider()
    c1, c2 = st.columns([1, 3])
    team = c1.segmented_control("Team", [away, home], default=away, key=f"gv_{gid}_{home}_{away}") or away
    with c2:
        view = view_picker("game_view")
    t = player_table(p[p.Team == team])
    tabs = st.tabs(["Players", "Goalies & faceoffs", "Chart", "Projected vs actual", "BOSS export"])
    with tabs[0]:
        show(t, view, height=ui.fit_height(len(t)))
        st.caption("Attack, midfield, faceoff, short-stick D-mid, LSM, defence. Change who dresses on Lineups.")
    with tabs[1]:
        specialists(p)
    with tabs[2]:
        stat = st.segmented_control("Stat", ["points", "goals", "assists", "shots", "shots_on_goal", "ground_balls",
                                             "caused_turnovers"], format_func=lambda s: SHORT[s], default="points",
                                    key="g_stat") or "points"
        ch = p[p.Pos != "G"][["Team", "Player", "Pos", stat]].rename(columns={stat: "val"}).nlargest(20, "val")
        bar = alt.Chart(ch).mark_bar(cornerRadiusEnd=3, height=14).encode(
            y=alt.Y("Player:N", sort="-x", title=None, axis=alt.Axis(labelLimit=200)),
            x=alt.X("val:Q", title=f"Projected {LONG[stat].lower()}"),
            color=alt.Color("Team:N", scale=alt.Scale(domain=[away, home], range=[ACT, PROJ]),
                            legend=alt.Legend(orient="top", title=None)),
            tooltip=["Player", "Team", "Pos", alt.Tooltip("val:Q", title=SHORT[stat], format=".2f")])
        text = bar.mark_text(align="left", dx=4, fontSize=11).encode(text=alt.Text("val:Q", format=".2f"),
                                                                    color=alt.value(MUTED))
        st.altair_chart((bar + text).properties(height=20 * len(ch) + 50), width="stretch")
        st.caption("Top 20 in the game, both teams.")
    with tabs[3]:
        box = actual_box(gid) if gid and row is not None and row.final else pd.DataFrame()
        if box.empty:
            st.info("Shown once the game is final.")
        else:
            stats = [s for s in ("points", "goals", "assists", "shots", "ground_balls", "saves", "faceoffs_won") if s in p]
            a_ = box.set_index(box.player_id.astype(str))
            cmp = p[["Team", "Pos", "Player", "player_id"] + stats].copy()
            for s in stats:
                cmp[f"{SHORT[s]} act"] = cmp.player_id.map(pd.to_numeric(a_[s], errors="coerce"))
            cmp = cmp.rename(columns={s: f"{SHORT[s]} proj" for s in stats}).drop(columns="player_id")
            cols = ["Team", "Pos", "Player"] + [f"{SHORT[s]} {k}" for s in stats for k in ("proj", "act")]
            st.dataframe(cmp[cols], hide_index=True, width="stretch", height=ui.fit_height(len(cmp)),
                         column_config={c: st.column_config.NumberColumn(format="%.1f" if c.endswith("proj") else "%d")
                                        for c in cols[3:]})
            st.caption("Projection made with games before this date and the lineup shown above.")
    with tabs[4]:
        st.markdown("One JSON per game for the BOSS Tool: every player prop with its balanced line, X+ ladder and "
                    "`ge_probs`, plus moneyline, spread and total, priced off this simulation (4.5% hold).")
        st.download_button("Download BOSS file", pr["boss"], pr["boss_name"], "application/json", type="primary")


# ---------------------------------------------------------------- Props

def page_props():
    day = pick_day()
    odds_toggle()
    ui.header(f"Props · {pd.Timestamp(day):%A, %B %d}".replace(" 0", " "), kicker="Today",
              sub="Every player on the date for one stat: balanced line, fair over / under and the X+ ladder",
              meta=fresh())
    games = schedule()
    games = games[games.date == day]
    if games.empty or no_fit(day):
        st.info("No games on this date.")
        return
    p = pd.concat([project(day, r.game_id, r.home_team_id, r.away_team_id, r.competition_type == "post")[0]["players"]
                   for r in games.itertuples()], ignore_index=True)
    c1, c2 = st.columns([3, 2])
    stat = c1.segmented_control("Stat", list(LONG), format_func=lambda s: SHORT[s], default="points", key="pp_stat") or "points"
    teams = c2.multiselect("Teams", sorted(p.Team.unique()), placeholder="All teams", key="pp_teams")
    q = p[p[stat].notna()] if stat in p else p.iloc[0:0]
    q = q[q.Team.isin(teams)] if teams else q
    q = q[q[stat] >= (0.05 if stat not in ("saves", "faceoffs_won") else 1)].sort_values(stat, ascending=False)
    if q.empty:
        st.info("Nobody projected for this stat.")
        return
    kmax = min(8, max(len(x) for x in q[f"{stat}_lad"]))
    rows = []
    for r in q.itertuples():
        lad = getattr(r, f"{stat}_lad")
        line = PR.balanced_line(lad)
        po = PR.p_over(lad, line) or 0.0
        d = {"Team": r.Team, "Pos": r.Pos, "Player": r.Player, "Proj": getattr(r, stat), "Line": line,
             "Over": po, "Under": 1 - po}
        d |= {f"{k}+": ge(lad, k) for k in range(1, kmax + 1)}
        rows.append(d)
    t = pd.DataFrame(rows)
    pc = ["Over", "Under"] + [f"{k}+" for k in range(1, kmax + 1)]
    if odds_mode():
        t[pc] = t[pc].map(american)
        cfg = {}
    else:
        t[pc] = (t[pc] * 100).round()
        cfg = {c: st.column_config.ProgressColumn(c, format="%d%%", min_value=0, max_value=100, width=70) for c in pc}
    cfg |= {"Proj": st.column_config.NumberColumn(format="%.2f"), "Line": st.column_config.NumberColumn(format="%.1f"),
            "Player": st.column_config.TextColumn(pinned=True, width=160)}
    st.dataframe(t, hide_index=True, width="stretch", height=min(800, ui.fit_height(len(t))), column_config=cfg)
    st.caption("Line = the half-point line closest to 50/50 · k+ = probability of k or more · all prices no-vig.")
    st.download_button("Download CSV", t.to_csv(index=False), f"pll_{stat}_{day}.csv", "text/csv")


# ---------------------------------------------------------------- Lineups

def _pkeys(prefix: str) -> list[str]:
    return [k for k in st.session_state if str(k).startswith(prefix)]


def lineup_editor(day: str, gid, team: str, lu: L.Lineup, tbl: pd.DataFrame):
    key = f"lu_{gid or 'custom-' + day}_{team}"
    st.markdown(f"#### {esc(L.team_name(team))}")
    st.markdown(ui.pill(f"Now: {lu.source}", "green" if lu.source == "override" else "grey"), unsafe_allow_html=True)
    if lu.removed:
        st.caption("Removed from the last game's lineup (current roster): "
                   + ", ".join(f"{tbl.name.get(k, k)} ({v})" for k, v in lu.removed.items()))
    # options: this team's current roster and recent players first, then everyone else
    own = tbl[(tbl.current_team == team) | (tbl.index.isin(lu.players))]
    rest = tbl[~tbl.index.isin(own.index)].sort_values("name")
    opts = list(own.sort_values(["pos", "name"]).index) + list(rest.index)

    def fmt(i):
        r = tbl.loc[i]
        inj = f" · {r.injury}" if r.injury and r.injury != "H" else ""
        return f"{r['name']} · {r.pos} · {r.current_team}{inj}"
    chosen = st.multiselect("Dressed players", opts, default=[p for p in lu.players if p in tbl.index],
                            format_func=fmt, key=f"{key}_players",
                            help="PLL teams dress 19: usually 2 goalies, 1-2 faceoff, then A / M / SSDM / LSM / D.")
    gks = [p for p in chosen if tbl.pos.get(p) == "G"]
    g_default = lu.goalie if lu.goalie in gks else None
    goalie = st.selectbox("Starting goalie", [None] + gks, index=([None] + gks).index(g_default),
                          format_func=lambda i: "Model picks (most recent starter)" if i is None else tbl.name.get(i, i),
                          key=f"{key}_goalie")
    c1, c2 = st.columns(2)
    off = c1.slider("Offence lever", 0.80, 1.20, float(lu.off), 0.01, key=f"{key}_off",
                    help="Multiplies this team's projected scores (1.00 = model). Use for news the data can't see.")
    dfn = c2.slider("Defence lever", 0.80, 1.20, float(lu.dfn), 0.01, key=f"{key}_def",
                    help="Multiplies the opponent's projected scores (below 1.00 = tougher defence).")
    n = len(chosen)
    if n and (n < 17 or n > 21):
        st.warning(f"{n} players dressed; PLL game-day rosters are 19.")
    b1, b2 = st.columns(2)
    if b1.button("Save lineup", key=f"{key}_save", type="primary", width="stretch"):
        L.save_lineup(gid, day, L.Lineup(team, chosen, goalie, {}, off, dfn, source="override"))
        st.toast(f"Saved {team} lineup")
        st.rerun()
    if b2.button("Reset to default", key=f"{key}_reset", width="stretch", disabled=lu.source != "override"):
        L.clear_lineup(gid, day, team)
        for k in _pkeys(key):
            del st.session_state[k]
        st.toast(f"{team} back to the default lineup")
        st.rerun()


def page_lineups():
    day = pick_day()
    if no_fit(day):
        return
    gid, home, away, playoff, row = pick_game(day)
    ui.header(f"Lineups · {away} @ {home}", kicker="Today",
              sub="Who dresses, the starting goalie and manual levers. Saved lineups drive every page and the BOSS file.",
              meta=ui.pill("Saved to: " + ("shared gist" if store.backend() == "gist" else "this machine"), "grey"))
    if store.on_cloud() and store.backend() != "gist":
        st.warning("Saved lineups on Streamlit Cloud need the `gist_id` and `github_token` secrets, "
                   "otherwise they are lost when the app restarts.")
    hl, al = lineups(day, gid, home, away)
    tbl = players(day).drop_duplicates("player_id").set_index("player_id")
    left, right = st.columns(2, gap="large")
    with left:
        lineup_editor(day, gid, away, al, tbl)
    with right:
        lineup_editor(day, gid, home, hl, tbl)
    st.caption("Default lineup: the PLL gameday roster when published (usually the day before), else the team's "
               "last game minus players listed Out / IR on the current roster. Players with no PLL games get "
               "the debut projection for their roster position.")


# ---------------------------------------------------------------- History

def page_history():
    ui.header("History", kicker="Research", sub="Pre-game projections saved by the refresh workflow, graded against results",
              meta=fresh())
    try:
        g, p = history.graded()
    except Exception as e:     # noqa: BLE001 - missing/partial history must not break the page
        g, p = pd.DataFrame(), pd.DataFrame()
        st.caption(f"History unavailable: {e}")
    if g.empty:
        st.info("No graded games yet. The refresh workflow saves projections for every game in the coming week; "
                "they appear here once those games are final. The walk-forward backtest is on How it works.")
        return
    seasons = sorted(pd.to_datetime(g.date).dt.year.unique(), reverse=True)
    season = st.segmented_control("Season", seasons, default=seasons[0], key="h_season") or seasons[0]
    g = g[pd.to_datetime(g.date).dt.year == season]
    p = p[p.game_id.isin(g.game_id)]
    a, b, c, d = st.columns(4)
    a.metric("Games graded", len(g))
    b.metric("Winner picked", f"{((g.p_home > .5) == (g.home_win == 1)).mean():.0%}")
    c.metric("Win Brier", f"{((g.p_home - g.home_win) ** 2).mean():.3f}", help="Lower is better; a coin flip scores 0.250")
    d.metric("Total MAE", f"{(g.proj_total - g.total).abs().mean():.2f}")
    t1, t2, t3 = st.tabs(["Games", "Player props", "Calibration"])
    with t1:
        st.dataframe(pd.DataFrame({
            "Date": g.date, "Game": g.away + " @ " + g.home,
            "Proj": g.proj_away.round(1).astype(str) + " – " + g.proj_home.round(1).astype(str),
            "Final": g.away_score.astype(int).astype(str) + " – " + g.home_score.astype(int).astype(str),
            "Home win %": (g.p_home * 100).round(), "Proj total": g.proj_total, "Total": g.total,
            "Lineups": g.home_source}).sort_values("Date", ascending=False), hide_index=True, width="stretch",
            column_config={"Home win %": st.column_config.ProgressColumn(format="%d%%", min_value=0, max_value=100),
                           "Proj total": st.column_config.NumberColumn(format="%.1f")})
    with t2:
        if p.empty:
            st.info("No player results yet.")
        else:
            s = p.groupby("stat").apply(lambda x: pd.Series({
                "Rows": len(x), "MAE": (x["mean"] - x.actual).abs().mean(), "Bias": (x["mean"] - x.actual).mean(),
                "Over hit": x.over.mean(), "Model over": x.p_over.mean()}), include_groups=False).reset_index()
            s["stat"] = s.stat.map(LONG)
            st.dataframe(s, hide_index=True, width="stretch", column_config={
                c: st.column_config.NumberColumn(format="%.3f") for c in ("MAE", "Bias", "Over hit", "Model over")})
            st.caption("Bias = projected − actual. Over hit vs Model over: how often the balanced line went over, "
                       "against how often the model said it would.")
    with t3:
        if p.empty:
            st.info("No player results yet.")
        else:
            q = p.dropna(subset=["p_over"]).copy()
            q["bin"] = (q.p_over * 10).clip(0, 9.99).astype(int) / 10 + 0.05
            c = q.groupby("bin").agg(pred=("p_over", "mean"), hit=("over", "mean"), n=("over", "size")).reset_index()
            line = alt.Chart(pd.DataFrame({"x": [0, 1]})).mark_line(color=MUTED, strokeDash=[4, 4]).encode(x="x:Q", y="x:Q")
            pts = alt.Chart(c).mark_circle(color=PROJ).encode(
                x=alt.X("pred:Q", title="Model probability of the over", scale=alt.Scale(domain=[0, 1])),
                y=alt.Y("hit:Q", title="Observed rate", scale=alt.Scale(domain=[0, 1])),
                size=alt.Size("n:Q", legend=None), tooltip=["pred", "hit", "n"])
            st.altair_chart((line + pts).properties(height=380), width="stretch")
            st.caption("Points on the dashed line = probabilities mean what they say.")


# ---------------------------------------------------------------- How it works

def page_model():
    ui.header("How it works", kicker="Research", sub="What the model does, and how it scored on six seasons of games it hadn't seen")
    st.markdown("""
**Game.** The margin is a home edge plus a ridge on each team's recent shot share. The total is the league's
rolling scoring level adjusted by both teams' recent offence and defence, blended 75/25 with the sum of the
dressed players' projections. Playoff games run slightly lower (shrunk toward 1 with a 40-game prior).
Team scores are drawn from a correlated simulation; ties go to overtime.

**Players.** Each stat is a recency-weighted average shrunk toward the player's position average by how much
he has played (empirical Bayes — sample size is the only shrinkage), then adjusted for what the opponent
allows at his position and for the game's scoring context. A few targeted terms: a decline after age 30,
recent shot volume for shots and shots on goal, and a fitted debut projection for players with no PLL games.
Players' stats are simulated inside each game simulation, so player totals add up to the team's score.

**Specialists.** Saves combine the goalie's save rate with the opponent's projected shots on goal. Faceoff
wins = the game's draw count (which follows the simulated score) × the specialist's share × his log5 win rate
against the opponent's dressed specialist.

**Your inputs.** Lineups (who dresses, the starting goalie) and offence / defence levers on Lineups feed
straight into every page and the BOSS export. No odds are used anywhere in the model.
""")
    if BACKTEST.exists():
        b = pd.read_csv(BACKTEST)
        st.markdown("#### Walk-forward backtest, 2020–2026")
        st.caption("Every game projected with only the games before it. Baseline = league / position averages "
                   "(game) or the player's own season-to-date average (players).")
        g = b[b.stat == "game"][["metric", "model", "baseline"]]
        st.dataframe(g, hide_index=True, width="stretch",
                     column_config={c: st.column_config.NumberColumn(format="%.3f") for c in ("model", "baseline")})
        pm = b[(b.stat != "game") & b.metric.isin(["MAE", "main-line Brier"])]
        pm = pm.pivot(index="stat", columns="metric", values=["model", "baseline"])
        pm.columns = [f"{m} ({w})" for w, m in pm.columns]
        pm.index = pm.index.map(lambda s: LONG.get(s, s))
        st.dataframe(pm.reset_index().rename(columns={"stat": "Stat"}), hide_index=True, width="stretch",
                     column_config={c: st.column_config.NumberColumn(format="%.3f") for c in pm.columns})
        st.caption("Full write-up: research/RESULTS.md, research/CALIBRATION.md and research/SEGMENTS.md in the repo.")


# ---------------------------------------------------------------- navigation

_start = os.environ.get("APP_PAGE", "slate")   # headless tests pick the page to open
SECTIONS = {
    "Today": [("slate", page_slate, "Slate", ":material/calendar_today:"),
              ("game", page_game, "Game", ":material/sports:"),
              ("props", page_props, "Props", ":material/format_list_numbered:"),
              ("lineups", page_lineups, "Lineups", ":material/groups:")],
    "Research": [("history", page_history, "History", ":material/history:"),
                 ("model", page_model, "How it works", ":material/info:")],
}
PAGES = {k: st.Page(f, title=t, icon=ic, url_path=k, default=_start == k)
         for items in SECTIONS.values() for k, f, t, ic in items}
st.navigation({sec: [PAGES[k] for k, *_ in items] for sec, items in SECTIONS.items()}, expanded=True).run()
