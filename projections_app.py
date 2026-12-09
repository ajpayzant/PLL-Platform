"""PLL projections: Slate · Game · Props · Lineups · Trends · Season & playoffs · History · How it works.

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

import numpy as np
import pandas as pd
import streamlit as st

from pll import boss, cloud, fits, history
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
    """Pull the newest data release (no-op with PLL_DATA_SYNC=0 or offline). Parquet only: this app
    never reads the DuckDB warehouse, so it skips building it."""
    return cloud.ensure_data(duckdb=False)


if _sync():
    st.cache_resource.clear()
    st.cache_data.clear()
if not (M.DATA / "game_manifest_all.parquet").exists():
    _sync.clear()
    st.warning("No PLL data yet. The app downloads it from this repo's `data` release, which the "
               "**Refresh PLL data** workflow publishes; reload in a minute, or build locally with "
               "`python pipeline/run_all.py`.")
    st.stop()


# ---------------------------------------------------------------- data + model
#
# Speed: fitting the model takes a few seconds (more on Streamlit Cloud), so the refresh workflow saves
# a fit for every upcoming game date in the data release (pll/fits.py) and the app loads it in
# milliseconds. A projection is ~0.3 s; each (game, lineup) result is cached as a compact summary, and
# the BOSS file is only built when it is downloaded.

def _mtime() -> float:
    f = M.DATA / "player_game_stats_all.parquet"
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


@st.cache_resource(max_entries=8, show_spinner="Loading the model for this date...")
def _fitted(date: str, mtime: float):
    """The model fitted on games before `date` (saved fit if the workflow made one). project() mutates
    the model, so callers hold the lock."""
    return fits.get(date, _data(mtime), N_SIMS), threading.Lock()


def fitted(date: str):
    return _fitted(date, _mtime())


@st.cache_resource(max_entries=4, show_spinner=False)
def _players(date: str, mtime: float) -> pd.DataFrame:
    m, _ = fitted(date)
    t = L.player_table(m).drop_duplicates("player_id").set_index("player_id")
    t["injury"] = t.injury.replace("H", "")
    return t


def players(date: str) -> pd.DataFrame:
    """Everyone pickable for a lineup, indexed by player_id: name, pos, team, current_team, injury."""
    return _players(date, _mtime())


def names(date: str) -> dict:
    return players(date)["name"].to_dict()


def lineups(date: str, game_id, home: str, away: str) -> tuple[L.Lineup, L.Lineup]:
    m, _ = fitted(date)
    return L.lineup(m, game_id, home, date), L.lineup(m, game_id, away, date)


def _lu_key(lu: L.Lineup) -> str:
    return json.dumps([lu.team_id, lu.players, lu.goalie, lu.positions, lu.off, lu.dfn, lu.source,
                       sorted(lu.adj.items())])


def _lu_from_key(k: str) -> L.Lineup:
    t, pl, g, pos, off, dfn, src, adj = json.loads(k)
    return L.Lineup(t, pl, g, pos, off, dfn, source=src, adj=dict(adj))


def _simulate(date: str, home_key: str, away_key: str, playoff: bool, n_sims: int):
    m, lock = fitted(date)
    with lock:
        return L.project(m, _lu_from_key(home_key), _lu_from_key(away_key), date, playoff=playoff, n_sims=n_sims)


@st.cache_data(max_entries=64, show_spinner="Simulating the game...")
def _project(date: str, home_key: str, away_key: str, playoff: bool, n_sims: int, mtime: float) -> dict:
    """Projection summary for one (game, lineups): player means and P(X >= k) ladders, and the score
    sims as int16. Raw player simulations (~25 MB a game) are not kept."""
    gp = _simulate(date, home_key, away_key, playoff, n_sims)
    nm = names(date)
    rows = []
    for p in gp.players:
        r = {"player_id": p.player_id, "Player": nm.get(p.player_id, p.name), "Team": p.team_id, "Pos": p.pos}
        for s, d in p.dist.items():
            r[s] = float(p.mean[s])
            r[f"{s}_lad"] = PR.ladder(d, PR.ladder_len(d))
        if "p" in p.extra:
            r["fo_pct"] = float(p.extra["p"])
        rows.append(r)
    return {"home": gp.home, "away": gp.away, "date": gp.date, "mu_h": gp.home_scores, "mu_a": gp.away_scores,
            "sh": np.asarray(gp.sims_home, dtype=np.int16), "sa": np.asarray(gp.sims_away, dtype=np.int16),
            "players": pd.DataFrame(rows), "detail": gp.detail, "n_sims": n_sims}


@st.cache_data(max_entries=8, show_spinner="Pricing every prop for the BOSS file...")
def _boss(date: str, home_key: str, away_key: str, playoff: bool, game_id, mtime: float) -> tuple[str, str]:
    gp = _simulate(date, home_key, away_key, playoff, N_SIMS)
    return boss.to_json(gp, names=names(date), game_meta={"game_id": game_id, "playoff": playoff}), boss.filename(gp)


def project(date: str, game_id, home: str, away: str, playoff: bool,
            n_sims: int | None = None) -> tuple[dict, L.Lineup, L.Lineup]:
    h, a = lineups(date, game_id, home, away)
    return _project(date, _lu_key(h), _lu_key(a), playoff, n_sims or N_SIMS, _mtime()), h, a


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
    tab_p, tab_s = st.tabs(["Players", "Goalies & faceoffs"], key="slate_tab", on_change="rerun")
    with tab_p:
        if tab_p.open:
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
        if tab_s.open:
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
    nm = names(day)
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
    tabs = st.tabs(["Players", "Goalies & faceoffs", "Chart", "Projected vs actual", "BOSS export"],
                   key="game_tab", on_change="rerun")   # lazy: only the open tab runs
    with tabs[0]:
        if tabs[0].open:
            show(t, view, height=ui.fit_height(len(t)))
            st.caption("Attack, midfield, faceoff, short-stick D-mid, LSM, defence. Change who dresses on Lineups.")
    with tabs[1]:
        if tabs[1].open:
            specialists(p)
    with tabs[2]:
        if tabs[2].open:
            stat = st.segmented_control("Stat", ["points", "goals", "assists", "shots", "shots_on_goal", "ground_balls",
                                                 "caused_turnovers"], format_func=lambda s: SHORT[s], default="points",
                                        key="g_stat") or "points"
            ch = p[p.Pos != "G"][["Team", "Player", "Pos", stat]].rename(columns={stat: "val"}).nlargest(20, "val")
            import altair as alt   # only when the chart is drawn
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
        if tabs[3].open:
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
        if tabs[4].open:
            st.markdown("One JSON per game for the BOSS Tool: every player prop with its balanced line, X+ ladder and "
                        "`ge_probs`, plus moneyline, spread and total, priced off this simulation (4.5% hold). "
                        "It uses the saved lineups and adjustments shown on this page.")
            if st.button("Prepare BOSS file", key=f"boss_{gid}_{home}_{away}"):
                st.session_state[f"boss_ready_{gid}_{home}_{away}"] = True
            if st.session_state.get(f"boss_ready_{gid}_{home}_{away}"):
                js, fn = _boss(day, _lu_key(hl), _lu_key(al), playoff, gid, _mtime())
                st.download_button("Download BOSS file", js, fn, "application/json", type="primary")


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
#
# Built for setting a game quickly: a matchup card on top shows the effect of every change against the
# default lineup; each team has three tabs (Lineup, Ratings & goalie, Changes). The lineup table is one
# editable grid inside a form, so nothing reruns until Save. A player's Rating scales his projection
# (teammates absorb the share, the team total is unchanged); the team's offence / defence ratings move the
# projected scores themselves.

ROLE_STAT = {"G": ("saves", "SV"), "FO": ("faceoffs_won", "FOW"), "SSDM": ("ground_balls", "GB"),
             "LSM": ("ground_balls", "GB"), "D": ("ground_balls", "GB")}
LINEUP_SIMS = 4000          # editing preview; Game / Slate / BOSS use the full count
POS_LABEL = {"A": "Attack", "M": "Midfield", "FO": "Faceoff", "SSDM": "SSDM", "LSM": "LSM", "D": "Defense",
             "G": "Goalie"}
RATINGS = {"Model": 100, "Featured (120%)": 120, "Hot (110%)": 110, "Limited (90%)": 90, "Out of form (80%)": 80,
           "Spot role (60%)": 60}
RATING_OF = {v: k for k, v in RATINGS.items()}
TEAM_RATINGS = {"Much weaker": 0.90, "Weaker": 0.95, "Model": 1.00, "Stronger": 1.05, "Much stronger": 1.10}

LINEUP_CSS = """<style>
.mu{display:grid;grid-template-columns:1fr auto 1fr;align-items:center;gap:18px;border:1px solid var(--line);
    border-radius:14px;padding:16px 22px;background:var(--card);margin:2px 0 14px}
.mu .side{display:flex;flex-direction:column;gap:2px}
.mu .side.r{text-align:right;align-items:flex-end}
.mu .nm{font-size:1.15rem;font-weight:700;color:var(--ink)}
.mu .src{font-size:.75rem;color:var(--ink2)}
.mu .sc{font-size:2.3rem;font-weight:750;color:var(--ink);font-variant-numeric:tabular-nums;line-height:1.05}
.mu .dl{font-size:.8rem;font-weight:650}
.mu .up{color:var(--green-ink)} .mu .dn{color:#c62828} .mu .eq{color:var(--ink2)}
.mu .mid{text-align:center;min-width:220px}
.mu .wp{display:flex;height:8px;border-radius:4px;overflow:hidden;margin:6px 0 4px}
.mu .wp span{display:block}
.mu .wpl{display:flex;justify-content:space-between;font-size:.78rem;color:var(--ink2)}
.mu .tot{font-size:.8rem;color:var(--ink2);margin-top:4px}
.tm-h{display:flex;align-items:center;justify-content:space-between;margin:4px 0 6px}
.tm-h .n{font-size:1.1rem;font-weight:700;color:var(--ink)}
.shape{display:flex;gap:6px;flex-wrap:wrap;margin:2px 0 8px}
.shape span{font-size:.72rem;border:1px solid var(--line);border-radius:6px;padding:2px 7px;color:var(--ink2);background:var(--surf)}
.shape span b{color:var(--ink)}
.shape span.warn{border-color:var(--amber-line);background:var(--amber-bg);color:var(--amber-ink)}
.chg{display:flex;flex-wrap:wrap;gap:6px;margin:4px 0}
</style>"""


def _pkeys(prefix: str) -> list[str]:
    return [k for k in st.session_state if str(k).startswith(prefix)]


def _lineup_table(lu: L.Lineup, tbl: pd.DataFrame, proj: pd.DataFrame) -> pd.DataFrame:
    pj = proj.set_index("player_id") if len(proj) else pd.DataFrame()
    team_pts = float(pj.points.sum()) if "points" in pj else 0.0
    rows = []
    for pid in lu.players:
        r = tbl.loc[pid] if pid in tbl.index else None
        pos = lu.positions.get(pid) or (r.pos if r is not None else "M")
        role_s, role_lab = ROLE_STAT.get(pos, ("points", "PTS"))
        q = pj.loc[pid] if pid in pj.index else None

        def val(s):
            return float(q[s]) if q is not None and s in q and pd.notna(q[s]) else np.nan
        adj = int(round(lu.adj.get(pid, 1.0) * 100))
        inj = (r.injury if r is not None else "") or ""
        pv = val(role_s)
        rows.append({"Dress": True, "Pos": pos, "Player": r["name"] if r is not None else pid,
                     "Inj": {"O": "Out", "IR": "IR", "D": "Doubtful", "Q": "Quest."}.get(inj, inj),
                     "_proj": pv, "Proj": f"{pv:.2f} {role_lab}" if pd.notna(pv) else ("backup" if pos == "G" else "—"),
                     "PTS": val("points"),
                     "Share": 100 * val("points") / team_pts if team_pts and pos != "G" else np.nan,
                     "Rating": RATING_OF.get(adj, "Custom"), "Custom %": adj, "player_id": pid,
                     "new": r is None or pd.isna(r.get("last_game"))})
    t = pd.DataFrame(rows)
    if t.empty:
        return t
    t["_o"] = t.Pos.map(POS_ORDER).fillna(9)
    return t.sort_values(["_o", "_proj"], ascending=[True, False]).drop(columns=["_o", "_proj"]).reset_index(drop=True)


def _checks(t: pd.DataFrame) -> list[tuple[str, str]]:
    """(kind, message) sanity checks on a dressed list."""
    out = []
    n = len(t)
    pos = t.Pos.value_counts()
    if not 17 <= n <= 21:
        out.append(("amber", f"{n} dressed (PLL game-day rosters are 19)"))
    if pos.get("G", 0) == 0:
        out.append(("amber", "no goalie dressed"))
    if pos.get("FO", 0) == 0:
        out.append(("amber", "no faceoff specialist: draws go to the best available player"))
    hurt = t[t.Inj.isin(["Out", "IR", "Doubtful"])]
    if len(hurt):
        out.append(("amber", "listed Out / IR: " + ", ".join(hurt.Player)))
    return out


def _shape_html(t: pd.DataFrame) -> str:
    counts = t.Pos.value_counts() if len(t) else pd.Series(dtype=int)
    usual = {"A": 3, "M": 5, "FO": 1, "SSDM": 3, "LSM": 2, "D": 3, "G": 1}
    chips = "".join(f"<span class='{'warn' if (p in ('G', 'FO') and counts.get(p, 0) == 0) else ''}'>{p} "
                    f"<b>{counts.get(p, 0)}</b></span>" for p in usual)
    return f"<div class='shape'>{chips}<span>Total <b>{len(t)}</b></span></div>"


def matchup_card(pr: dict, base: dict, hl: L.Lineup, al: L.Lineup) -> str:
    mk, mb = markets(pr), markets(base)
    ph, pa = mk["p_home"], 1 - mk["p_home"]
    changed = base is not pr

    def delta(v, b):
        d = v - b
        if not changed or abs(d) < 0.05:
            return "<span class='dl eq'>model lineup</span>" if not changed else "<span class='dl eq'>no change</span>"
        return f"<span class='dl {'up' if d > 0 else 'dn'}'>{d:+.1f} vs default</span>"

    src = {"override": "Your lineup", "gameday roster": "PLL gameday roster", "last game": "Last game, minus Out / IR"}
    dwp = (ph - mb["p_home"]) * 100
    wtxt = f" · {dwp:+.0f} pts" if changed and abs(dwp) >= 0.5 else ""
    return (f"<div class='mu'><div class='side'><span class='nm'>{esc(L.team_name(pr['away']))}</span>"
            f"<span class='src'>{esc(src.get(al.source, al.source))}</span><span class='sc'>{pr['mu_a']:.1f}</span>"
            f"{delta(pr['mu_a'], base['mu_a'])}</div>"
            f"<div class='mid'><div class='wpl'><span>{pa:.0%}</span><span>win probability{wtxt}</span><span>{ph:.0%}</span></div>"
            f"<div class='wp'><span style='width:{pa:.1%};background:{ACT}'></span>"
            f"<span style='width:{ph:.1%};background:{PROJ}'></span></div>"
            f"<div class='tot'>Total {pr['mu_a'] + pr['mu_h']:.1f} · fair {american(ph)} home</div></div>"
            f"<div class='side r'><span class='nm'>{esc(L.team_name(pr['home']))}</span>"
            f"<span class='src'>{esc(src.get(hl.source, hl.source))}</span><span class='sc'>{pr['mu_h']:.1f}</span>"
            f"{delta(pr['mu_h'], base['mu_h'])}</div></div>")


def _save(key: str, gid, day: str, team: str, lu: L.Lineup, ids: list, goalie, off: float, dfn: float, adj: dict,
          msg: str):
    L.save_lineup(gid, day, L.Lineup(team, ids, goalie, dict(lu.positions), float(off), float(dfn),
                                     source="override", adj=adj))
    for k in _pkeys(key):
        del st.session_state[k]
    st.toast(msg)
    st.rerun()


def lineup_editor(day: str, gid, team: str, lu: L.Lineup, default: L.Lineup, tbl: pd.DataFrame,
                  proj: pd.DataFrame, score: float, base_score: float):
    key = f"lu_{gid or 'custom-' + day}_{team}"
    t = _lineup_table(lu, tbl, proj)
    d = score - base_score
    badge = ui.pill("Saved override", "amber") if lu.source == "override" else ui.pill("Default", "green")
    st.html(ui.CSS + LINEUP_CSS + f"<div class='tm-h'><span class='n'>{esc(L.team_name(team))}</span>"
            f"<span>{badge}<b style='font-size:1.05rem'>{score:.1f}</b> "
            f"<span style='color:var(--ink2);font-size:.8rem'>{'(%+.1f)' % d if abs(d) >= 0.05 else ''}</span></span></div>"
            + _shape_html(t))
    for kind, m_ in _checks(t) if len(t) else []:
        st.markdown(ui.pill("Check", kind) + esc(m_), unsafe_allow_html=True)

    tab_l, tab_r, tab_c = st.tabs(["Lineup", "Ratings & goalie", f"Changes ({_n_changes(lu, default)})"])
    with tab_l:
        with st.form(key=f"{key}_form", border=False):
            edited = st.data_editor(
                t, key=f"{key}_table", hide_index=True, width="stretch", height=ui.fit_height(len(t)),
                disabled=["Pos", "Player", "Inj", "Proj", "PTS", "Share"],
                column_order=["Dress", "Pos", "Player", "Inj", "Proj", "Share", "Rating", "Custom %"],
                column_config={
                    "Dress": st.column_config.CheckboxColumn("✓", width=36, help="Untick to scratch"),
                    "Pos": st.column_config.TextColumn("Pos", width=48),
                    "Player": st.column_config.TextColumn("Player", width=135),
                    "Inj": st.column_config.TextColumn("Inj", width=52, help="Current-roster injury status"),
                    "Proj": st.column_config.TextColumn("Proj", width=78,
                                                        help="Role stat: points (A/M), FOW, GB (D, LSM, SSDM), saves"),
                    "Share": st.column_config.ProgressColumn("Pts share", format="%.0f%%", min_value=0,
                                                             max_value=25, width=82,
                                                             help="Share of the team's projected points"),
                    "Rating": st.column_config.SelectboxColumn(
                        "Rating", options=list(RATINGS) + ["Custom"], width=128, required=True,
                        help="Scale this player's projection. Teammates absorb the difference; the team total "
                             "moves only with the team ratings."),
                    "Custom %": st.column_config.NumberColumn("%", min_value=30, max_value=160, step=5,
                                                              width=52, help="Custom rating, used when Rating is Custom"),
                    "player_id": None, "PTS": None, "new": None})
            cur = set(t.player_id) if len(t) else set()
            own = tbl[(tbl.current_team == team) & ~tbl.index.isin(cur)].sort_values(["pos", "name"])
            rest = tbl[(tbl.current_team != team) & ~tbl.index.isin(cur)].sort_values("name")
            opts = list(own.index) + list(rest.index)
            lab = {i: f"{tbl.at[i, 'name']} · {tbl.at[i, 'pos']} · {tbl.at[i, 'current_team']}"
                   + (f" · {tbl.at[i, 'injury']}" if tbl.at[i, "injury"] else "") for i in opts}
            add = st.multiselect("Add players", opts, format_func=lab.get, key=f"{key}_add",
                                 placeholder=f"Search: {L.team_name(team)} roster first, then the league")
            saved = st.form_submit_button("Save lineup", type="primary", width="stretch")
        b1, b2 = st.columns(2)
        hurt = t[t.Inj.isin(["Out", "IR", "Doubtful"])] if len(t) else t
        scratch = b1.button(f"Scratch injured ({len(hurt)})", key=f"{key}_scr", width="stretch", disabled=hurt.empty)
        reset = b2.button("Reset to default", key=f"{key}_reset", width="stretch", disabled=lu.source != "override")
    if saved:
        keep = edited[edited.Dress] if len(edited) else edited
        ids = list(keep.player_id) + [p for p in add if p not in set(keep.player_id)]
        adj = {}
        for _, r in keep.iterrows():
            pct = RATINGS.get(r.Rating, r["Custom %"] if pd.notna(r["Custom %"]) else 100)
            if pct != 100:
                adj[r.player_id] = float(pct) / 100
        _save(key, gid, day, team, lu, ids, lu.goalie, lu.off, lu.dfn, adj, f"Saved {team} lineup")
    if scratch:
        ids = [p for p in lu.players if p not in set(hurt.player_id)]
        _save(key, gid, day, team, lu, ids, lu.goalie, lu.off, lu.dfn, dict(lu.adj),
              f"Scratched {len(hurt)} injured from {team}")
    if reset:
        L.clear_lineup(gid, day, team)
        for k in _pkeys(key):
            del st.session_state[k]
        st.toast(f"{team} back to the default lineup")
        st.rerun()

    with tab_r:
        with st.form(key=f"{key}_rform", border=False):
            st.markdown("**Team ratings**")
            st.caption("Move the team's projected score directly: offence scales its own score, defence scales "
                       "what it allows. Use them for what the model can't see (weather, travel, motivation, a "
                       "system change).")
            c1, c2 = st.columns(2)
            off = c1.select_slider("Offence", options=[0.85, 0.90, 0.95, 0.97, 1.00, 1.03, 1.05, 1.10, 1.15],
                                   value=min([0.85, 0.90, 0.95, 0.97, 1.00, 1.03, 1.05, 1.10, 1.15],
                                             key=lambda v: abs(v - lu.off)),
                                   format_func=lambda v: "Model" if v == 1 else f"{(v - 1) * 100:+.0f}%",
                                   key=f"{key}_off")
            dfn = c2.select_slider("Defence", options=[1.15, 1.10, 1.05, 1.03, 1.00, 0.97, 0.95, 0.90, 0.85],
                                   value=min([1.15, 1.10, 1.05, 1.03, 1.00, 0.97, 0.95, 0.90, 0.85],
                                             key=lambda v: abs(v - lu.dfn)),
                                   format_func=lambda v: "Model" if v == 1 else f"{(1 - v) * 100:+.0f}%",
                                   key=f"{key}_def",
                                   help="Right = better defence (opponent scores less)")
            raw = score / max(lu.off, 1e-6)
            st.caption(f"Offence {'+' if off >= 1 else ''}{(off - 1) * 100:.0f}% ≈ {(off - 1) * raw:+.1f} goals for "
                       f"{team} · defence {'+' if dfn <= 1 else ''}{(1 - dfn) * 100:.0f}% ≈ "
                       f"{(dfn - 1) * 12:+.1f} goals for the opponent (at a typical 12)")
            st.markdown("**Starting goalie**")
            gks = [p for p in (list(t.player_id) if len(t) else []) if tbl.pos.get(p) == "G"]
            gks += [p for p in tbl[(tbl.current_team == team) & (tbl.pos == "G")].index if p not in gks]
            g_opts = [None] + gks
            pj = proj.set_index("player_id") if len(proj) else pd.DataFrame()

            def glab(i):
                if i is None:
                    return "Model picks (most recent starter)"
                sv = pj.at[i, "saves"] if i in pj.index and "saves" in pj.columns else np.nan
                return f"{tbl.name.get(i, i)}" + (f" · {sv:.1f} proj saves" if pd.notna(sv) else "") + \
                    ("" if i in set(t.player_id) else " · not dressed")
            goalie = st.radio("Goalie", g_opts, index=g_opts.index(lu.goalie) if lu.goalie in g_opts else 0,
                              format_func=glab, key=f"{key}_goalie", label_visibility="collapsed")
            go = st.form_submit_button("Apply ratings & goalie", type="primary", width="stretch")
        if go:
            ids = list(lu.players) + ([goalie] if goalie and goalie not in lu.players else [])
            _save(key, gid, day, team, lu, ids, goalie, off, dfn, dict(lu.adj), f"Updated {team} ratings")

    with tab_c:
        changes = _changes(lu, default, tbl)
        if not changes:
            st.caption("Using the default lineup with no tweaks.")
        else:
            for kind, txt, undo in changes:
                c1, c2 = st.columns([5, 1])
                c1.markdown(ui.pill(kind, "amber" if kind != "Added" else "green") + esc(txt), unsafe_allow_html=True)
                if c2.button("Undo", key=f"{key}_undo_{kind}_{txt}"):
                    ids, goalie, off, dfn, adj = undo(lu)
                    if ids == default.players and goalie is None and off == 1 and dfn == 1 and not adj:
                        L.clear_lineup(gid, day, team)
                        for k in _pkeys(key):
                            del st.session_state[k]
                        st.rerun()
                    _save(key, gid, day, team, lu, ids, goalie, off, dfn, adj, f"Undid: {txt}")
        if lu.removed:
            st.caption("Left out of the last game's lineup automatically: "
                       + ", ".join(f"{tbl.name.get(k, k)} ({v})" for k, v in lu.removed.items()))


def _n_changes(lu: L.Lineup, default: L.Lineup) -> int:
    if lu.source != "override":
        return 0
    n = len(set(lu.players) ^ set(default.players)) + sum(v != 1 for v in lu.adj.values())
    return n + (lu.off != 1) + (lu.dfn != 1) + (lu.goalie is not None)


def _changes(lu: L.Lineup, default: L.Lineup, tbl: pd.DataFrame) -> list:
    """(kind, text, undo(lu) -> (ids, goalie, off, dfn, adj)) for each change from the default."""
    if lu.source != "override":
        return []
    nm = lambda p: tbl.name.get(p, p)   # noqa: E731
    out = []
    for p in [p for p in lu.players if p not in default.players]:
        out.append(("Added", nm(p), lambda l_, p=p: ([x for x in l_.players if x != p], l_.goalie if l_.goalie != p
                                                      else None, l_.off, l_.dfn, {k: v for k, v in l_.adj.items() if k != p})))
    for p in [p for p in default.players if p not in lu.players]:
        out.append(("Scratched", nm(p), lambda l_, p=p: (l_.players + [p], l_.goalie, l_.off, l_.dfn, dict(l_.adj))))
    for p, v in lu.adj.items():
        if v != 1:
            out.append(("Rating", f"{nm(p)} at {v:.0%}",
                        lambda l_, p=p: (l_.players, l_.goalie, l_.off, l_.dfn, {k: x for k, x in l_.adj.items() if k != p})))
    if lu.off != 1:
        out.append(("Offence", f"{(lu.off - 1) * 100:+.0f}%", lambda l_: (l_.players, l_.goalie, 1.0, l_.dfn, dict(l_.adj))))
    if lu.dfn != 1:
        out.append(("Defence", f"{(1 - lu.dfn) * 100:+.0f}%", lambda l_: (l_.players, l_.goalie, l_.off, 1.0, dict(l_.adj))))
    if lu.goalie is not None:
        out.append(("Goalie", nm(lu.goalie), lambda l_: (l_.players, None, l_.off, l_.dfn, dict(l_.adj))))
    return out


def page_lineups():
    day = pick_day()
    if no_fit(day):
        return
    gid, home, away, playoff, row = pick_game(day)
    ui.header(f"Lineups · {away} @ {home}", kicker="Today",
              sub="Who dresses, player ratings, team ratings and the starting goalie. Saved lineups drive every "
                  "page and the BOSS file.",
              meta=ui.pill("Saved to: " + ("shared gist" if store.backend() == "gist" else "this machine"), "grey"))
    if store.on_cloud() and store.backend() != "gist":
        st.warning("Saved lineups on Streamlit Cloud need the `gist_id` and `github_token` secrets, "
                   "otherwise they are lost when the app restarts.")
    m, _ = fitted(day)
    hl, al = lineups(day, gid, home, away)
    hd, ad = L.default_lineup(m, gid, home), L.default_lineup(m, gid, away)
    pr, _, _ = project(day, gid, home, away, playoff, n_sims=LINEUP_SIMS)
    base = _project(day, _lu_key(hd), _lu_key(ad), playoff, LINEUP_SIMS, _mtime()) \
        if (hl.source == "override" or al.source == "override") else pr
    st.html(ui.CSS + LINEUP_CSS + matchup_card(pr, base, hl, al))
    tbl = players(day)
    left, right = st.columns(2, gap="large")
    with left:
        lineup_editor(day, gid, away, al, ad, tbl, pr["players"][pr["players"].Team == away], pr["mu_a"], base["mu_a"])
    with right:
        lineup_editor(day, gid, home, hl, hd, tbl, pr["players"][pr["players"].Team == home], pr["mu_h"], base["mu_h"])
    with st.expander("How lineups and ratings work"):
        st.markdown("""
- **Default lineup:** the PLL gameday roster when published (usually the day before), else the team's last game
  minus players listed Out / IR. Players with no PLL games get the debut projection for their roster position.
- **Player rating:** scales that player's whole projection (points, shots, ground balls...). His teammates absorb
  the difference, so the team's projected score doesn't move; use it for minutes, role or form.
- **Team ratings:** offence multiplies the team's projected score; defence multiplies the opponent's.
- **Goalie:** the model starts the dressed goalie with the most recent start unless you pick one.
- Changes save for this game only. This page simulates 4,000 times for speed; Game, Slate and the BOSS file use
  the full 10,000.
""")


# ---------------------------------------------------------------- Trends
#
# Form, streaks, hit rates, matchups, milestones and team form for the date's players (pll/trends.py),
# each next to the model's number for the game. Context only: nothing here changes a projection.

HIT_STATS = {"Points": ("points", 2.5), "Goals": ("goals", 1.5), "Assists": ("assists", 0.5),
             "Shots": ("shots", 4.5), "Shots on goal": ("shots_on_goal", 2.5), "Ground balls": ("ground_balls", 1.5),
             "Caused TOs": ("caused_turnovers", 0.5)}


@st.cache_data(max_entries=4, show_spinner=False)
def _hist(day: str, mtime: float) -> pd.DataFrame:
    from pll import trends as TR
    _, _, P = _data(mtime)
    P = P.copy()
    P["player_id"] = P.player_id.astype(str)
    return TR.history(P, day)


def slate_players(day: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    games = schedule()
    games = games[games.date == day]
    if games.empty:
        return pd.DataFrame(), games
    p = pd.concat([project(day, r.game_id, r.home_team_id, r.away_team_id, r.competition_type == "post")[0]["players"]
                   for r in games.itertuples()], ignore_index=True)
    return p, games


def page_trends():
    from pll import trends as TR
    day = pick_day()
    odds_toggle()
    ui.header(f"Trends · {pd.Timestamp(day):%A, %B %d}".replace(" 0", " "), kicker="Research",
              sub="Hot and cold runs, streaks, hit rates, matchups and milestones for the date's players",
              meta=fresh())
    if no_fit(day):
        return
    p, games = slate_players(day)
    if p.empty:
        st.info("No games on this date.")
        return
    p["player_id"] = p.player_id.astype(str)
    h = _hist(day, _mtime())
    season = int(pd.Timestamp(day).year)
    opp = {t: (o, hm) for g in games.itertuples()
           for t, o, hm in ((g.home_team_id, g.away_team_id, True), (g.away_team_id, g.home_team_id, False))}
    glab = {f"{g.away_team_id} @ {g.home_team_id}": {g.away_team_id, g.home_team_id} for g in games.itertuples()}
    c1, c2, _ = st.columns([2, 2, 3])
    sel = c1.multiselect("Game", list(glab), key="tr_games", placeholder="All games")
    teams = set().union(*(glab[g] for g in sel)) if sel else set(opp)
    tsel = c2.multiselect("Team", sorted(teams), key="tr_teams", placeholder="All teams")
    teams = set(tsel) if tsel else teams
    pp = p[p.Team.isin(teams)]

    def tonight(team) -> str:
        o = opp.get(team)
        return f"{'vs' if o and o[1] else '@'} {o[0]}" if o else ""

    fm = TR.form(h, pp)
    sk = TR.streaks(h, pp, season)
    ms = TR.milestones(h, pp)
    a, b, c, d = st.columns(4)
    hot = sk[sk.kind == "Hot"].sort_values("games", ascending=False) if len(sk) else sk
    if len(hot):
        r = hot.iloc[0]
        a.metric(f"Longest streak · {r.Player}", f"{r.games} games", f"{r.streak.lower()} · {r.during}", delta_color="off")
    else:
        a.metric("Longest streak", "—")
    reg = fm[fm.b_points >= TR.REGULAR_PTS] if len(fm) else fm
    if len(reg):
        r = reg.sort_values("heat", ascending=False).iloc[0]
        b.metric(f"Hottest · {r.Player}", f"{r.r_points * r.gp_r:.0f} PTS in {int(r.gp_r)}",
                 f"usually {r.b_points * r.gp_r:.1f} · proj tonight {r.proj_pts:.1f}", delta_color="off")
        r = reg.sort_values("heat").iloc[0]
        c.metric(f"Coldest · {r.Player}", f"{r.r_points * r.gp_r:.0f} PTS in {int(r.gp_r)}",
                 f"usually {r.b_points * r.gp_r:.1f} · proj tonight {r.proj_pts:.1f}", delta_color="off")
    else:
        b.metric("Hottest", "—")
        c.metric("Coldest", "—")
    if len(ms):
        r = ms[ms.stat != "games"].sort_values(["needs", "target"], ascending=[True, False]).head(1)
        if len(r):
            r = r.iloc[0]
            d.metric(f"Milestone · {r.Player}", f"{r.target} PLL {r.stat.replace('_', ' ')}",
                     f"needs {r.needs} · proj {r.proj:.1f}", delta_color="off")
        else:
            d.metric("Milestone watch", "—")
    else:
        d.metric("Milestone watch", "—")

    tabs = st.tabs(["Hot & cold", "Streaks", "Hit rates", "Matchups", "Milestones", "Teams"], key="trends_tab",
                   on_change="rerun")
    with tabs[0]:
        if tabs[0].open:
            depth = st.toggle("Include depth and defensive players", value=False, key="tr_depth",
                              help=f"Off: only players who usually score {TR.REGULAR_PTS:g}+ points a game. A small "
                                   "usual rate makes a short run look extreme.")
            fmv = fm if depth or fm.empty else fm[fm.b_points >= TR.REGULAR_PTS]
            if fmv.empty:
                st.info("Not enough games yet.")
            else:
                def table(x):
                    st.dataframe(pd.DataFrame({
                        "Player": x.Player, "Team": x.Team, "Pos": x.Pos, "Tonight": x.Team.map(tonight),
                        f"Last {TR.FORM_N} PTS": x.log, "PTS/g": x.r_points, "Usual": x.b_points, "Shots/g": x.r_shots,
                        "Usual shots": x.b_shots, "Heat": x.heat, "Proj PTS": x.proj_pts, "What's behind it": x.driver}),
                        hide_index=True, width="stretch", column_config={
                            "Player": st.column_config.TextColumn(pinned=True),
                            **{k: st.column_config.NumberColumn(format="%.2f", width="small")
                               for k in ("PTS/g", "Usual", "Shots/g", "Usual shots", "Proj PTS")},
                            "Heat": st.column_config.NumberColumn(format="%+.1f", width="small",
                                                                  help="Points and shots in the last games against "
                                                                       "his usual rates, in standard errors"),
                            "What's behind it": st.column_config.TextColumn(width="large")})
                st.markdown("#### Running hot")
                hot_, cold_ = fmv[fmv.heat > 0.25], fmv[fmv.heat < -0.25]
                if len(hot_):
                    table(hot_.sort_values("heat", ascending=False).head(15))
                else:
                    st.caption("Nobody clearly above his usual rate.")
                st.markdown("#### Running cold")
                if len(cold_):
                    table(cold_.sort_values("heat").head(15))
                else:
                    st.caption("Nobody clearly below his usual rate.")
                st.caption(f"Last {TR.FORM_N} games against his previous {TR.BASE_N} (this season and last). A run "
                           "built on shooting % alone tends to fade; one built on more shots tends to last. Proj = the "
                           "model's number tonight, which already weights recent games.")
    with tabs[1]:
        if tabs[1].open:
            if sk.empty:
                st.info("No active streaks of note.")
            else:
                for kind, title in (("Hot", "Active streaks"), ("Cold", "Droughts")):
                    x = sk[sk.kind == kind].sort_values("games", ascending=False)
                    st.markdown(f"#### {title}")
                    if x.empty:
                        st.caption("None of note.")
                        continue
                    lad = pp.set_index("player_id")
                    pr_ = [ge(lad.at[r.player_id, f"{r.stat}_lad"], 1) if r.player_id in lad.index and
                           f"{r.stat}_lad" in lad.columns else np.nan for r in x.itertuples()]
                    pr_ = np.array(pr_, dtype=float) if kind == "Hot" else 1 - np.array(pr_, dtype=float)
                    t = pd.DataFrame({"Player": x.Player, "Team": x.Team, "Tonight": x.Team.map(tonight),
                                      "Streak": x.streak, "Games": x.games,
                                      "Since": pd.to_datetime(x.since).dt.strftime("%b %d"), "During it": x.during,
                                      "Continues tonight": pr_})
                    t, cfg = _pct_cols(t, ["Continues tonight"])
                    st.dataframe(t, hide_index=True, width="stretch", column_config=cfg)
                st.caption("Consecutive games played this season. Droughts only for players who usually produce "
                           "(2+ points or 1.2+ goals a game). Continues tonight = the model's chance of another game "
                           "with one (or, for a drought, without one).")
    with tabs[2]:
        if tabs[2].open:
            c1, c2, c3, c4 = st.columns([3, 1, 2.2, 1.6])
            stat_l = c1.segmented_control("Stat", list(HIT_STATS), default="Points", key="tr_hstat") or "Points"
            col, default = HIT_STATS[stat_l]
            line = c2.number_input("Over", value=default, min_value=0.5, step=1.0, format="%.1f", key=f"tr_hline_{col}")
            win = c3.segmented_control("Games", ["Last 5", "Last 10", "Season"], default="Last 10", key="tr_hwin") \
                or "Last 10"
            least = c4.slider("Hit at least", 0, 100, 60, 10, format="%d%%", key="tr_hmin")
            k = int(np.floor(line)) + 1
            n = None if win == "Season" else int(win.split()[1])
            hr = TR.hit_rates(h, pp, col, k, n, season)
            if len(hr):
                hr = hr[(hr.gp >= 3) & (hr.rate * 100 >= least)]
            if hr.empty:
                st.info("Nobody has cleared that line that often.")
            else:
                lad = pp.set_index("player_id")
                hr["model"] = [ge(lad.at[i, f"{col}_lad"], k) if i in lad.index and f"{col}_lad" in lad.columns
                               else np.nan for i in hr.player_id]
                hr["proj"] = [lad.at[i, col] if i in lad.index and col in lad.columns else np.nan for i in hr.player_id]
                hr = hr.sort_values(["rate", "gp", "model"], ascending=False)
                t = pd.DataFrame({"Player": hr.Player, "Team": hr.Team, "Tonight": hr.Team.map(tonight),
                                  "Hit": [f"{int(a)}/{int(b)}" for a, b in zip(hr.hits, hr.gp)], "Hit rate": hr.rate,
                                  "This season": hr.season_rate, "In a row": hr.run.astype(int), "Proj": hr.proj,
                                  "Model %": hr.model})
                t, cfg = _pct_cols(t, ["Hit rate", "This season", "Model %"])
                cfg |= {"Proj": st.column_config.NumberColumn(format="%.2f", width="small"),
                        "Player": st.column_config.TextColumn(pinned=True)}
                st.dataframe(t, hide_index=True, width="stretch", column_config=cfg)
                st.caption(f"Over {line:g} {stat_l.lower()} in the games he played (last season fills the window "
                           "early on). Model % is tonight's probability for the same line; a hit rate far above it is "
                           "usually a small sample or a role he no longer has.")
    with tabs[3]:
        if tabs[3].open:
            mu = TR.matchups(h, pp, opp)
            if len(mu):
                def mt(x):
                    st.dataframe(pd.DataFrame({
                        "Player": x.Player, "Team": x.Team, "Tonight": x.Team.map(tonight), "GP vs": x.gp_vs,
                        "PTS vs": x.pts_vs.astype(int), "PTS/g vs": x.ppg_vs, "PTS/g others": x.pts_o,
                        "Last meeting": pd.to_datetime(x["last"]).dt.strftime("%b %d, %Y"), "Proj PTS": x.points}),
                        hide_index=True, width="stretch", column_config={
                            "Player": st.column_config.TextColumn(pinned=True),
                            **{k: st.column_config.NumberColumn(format="%.2f") for k in ("PTS/g vs", "PTS/g others",
                                                                                          "Proj PTS")}})
                st.markdown("#### Plays well against tonight's opponent")
                mt(mu[mu.score > 0].sort_values("score", ascending=False).head(12))
                st.markdown("#### Struggles against tonight's opponent")
                mt(mu[mu.score < 0].sort_values("score").head(12))
                st.caption("Every game since 2019 against tonight's opponent (3+), against his rate versus everyone "
                           "else, ranked by the gap shrunk toward zero for small samples. Rosters turn over, so treat "
                           "it as colour.")
            st.markdown("#### Head to head")
            gopts = [g for g in games.itertuples() if {g.home_team_id, g.away_team_id} & teams]
            if gopts:
                g = st.selectbox("Game", gopts, format_func=lambda g: f"{g.away_team_id} @ {g.home_team_id}", key="tr_h2h")
                _, T_, _ = _data(_mtime())
                m = TR.head_to_head(T_, g.home_team_id, g.away_team_id, day)
                if m.empty:
                    st.info("No meetings since 2019.")
                else:
                    hw = int((m.scores > m.opp_scores).sum())
                    tot = m.scores + m.opp_scores
                    a, b = st.columns(2)
                    a.metric(f"Last {len(m)} meetings", f"{g.home_team_id} {hw}–{len(m) - hw} {g.away_team_id}")
                    b.metric("Scores per game", f"{tot.mean():.1f}")
                    st.dataframe(pd.DataFrame({
                        "Date": m.date.dt.strftime("%Y-%m-%d"),
                        "Venue": np.where(m.is_home == 1, f"at {g.home_team_id}", f"at {g.away_team_id}"),
                        "Score": [f"{g.home_team_id} {int(x)}–{int(y)} {g.away_team_id}" for x, y in zip(m.scores, m.opp_scores)],
                        "Winner": np.where(m.scores > m.opp_scores, g.home_team_id, g.away_team_id),
                        "Total": tot.astype(int), f"{g.home_team_id} shots": m.shots.astype(int),
                        f"{g.away_team_id} shots": m.opp_shots.astype(int)}), hide_index=True, width="stretch")
    with tabs[4]:
        if tabs[4].open:
            if ms.empty:
                st.info("No milestones within reach tonight.")
            else:
                x = ms.sort_values(["needs", "target"], ascending=[True, False])
                lad = pp.set_index("player_id")
                pr_ = [ge(lad.at[r.player_id, f"{r.stat}_lad"], int(r.needs)) if r.stat != "games" and r.player_id in
                       lad.index and f"{r.stat}_lad" in lad.columns else np.nan for r in x.itertuples()]
                t = pd.DataFrame({"Player": x.Player, "Team": x.Team, "Tonight": x.Team.map(tonight),
                                  "Milestone": x.target.astype(str) + " PLL " + x.stat.str.replace("_", " "),
                                  "Now": x.now, "Needs": x.needs, "Proj tonight": x.proj, "Chance tonight": pr_})
                t, cfg = _pct_cols(t, ["Chance tonight"])
                cfg |= {"Proj tonight": st.column_config.NumberColumn(format="%.1f")}
                st.dataframe(t, hide_index=True, width="stretch", column_config=cfg)
                st.caption("PLL totals from box scores in this data (2019 on; earlier MLL/PLL-founding careers are not "
                           "included): every 50 points, goals and assists, 100 ground balls, 25 caused turnovers, 250 "
                           "saves and faceoff wins, 50 games.")
    with tabs[5]:
        if tabs[5].open:
            nlast = st.segmented_control("Games", [3, 5, 10], default=5, key="tr_tn",
                                         format_func=lambda n: f"Last {n}") or 5
            _, T_, _ = _data(_mtime())
            tf = TR.team_form(T_, sorted(teams), day, nlast)
            if tf.empty:
                st.info("No team games yet.")
            else:
                st.dataframe(pd.DataFrame({
                    "Team": tf.team_id.map(L.team_name), "Tonight": tf.team_id.map(tonight),
                    "Record": tf.w.astype(str) + "-" + tf.l.astype(str), "Results": tf["last"],
                    "Scores/g": tf.sf, "Allowed/g": tf.sa, "Diff/g": tf.sf - tf.sa, "Shot share": tf.shot_share * 100,
                    "FO %": tf.fo * 100, "Save %": tf.sv * 100}), hide_index=True, width="stretch", column_config={
                        **{k: st.column_config.NumberColumn(format="%.1f") for k in ("Scores/g", "Allowed/g")},
                        "Diff/g": st.column_config.NumberColumn(format="%+.1f"),
                        **{k: st.column_config.NumberColumn(format="%.1f%%") for k in ("Shot share", "FO %", "Save %")}})
                st.caption("Results oldest to newest. Shot share is the model's main margin input, so a team "
                           "winning on a low shot share is the one most likely to be over-rated by its record.")


# ---------------------------------------------------------------- Season
#
# Rest of season in season, the whole next season off season (pll/season.py). One simulation per
# (as-of date, data version, lineup overrides) is cached; switching tabs or filters is instant.

SEASON_STATS = ["points", "goals", "assists", "two_point_goals", "shots", "shots_on_goal", "ground_balls",
                "caused_turnovers", "turnovers", "faceoffs_won", "saves"]


@st.cache_data(max_entries=6, show_spinner="Simulating the season 10,000 times...")
def _season(as_of: str, mtime: float, levers: str):
    """Season projection as of a date; levers = JSON {team: goals of margin per game} strength tweaks."""
    from pll import season as S
    m, lock = fitted(as_of)
    with lock:
        return S.season(m, as_of, levers=json.loads(levers))


def _season_with_levers(as_of: str, lv: dict):
    return _season(as_of, _mtime(), json.dumps(lv, sort_keys=True))


def _pct_cols(t: pd.DataFrame, cols: list[str]) -> tuple[pd.DataFrame, dict]:
    t = t.copy()
    if odds_mode():
        for c in cols:
            t[c] = t[c].map(american)
        return t, {c: st.column_config.TextColumn(c, width="small") for c in cols}
    for c in cols:
        t[c] = (t[c] * 100).round(1)
    return t, {c: st.column_config.ProgressColumn(c, format="%.0f%%", min_value=0, max_value=100, width=88)
               for c in cols}


def page_season():
    odds_toggle()
    today = str(dt.date.today())
    s = schedule()
    reg = s[s.competition_type == "regular"]
    past = sorted(reg[(reg.season == reg.season.max()) & reg.final].date.unique(), reverse=True)
    opts = [today] + [d for d in past if d != today]
    as_of = st.sidebar.selectbox("Projected as of", opts, key="se_asof",
                                 format_func=lambda d: "Today" if d == today else f"{pd.Timestamp(d):%b %d, %Y} (backtest)",
                                 help="Pick a past date to see what the model projected from that morning, "
                                      "next to how the season actually finished.")
    if no_fit(as_of):
        return
    lv = st.session_state.get("se_levers", {})
    sp = _season_with_levers(as_of, lv)
    sub = {"rest of season": f"{len(sp.played)} games played · {len(sp.remaining)} to go",
           "full season (schedule template)": f"Next season's schedule isn't out: {len(sp.remaining)} games on "
                                              f"{sp.season - 1}'s matchups · current rosters",
           "complete": "Season complete"}[sp.mode]
    ui.header(f"{sp.season} season projections", kicker="Season",
              sub=f"{sub} · {sp.n_sims:,} simulated seasons", meta=fresh())
    T = sp.teams.copy()
    T["Team"] = T.team.map(L.team_name)
    fav = T.sort_values("champion", ascending=False).iloc[0]
    top_p = sp.players.sort_values("points", ascending=False).iloc[0] if len(sp.players) else None
    a, b, c, d = st.columns(4)
    a.metric("Title favourite", fav.Team, f"{fav.champion:.0%} · fair {american(fav.champion)}", delta_color="off")
    best = T.iloc[0]
    b.metric("Best projected record", f"{best.Team} {best.proj_w:.1f}-{best.proj_l:.1f}",
                  f"{best.w_p10:.0f}–{best.w_p90:.0f} wins (80% range)", delta_color="off")
    bub = T.iloc[(T.playoffs - 0.5).abs().argsort()[:1]].iloc[0]
    c.metric("On the bubble", bub.Team, f"{bub.playoffs:.0%} to make the playoffs", delta_color="off")
    if top_p is not None:
        d.metric("Projected points leader", top_p["name"], f"{top_p.points:.0f} points ({top_p.team})", delta_color="off")

    tabs = st.tabs(["Standings & odds", "Seeds & bracket", "Player totals", "Leaders", "Team strength"],
                   key="season_tab", on_change="rerun")
    with tabs[0]:
        if tabs[0].open:
            season_standings(sp, T)
    with tabs[1]:
        if tabs[1].open:
            season_seeds(sp, T)
    with tabs[2]:
        if tabs[2].open:
            season_players(sp)
    with tabs[3]:
        if tabs[3].open:
            season_leaders(sp)
    with tabs[4]:
        if tabs[4].open:
            season_levers(sp, as_of)


def season_standings(sp, T: pd.DataFrame):
    confs = sorted(c for c in T.conference.unique() if c)
    view = st.segmented_control("Group", ["League"] + [c.title() for c in confs], default="League", key="se_group") \
        or "League"
    t = T if view == "League" else T[T.conference == view.lower()]
    show_ = pd.DataFrame({
        "Team": t.Team, "Conf": t.conference.str.title().str[:4], "Now": t.w.astype(str) + "-" + t.l.astype(str),
        "Proj W": t.proj_w, "Proj L": t.proj_l, "Wins 80%": t.w_p10.astype(int).astype(str) + "–" +
        t.w_p90.astype(int).astype(str), "Diff": t.proj_diff,
        "Playoffs": t.playoffs, "Bye": t.bye, "Semis": t.semis, "Final": t.final, "Champion": t.champion})
    if len(sp.played) == 0:
        show_ = show_.drop(columns="Now")
    show_, cfg = _pct_cols(show_, ["Playoffs", "Bye", "Semis", "Final", "Champion"])
    cfg |= {"Proj W": st.column_config.NumberColumn(format="%.1f", width="small"),
            "Proj L": st.column_config.NumberColumn(format="%.1f", width="small"),
            "Diff": st.column_config.NumberColumn(format="%+.0f", width="small"),
            "Team": st.column_config.TextColumn(pinned=True, width=120)}
    st.dataframe(show_, hide_index=True, width="stretch", column_config=cfg, height=ui.fit_height(len(show_)))
    st.caption("Ranked by projected wins, then score differential (the PLL's first tiebreakers). 80% range: wins "
               "in 8 of 10 simulated seasons. Bye = conference 1 seed. Each simulated season draws a team-strength "
               "shock, because preseason forecasts of team strength are only loosely right; that is why the odds "
               "stay wide. Fair odds (sidebar) are no-vig.")
    import altair as alt
    wd = sp.wins_dist.reset_index(names="Wins").melt("Wins", var_name="team", value_name="p")
    wd["Team"] = wd.team.map(L.team_name)
    order = T.Team.tolist()
    st.markdown("##### Final win totals")
    st.altair_chart(alt.Chart(wd[wd.p > 0.002]).mark_rect().encode(
        x=alt.X("Wins:O", axis=alt.Axis(labelAngle=0)), y=alt.Y("Team:N", sort=order, title=None),
        color=alt.Color("p:Q", scale=alt.Scale(scheme="blues"), legend=None),
        tooltip=["Team", "Wins", alt.Tooltip("p:Q", format=".1%")]).properties(height=34 * len(order)), width="stretch")
    if len(sp.remaining):
        with st.expander(f"Remaining games ({len(sp.remaining)}) with win probabilities"):
            r = sp.remaining.copy()
            from scipy.stats import norm
            r["p_home"] = norm.cdf((r.mu_h - r.mu_a) / sp.sigma)
            g = pd.DataFrame({"Date": r.date, "Game": r.away_team_id + " @ " + r.home_team_id,
                              "Proj": r.mu_a.round(1).astype(str) + " – " + r.mu_h.round(1).astype(str),
                              "Home win": r.p_home})
            g, cfg = _pct_cols(g, ["Home win"])
            st.dataframe(g, hide_index=True, width="stretch", column_config=cfg)
            if sp.mode.startswith("full"):
                st.caption("Dates are last season's: the template keeps matchups and home teams, not the calendar.")


def season_seeds(sp, T: pd.DataFrame):
    import altair as alt
    sd = sp.seeds.copy()
    sd.index = sd.index.map(L.team_name)
    long = sd.reset_index(names="Team").melt("Team", var_name="Seed", value_name="p")
    st.markdown("##### Final league position")
    st.altair_chart((alt.Chart(long).mark_rect().encode(
        x=alt.X("Seed:O", title="Finish (1 = best record)", axis=alt.Axis(labelAngle=0)), y=alt.Y("Team:N", sort=T.Team.tolist(), title=None),
        color=alt.Color("p:Q", scale=alt.Scale(scheme="greens"), legend=None),
        tooltip=["Team", "Seed", alt.Tooltip("p:Q", format=".1%")])
        + alt.Chart(long[long.p >= 0.05]).mark_text(fontSize=11).encode(
            x="Seed:O", y=alt.Y("Team:N", sort=T.Team.tolist()), text=alt.Text("p:Q", format=".0%")))
        .properties(height=36 * len(T)), width="stretch")
    confs = sorted(c for c in T.conference.unique() if c)
    if len(confs) == 2:
        st.markdown("##### Most likely bracket")
        cols = st.columns(2)
        for col, c in zip(cols, confs):
            x = T[T.conference == c].sort_values(["proj_w", "proj_diff"], ascending=False).head(3)
            if len(x) < 3:
                continue
            s1, s2, s3 = x.iloc[0], x.iloc[1], x.iloc[2]
            col.html(ui.CSS + f"""<div class="card"><div class="t"><span>{esc(c.title())} conference</span>
                <span class="pill grey">top 3 qualify</span></div>
                <table><tr><td class="m">1</td><td><b>{esc(s1.Team)}</b></td><td class="r">bye · {s1.bye:.0%}</td></tr>
                <tr><td class="m">2</td><td>{esc(s2.Team)}</td><td class="r" rowspan=2>quarterfinal: 2 hosts 3</td></tr>
                <tr><td class="m">3</td><td>{esc(s3.Team)}</td></tr></table>
                <div class="s">Semifinal: the 1 seed hosts the quarterfinal winner. Conference champions meet in the
                final at a neutral site.</div></div>""")
    t = pd.DataFrame({"Team": T.Team, "Make playoffs": T.playoffs, "Conference 1 seed": T.get("conf_first", T.bye),
                      "Best record": T.first_overall, "Worst record": T.last_overall, "Reach final": T.final,
                      "Win title": T.champion})
    t, cfg = _pct_cols(t, list(t.columns[1:]))
    st.dataframe(t, hide_index=True, width="stretch", column_config=cfg)


def season_players(sp):
    p = sp.players.copy()
    p = p[(p.games_left > 0) | (p.gp > 0)]
    c1, c2, c3, c4 = st.columns([1.6, 2, 1.6, 1.4])
    teams = c1.multiselect("Teams", sorted(t for t in p.team.unique() if t), placeholder="All teams", key="se_teams")
    pos = c2.multiselect("Position", [x for x in POS_ORDER], placeholder="All", key="se_pos")
    search = c3.text_input("Find player", placeholder="Name", key="se_find")
    part = c4.segmented_control("Show", ["Total", "Rest", "So far"], default="Total", key="se_part",
                                help="Season total, rest of season only, or actual so far") or "Total"
    p = p[p.team.isin(teams)] if teams else p
    p = p[p.pos.isin(pos)] if pos else p
    if search:
        p = p[p.name.str.contains(search, case=False, na=False)]
    pre = {"Total": "", "Rest": "r_", "So far": "a_"}[part]
    cols = {s: f"{pre}{s}" for s in SEASON_STATS}
    t = pd.DataFrame({"Player": p.name, "Team": p.team, "Pos": p.pos, "GP": p.gp, "Left": p.games_left})
    for s, c in cols.items():
        t[SHORT[s]] = p[c].values if c in p else 0.0
    sort = st.selectbox("Sort by", [SHORT[s] for s in SEASON_STATS], key="se_sort", width=200)
    t = t.sort_values(sort, ascending=False)
    fmt = "%d" if part == "So far" else "%.1f"
    st.dataframe(t, hide_index=True, width="stretch", height=min(760, ui.fit_height(len(t))), column_config={
        "Player": st.column_config.TextColumn(pinned=True, width=160),
        "Team": st.column_config.TextColumn(width=52), "Pos": st.column_config.TextColumn(width=52),
        "GP": st.column_config.NumberColumn(width=48, help="Games played so far"),
        "Left": st.column_config.NumberColumn(width=48, help="Team games left"),
        **{SHORT[s]: st.column_config.NumberColumn(format=fmt, width="small") for s in SEASON_STATS}})
    st.caption("Season total = actual so far + the projection for each remaining game (his team's default lineup; "
               "off season, a depth chart from current rosters). Players who sit get nothing for that game: "
               "change who dresses on Lineups for a specific game.")
    st.download_button("Download CSV", t.to_csv(index=False), f"pll_season_{sp.season}.csv", "text/csv")


def season_leaders(sp):
    from pll import season as S
    stat = st.segmented_control("Stat", ["points", "goals", "assists", "two_point_goals", "ground_balls",
                                         "caused_turnovers", "faceoffs_won", "saves"],
                                format_func=lambda s: LONG[s], default="points", key="se_lstat") or "points"
    lp = S.leader_probs(sp, stat)
    if lp.empty:
        st.info("Nobody projected for this stat.")
        return
    t = pd.DataFrame({"Player": lp.name, "Team": lp.team, "Pos": lp.pos, "So far": lp[f"a_{stat}"],
                      "Proj total": lp[stat], "80% range": lp.p10.round().astype(int).astype(str) + "–" +
                      lp.p90.round().astype(int).astype(str), "Lead league": lp.p_lead})
    t, cfg = _pct_cols(t, ["Lead league"])
    cfg |= {"Proj total": st.column_config.NumberColumn(format="%.1f"),
            "So far": st.column_config.NumberColumn(format="%d"), "Player": st.column_config.TextColumn(pinned=True)}
    st.dataframe(t, hide_index=True, width="stretch", column_config=cfg)
    st.caption("Each player's remaining production is simulated game by game, with a season-level shock "
               "(±25%) for role and health; ties for the lead split the credit. Injuries that end a season are "
               "not modelled beyond that, so long-shot prices are generous to the favourite.")


def season_levers(sp, as_of: str):
    T = sp.teams.copy()
    st.markdown("Nudge a team's strength if you know something the model doesn't (a star back from injury, a "
                "trade, a new goalie). The value is goals of margin per game against an average team; the "
                "season re-simulates with it.")
    cur = dict(st.session_state.get("se_levers", {}))
    with st.form("se_lv"):
        rows = pd.DataFrame({"Team": T.team.map(L.team_name), "team": T.team, "Model rating": T.rating,
                             "Your tweak": [float(cur.get(t, 0.0)) for t in T.team]})
        ed = st.data_editor(rows, hide_index=True, width="stretch", disabled=["Team", "Model rating"],
                            column_config={"team": None,
                                           "Model rating": st.column_config.NumberColumn(
                                               format="%+.2f", help="Projected margin per game vs an average team, "
                                                                    "neutral site"),
                                           "Your tweak": st.column_config.NumberColumn(
                                               min_value=-3.0, max_value=3.0, step=0.25, format="%+.2f")})
        c1, c2 = st.columns(2)
        go = c1.form_submit_button("Re-simulate", type="primary", width="stretch")
        clear = c2.form_submit_button("Clear tweaks", width="stretch")
    if go:
        st.session_state["se_levers"] = {r.team: float(r["Your tweak"]) for _, r in ed.iterrows()
                                         if abs(float(r["Your tweak"])) > 1e-9}
        st.rerun()
    if clear:
        st.session_state["se_levers"] = {}
        st.rerun()
    if cur:
        st.caption("Active tweaks: " + ", ".join(f"{L.team_name(k)} {v:+.2f}" for k, v in cur.items()) +
                   ". They apply to this session only; game-level levers live on Lineups.")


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
    t1, t2, t3 = st.tabs(["Games", "Player props", "Calibration"], key="hist_tab", on_change="rerun")
    with t1:
        if t1.open:
            st.dataframe(pd.DataFrame({
                "Date": g.date, "Game": g.away + " @ " + g.home,
                "Proj": g.proj_away.round(1).astype(str) + " – " + g.proj_home.round(1).astype(str),
                "Final": g.away_score.astype(int).astype(str) + " – " + g.home_score.astype(int).astype(str),
                "Home win %": (g.p_home * 100).round(), "Proj total": g.proj_total, "Total": g.total,
                "Lineups": g.home_source}).sort_values("Date", ascending=False), hide_index=True, width="stretch",
                column_config={"Home win %": st.column_config.ProgressColumn(format="%d%%", min_value=0, max_value=100),
                               "Proj total": st.column_config.NumberColumn(format="%.1f")})
    with t2:
        if t2.open:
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
        if t3.open:
            if p.empty:
                st.info("No player results yet.")
            else:
                q = p.dropna(subset=["p_over"]).copy()
                q["bin"] = (q.p_over * 10).clip(0, 9.99).astype(int) / 10 + 0.05
                c = q.groupby("bin").agg(pred=("p_over", "mean"), hit=("over", "mean"), n=("over", "size")).reset_index()
                import altair as alt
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
              ("lineups", page_lineups, "Lineups", ":material/groups:"),
              ("trends", page_trends, "Trends", ":material/trending_up:")],
    "Season": [("season", page_season, "Season & playoffs", ":material/emoji_events:")],
    "Research": [("history", page_history, "History", ":material/history:"),
                 ("model", page_model, "How it works", ":material/info:")],
}
PAGES = {k: st.Page(f, title=t, icon=ic, url_path=k, default=_start == k)
         for items in SECTIONS.values() for k, f, t, ic in items}
st.navigation({sec: [PAGES[k] for k, *_ in items] for sec, items in SECTIONS.items()}, expanded=True).run()
