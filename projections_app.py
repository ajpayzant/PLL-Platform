"""PLL projections: Slate · Game · Props · Lineups · Trends · Season & playoffs · History · How it works.

    streamlit run projections_app.py

Every game is simulated from the active lineups (PLL gameday roster, else the team's last game minus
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

def _data_mtime() -> float:
    f = M.DATA / "player_game_stats_all.parquet"
    return f.stat().st_mtime if f.exists() else 0.0


def _code_version() -> float:
    """Fingerprint of the app and model code. Streamlit keeps cached results across a code update (a reboot
    isn't guaranteed), so a cached object built by older code, e.g. a SeasonProjection without a newer
    field, would reach newer page code. Mixing this into every cache key makes any deploy start fresh."""
    import hashlib
    h = hashlib.md5()
    root = Path(__file__).resolve().parent
    for f in [root / "projections_app.py", *sorted((root / "pll").glob("*.py"))]:
        try:
            h.update(f.read_bytes())
        except OSError:
            pass
    return int(h.hexdigest()[:8], 16) / 1e6


_CODE_VER = _code_version()


def _mtime() -> float:
    """Cache key for everything built from the data: data file time + code fingerprint."""
    return _data_mtime() + _CODE_VER


def built_at() -> str:
    b = cloud.local_manifest().get("built_at")
    return b or dt.datetime.fromtimestamp(_data_mtime(), dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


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
                       sorted(lu.adj.items()), sorted(lu.team.items()), sorted(lu.ratings.items())], sort_keys=True)


def _lu_from_key(k: str) -> L.Lineup:
    t, pl, g, pos, off, dfn, src, adj, team, ratings = json.loads(k)
    return L.Lineup(t, pl, g, pos, off, dfn, source=src, adj=dict(adj), team=dict(team), ratings=dict(ratings))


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
    return st.session_state.get("prob_view", "Percent") == "True odds"


def odds_toggle():
    st.sidebar.segmented_control("Show chances as", ["Percent", "True odds"], default="Percent", key="prob_view",
                                 help="True odds = the American price with no bookmaker margin, implied by the model's "
                                      "probability (e.g. 50% = +100, 60% = -150).")


POS_HELP = ("A attack · M midfield · FO faceoff · SSDM short-stick defensive midfield · LSM long-stick midfield · "
            "D defence · G goalie")
LINEUP_SOURCE = {"override": "Your lineup", "gameday roster": "PLL gameday roster",
                 "last game": "Last game, updated for roster and injuries", "actual": "Players who played"}


def day_kicker(day: str) -> str:
    """Header kicker for a date page: Today, Final (all games played) or Upcoming."""
    if day == str(dt.date.today()):
        return "Today"
    g = schedule()
    g = g[g.date == day]
    if len(g) and g.final.all():
        return "Final"
    return "Upcoming" if day > str(dt.date.today()) else "Past date"


def ge(lad, k: int) -> float:
    """P(X >= k) from a ladder (k >= 1); 0 beyond the simulated range."""
    return float(lad[k - 1]) if isinstance(lad, list) and k - 1 < len(lad) else 0.0


def esc(x) -> str:
    return html.escape(str(x))


# prop columns: header "oX.5 STAT" -> (stat, k): the over on X.5, i.e. P(stat >= k) with k = X.5 + 0.5. Every
# price is the model's true (no-margin) probability.
PROPS = {f"o{k - 0.5:g} {SHORT[s]}": (s, k) for s, ks in {
    "points": (1, 2, 3, 4, 5), "goals": (1, 2, 3), "assists": (1, 2), "two_point_goals": (1,),
    "shots_on_goal": (2, 3, 4, 5), "ground_balls": (1, 2, 3, 5), "caused_turnovers": (1, 2)}.items()
    for k in ks}
VIEWS = {
    "Overview": ["PTS", "G", "A", "Shots", "SOG", "GB", "o1.5 PTS", "o2.5 PTS", "o0.5 G", "o1.5 G", "o0.5 A"],
    "Scoring": ["PTS", "G", "A", "2PG", "o1.5 PTS", "o2.5 PTS", "o3.5 PTS", "o4.5 PTS", "o0.5 G", "o1.5 G", "o2.5 G",
                "o0.5 A", "o1.5 A"],
    "Shooting": ["G", "Shots", "SOG", "o1.5 SOG", "o2.5 SOG", "o3.5 SOG", "o4.5 SOG"],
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
    cfg |= {c: st.column_config.ProgressColumn(
        c, format="%d%%", min_value=0, max_value=100, width=78,
        help=f"True probability of over {PROPS[c][1] - 0.5:g} {LONG[PROPS[c][0]].lower()} ({PROPS[c][1]} or more)")
        for c in pcols}
    if odds_mode():
        cfg |= {c: st.column_config.TextColumn(
            c, width=70, help=f"True odds for over {PROPS[c][1] - 0.5:g} {LONG[PROPS[c][0]].lower()} (no margin)")
            for c in t.columns if c in PROPS}
    cfg["Team"] = st.column_config.TextColumn("Team", width=50, pinned=True)
    cfg["Pos"] = st.column_config.TextColumn("Pos", width=52, pinned=True, help=POS_HELP)
    cfg["Player"] = st.column_config.TextColumn("Player", width=160, pinned=True)
    st.dataframe(t, hide_index=True, column_config=cfg, width="stretch", height=height)


def view_picker(key: str) -> str:
    return st.segmented_control("View", list(VIEWS) + ["Faceoffs"], default="Overview", key=key,
                                help="Which stats to show. oX.5 columns = true probability of the over. Faceoffs: each "
                                     "specialist's projected wins, win %, line and alternate lines.") or "Overview"


def faceoff_table(p: pd.DataFrame, opp: dict | None = None):
    """Faceoff specialists: projected wins, win % vs the opposing specialist, balanced line, true over / under,
    and the over at alternate lines around it."""
    q = p[p.get("fo_pct", pd.Series(np.nan, index=p.index)).notna()] if "fo_pct" in p else p.iloc[0:0]
    q = q[[isinstance(x, list) for x in q.faceoffs_won_lad]] if len(q) else q
    if q.empty:
        st.info("No faceoff specialists projected.")
        return
    rows = []
    for r in q.itertuples():
        lad = r.faceoffs_won_lad
        line = PR.balanced_line(lad)
        po = PR.p_over(lad, line) or 0.0
        d = {"Team": r.Team, "Player": r.Player, "Pos": r.Pos, "Vs": (opp or {}).get(r.Team, ""),
             "Win %": r.fo_pct * 100, "Proj FOW": r.faceoffs_won, "Line": line, "Over": po, "Under": 1 - po}
        # alternate lines as offsets from his balanced line (lines differ by player)
        for k in (-3, -2, -1, 1, 2, 3):
            d[f"o{k:+d}"] = PR.p_over(lad, line + k) or 0.0
        rows.append(d)
    t = pd.DataFrame(rows).sort_values("Proj FOW", ascending=False)
    alts = {f"o{k:+d}": f"Over line {k:+d}" for k in (-3, -2, -1, 1, 2, 3)}
    t["Vs"] = t.Vs.map(lambda x: f"vs {x}" if x else "")
    t = t.rename(columns=alts)
    pc = ["Over", "Under"] + list(alts.values())
    t, cfg = _pct_cols(t, pc)
    cfg |= {"Win %": st.column_config.NumberColumn(format="%.1f%%", width="small",
                                                   help="Projected win rate against the opposing specialist"),
            "Proj FOW": st.column_config.NumberColumn(format="%.1f", width="small"),
            "Line": st.column_config.NumberColumn(format="%.1f", width="small"),
            "Player": st.column_config.TextColumn(pinned=True, width=150)}
    st.dataframe(t, hide_index=True, width="stretch", column_config=cfg, height=ui.fit_height(len(t)))
    st.caption("Line = the half-point line closest to 50/50. Over line +1 = the over on a line one win higher. "
               "Set a different win % on Lineups or the Game page's Edit lineup tab.")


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
    """Sportsbook-style card: win-probability bar, then away / home rows with true moneyline, spread, total."""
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
    label = {r.game_id: f"{L.team_name(r.away_team_id)} @ {L.team_name(r.home_team_id)}" for r in g.itertuples()}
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
    ui.header(f"Slate · {pd.Timestamp(day):%A, %B %d}".replace(" 0", " "), kicker=day_kicker(day),
              sub=f"{len(games)} game{'s' * (len(games) != 1)} · every active player, simulated {N_SIMS:,} times",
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
        if "override" in {h.source, a.source}:
            title += " · your lineup"
        cards.append((r.game_id, board_html(pr, small=True, title=title)))
    for i in range(0, len(cards), 2):
        cols = st.columns(2)
        for c, (gid_, h_) in zip(cols, cards[i:i + 2]):
            with c:
                st.html(ui.CSS + BOARD_CSS + h_)
                if st.button("Open game", key=f"open_{gid_}", type="tertiary", icon=":material/arrow_forward:"):
                    st.session_state[f"game_{day}"] = gid_
                    st.switch_page(PAGES["game"])
    p = pd.concat([x["players"] for x in prs], ignore_index=True)
    tab_p, tab_s = st.tabs(["Players", "Goalies & faceoffs"], key="slate_tab", on_change="rerun")
    with tab_p:
        if tab_p.open:
            c1, c2, c3 = st.columns([2, 1.6, 1.2])
            teams = c1.multiselect("Teams", sorted(p.Team.unique()), placeholder="All teams", key="sl_teams")
            pos = c2.multiselect("Position", [x for x in POS_ORDER if x != "G"], placeholder="All", key="sl_pos")
            search = c3.text_input("Find player", placeholder="Name", key="sl_find")
            view = view_picker("slate_view")
            if view == "Faceoffs":
                fp = p[p.Team.isin(teams)] if teams else p
                if search:
                    fp = fp[fp.Player.str.contains(search, case=False, na=False)]
                opp = {t_: o for g in games.itertuples() for t_, o in ((g.home_team_id, g.away_team_id),
                                                                         (g.away_team_id, g.home_team_id))}
                faceoff_table(fp, opp)
                return
            t = player_table(p)
            t = t[t.Team.isin(teams)] if teams else t
            t = t[t.Pos.isin(pos)] if pos else t
            if search:
                t = t[t.Player.str.contains(search, case=False, na=False)]
            t = t.sort_values(VIEWS[view][0], ascending=False)
            show(t, view, height=min(760, ui.fit_height(len(t))))
            st.caption(f"{len(t)} players · click a column header to sort · oX.5 = true probability of the over "
                       "(no margin); switch the sidebar to True odds for prices.")
            st.download_button("Download all columns (CSV)", t.to_csv(index=False), f"pll_projections_{day}.csv", "text/csv")
    with tab_s:
        if tab_s.open:
            specialists(p)


def specialists(p: pd.DataFrame):
    """Goalie saves and faceoff wins: mean, balanced line, true over / under."""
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
    pills = ui.pill(LINEUP_SOURCE.get(lu.source, lu.source), "amber" if lu.source == "override" else "grey")
    g = tp[tp.Pos == "G"]
    if len(g):
        pills += ui.pill(f"G {g.Player.iloc[0]}")
    if lu.off != 1 or lu.dfn != 1 or lu.team:
        pills += ui.pill("Team overrides", "amber")
    st.markdown(pills, unsafe_allow_html=True)
    if lu.removed:
        st.caption("Left out: " + ", ".join(f"{nm.get(k, k)} ({v})" for k, v in lu.removed.items()))
    a, b, c, d = st.columns(4)
    a.metric("Score", f"{score:.1f}", help="Projected score (2-point goals count 2)")
    b.metric("Shots", f"{tp.shots.sum():.1f}")
    c.metric("GBs", f"{tp.ground_balls.sum():.1f}", help="Ground balls")
    fo = tp[tp.Pos == "FO"]
    d.metric("FO %", f"{fo.fo_pct.iloc[0]:.0%}" if len(fo) and "fo_pct" in fo and pd.notna(fo.fo_pct.iloc[0]) else "—")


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
    team = st.segmented_control("Team", [away, home], default=away, key=f"gv_{gid}_{home}_{away}",
                                format_func=L.team_name,
                                help="Which team the Players table and the Edit lineup tab show") or away
    t = player_table(p[p.Team == team])
    tabs = st.tabs(["Players", "Goalies & faceoffs", "Chart", "Projected vs actual", "BOSS export", "Edit lineup"],
                   key="game_tab", on_change="rerun")   # lazy: only the open tab runs
    with tabs[5]:
        if tabs[5].open:
            m, _ = fitted(day)
            default = L.default_lineup(m, gid, team)
            lu = hl if team == home else al
            st.caption(f"Changes for **{L.team_name(team)}** in this game (switch team above). Same as the Lineups "
                       "page; they drive every page and the BOSS file.")
            with st.expander("How lineups and ratings work", icon=":material/help:"):
                st.markdown(OVERRIDE_HELP)
            base = _model_base(day, gid, home, away, playoff, hl, al, pr, LINEUP_SIMS)
            side_mu = "mu_h" if team == home else "mu_a"
            team_editor(day, gid, lu, default, players(day), p[p.Team == team], pr[side_mu], base[side_mu])
    with tabs[0]:
        if tabs[0].open:
            view = view_picker("game_view")
            if view == "Faceoffs":
                faceoff_table(p, {home: away, away: home})
            else:
                show(t, view, height=ui.fit_height(len(t)))
                st.caption("oX.5 = true probability of the over · hover a column for details · change who plays on "
                           "Edit lineup.")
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
    ui.header(f"Props · {pd.Timestamp(day):%A, %B %d}".replace(" 0", " "), kicker=day_kicker(day),
              sub="Every player on the date for one stat: balanced line, true over / under odds and every oX.5 line",
              meta=fresh())
    games = schedule()
    games = games[games.date == day]
    if games.empty or no_fit(day):
        st.info("No games on this date.")
        return
    p = pd.concat([project(day, r.game_id, r.home_team_id, r.away_team_id, r.competition_type == "post")[0]["players"]
                   for r in games.itertuples()], ignore_index=True)
    stat = st.segmented_control("Stat", list(LONG), format_func=lambda s: LONG[s], default="points",
                                key="pp_stat") or "points"
    c1, c2, c3 = st.columns([2, 1.6, 1.2])
    teams = c1.multiselect("Teams", sorted(p.Team.unique()), placeholder="All teams", key="pp_teams")
    pos = c2.multiselect("Position", list(POS_ORDER), placeholder="All", key="pp_pos")
    search = c3.text_input("Find player", placeholder="Name", key="pp_find")
    q = p[p[stat].notna()] if stat in p else p.iloc[0:0]
    q = q[q.Team.isin(teams)] if teams else q
    q = q[q.Pos.isin(pos)] if pos else q
    if search:
        q = q[q.Player.str.contains(search, case=False, na=False)]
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
        d = {"Player": r.Player, "Team": r.Team, "Pos": r.Pos, "Proj": getattr(r, stat), "Line": line,
             "Over": po, "Under": 1 - po}
        d |= {f"o{k - 0.5:g}": ge(lad, k) for k in range(1, kmax + 1)}
        rows.append(d)
    t = pd.DataFrame(rows)
    keep_k = [f"o{k - 0.5:g}" for k in range(1, kmax + 1) if t[f"o{k - 0.5:g}"].max() >= 0.03]
    t = t.drop(columns=[f"o{k - 0.5:g}" for k in range(1, kmax + 1) if f"o{k - 0.5:g}" not in keep_k])
    pc = ["Over", "Under"] + keep_k
    if odds_mode():
        t[pc] = t[pc].map(american)
        cfg = {}
    else:
        t[pc] = (t[pc] * 100).round()
        cfg = {c: st.column_config.ProgressColumn(c, format="%d%%", min_value=0, max_value=100, width=70) for c in pc}
    cfg |= {"Proj": st.column_config.NumberColumn(format="%.2f"), "Line": st.column_config.NumberColumn(format="%.1f"),
            "Player": st.column_config.TextColumn(pinned=True, width=160),
            "Pos": st.column_config.TextColumn(width=52, help=POS_HELP)}
    st.dataframe(t, hide_index=True, width="stretch", height=min(800, ui.fit_height(len(t))), column_config=cfg)
    st.caption(f"{len(t)} players · Line = the balanced line, closest to 50/50 · oX.5 = true probability of the over · "
               "click a column header to sort.")
    st.download_button("Download CSV", t.to_csv(index=False), f"pll_{stat}_{day}.csv", "text/csv")


# ---------------------------------------------------------------- Lineups & ratings
#
# One override record per (game, team) in the lineup store: who is active and where he plays, the starting
# goalie, player RATINGS and team RATINGS. Ratings are the model's inputs, not its outputs: a player's per-game
# level against an average opponent (goals, assists, shots, ground balls, caused turnovers), a specialist's
# faceoff win rate before the matchup, a goalie's save rate, and the team's goals for / against and shot
# share. The model still applies the opponent, the game context and the team's projected score on top, so
# tonight's projection keeps reacting to the matchup. Older %-based overrides still load (Changes lists them).

ROLE_STAT = {"G": ("saves", "SV"), "FO": ("faceoffs_won", "FOW"), "SSDM": ("ground_balls", "GB"),
             "LSM": ("ground_balls", "GB"), "D": ("ground_balls", "GB")}
LINEUP_SIMS = 4000          # editing preview; Game / Slate / BOSS use the full count
INJ_LAB = {"O": "Out", "IR": "IR", "D": "Doubtful", "Q": "Quest."}
USUAL = {"A": 3, "M": 5, "FO": 1, "SSDM": 3, "LSM": 2, "D": 3, "G": 1}
# rating key -> (column label, stat for tonight's projection / last 10, help)
RATING_COLS = {
    "goals": ("Goals", "goals", "Goals per game against an average defence"),
    "assists": ("Assists", "assists", "Assists per game against an average defence"),
    "shots": ("Shots", "shots", "Shots per game against an average defence (shots on goal follow)"),
    "ground_balls": ("GB", "ground_balls", "Ground balls per game against an average opponent"),
    "caused_turnovers": ("CT", "caused_turnovers", "Caused turnovers per game against an average opponent"),
    "fo_pct": ("FO win %", "fo_pct", "Faceoff win rate against an average specialist; tonight's matchup is "
                                     "applied on top"),
    "sv_pct": ("Save %", "sv_pct", "Save rate on shots on goal; moves his saves and the goals the opponent scores"),
}
# which ratings each group edits (only the ones that drive that role)
RATING_GROUPS = {
    "Attack & midfield": (("A", "M"), ("goals", "assists", "shots")),
    "Defensive midfield & poles": (("SSDM", "LSM", "D"), ("ground_balls", "caused_turnovers", "goals")),
    "Faceoff": (("FO",), ("fo_pct", "ground_balls")),
    "Goalie": (("G",), ("sv_pct",)),
}
PCT_RATINGS = ("fo_pct", "sv_pct")
RATING_LAB = {k: v[0] for k, v in RATING_COLS.items()}
TEAM_RATING_LAB = {"attack": "attack", "defence": "defence"}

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
.tm-h{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap;margin:6px 0 8px}
.tm-h .n{font-size:1.25rem;font-weight:750;color:var(--ink)}
.tm-k{display:flex;gap:10px;flex-wrap:wrap}
.tm-k div{border:1px solid var(--line);border-radius:10px;padding:5px 12px;background:var(--card);min-width:96px}
.tm-k .l{font-size:.68rem;text-transform:uppercase;letter-spacing:.05em;color:var(--ink2)}
.tm-k .v{font-size:1.1rem;font-weight:700;color:var(--ink);font-variant-numeric:tabular-nums}
.tm-k .v small{font-size:.75rem;font-weight:600;color:var(--ink2);margin-left:4px}
.shape{display:flex;gap:6px;flex-wrap:wrap;margin:2px 0 8px}
.shape span{font-size:.74rem;border:1px solid var(--line);border-radius:999px;padding:2px 9px;color:var(--ink2);
  background:var(--surf);font-variant-numeric:tabular-nums}
.shape span b{color:var(--ink)} .shape span i{font-style:normal;color:var(--ink2)}
.shape span.ok{border-color:var(--green-line);background:var(--green-bg);color:var(--green-ink)}
.shape span.warn{border-color:var(--amber-line);background:var(--amber-bg);color:var(--amber-ink)}
.rg-h{font-size:.95rem;font-weight:700;color:var(--ink);margin:10px 0 2px}
.rg-s{font-size:.78rem;color:var(--ink2);margin:0 0 4px}
</style>"""


def _pkeys(prefix: str) -> list[str]:
    return [k for k in st.session_state if str(k).startswith(prefix)]


def _okey(gid, day: str, team: str) -> str:
    return f"lu_{gid or 'custom-' + day}_{team}"


LU_FIELDS = ("team_id", "players", "goalie", "positions", "off", "dfn", "adj", "team", "ratings")


def _save_lu(gid, day: str, lu: L.Lineup, msg: str, **changes):
    """Save `lu` with fields replaced (always as an override)."""
    new = L.Lineup(**{**{k: getattr(lu, k) for k in LU_FIELDS}, **changes, "source": "override"})
    new.adj = {k: v for k, v in new.adj.items() if not L.adj_is_default(v)}
    neutral = {"margin": 0.0, "pace": 1.0}
    new.team = {k: float(v) for k, v in new.team.items() if v is not None and v != neutral.get(k)}
    new.ratings = {k: v for k, v in new.ratings.items() if v and k in new.players}
    L.save_lineup(gid, day, new)
    for k in _pkeys(_okey(gid, day, lu.team_id)):
        del st.session_state[k]
    st.toast(msg)
    st.rerun()


def _reset_lu(gid, day: str, team: str, msg: str):
    L.clear_lineup(gid, day, team)
    for k in _pkeys(_okey(gid, day, team)):
        del st.session_state[k]
    st.toast(msg)
    st.rerun()


def _role(pos: str) -> tuple[str, str]:
    return ROLE_STAT.get(pos, ("points", "PTS"))


@st.cache_data(max_entries=4, show_spinner=False)
def _recent(day: str, mtime: float) -> pd.DataFrame:
    """Each player's per-game averages over his last 10 PLL games before `day` (+ faceoff and save rates)."""
    h = _hist(day, mtime)
    h = h[h.groupby("player_id").cumcount(ascending=False) < 10]
    cols = [c for c in ("points", "goals", "assists", "shots", "ground_balls", "caused_turnovers", "saves",
                        "faceoffs_won", "faceoffs_lost", "goals_against") if c in h]
    g = h.groupby("player_id")
    out = g[cols].mean()
    out["gp"] = g.size()
    if {"faceoffs_won", "faceoffs_lost"} <= set(h.columns):
        fw, fl = g.faceoffs_won.sum(), g.faceoffs_lost.sum()
        out["fo_pct"] = (fw / (fw + fl)).where(fw + fl >= 20)
    if {"saves", "goals_against"} <= set(h.columns):
        sv, ga = g.saves.sum(), g.goals_against.sum()
        out["sv_pct"] = (sv / (sv + ga)).where(sv + ga >= 50)
    return out


def _fmt_r(k: str, v) -> str:
    if v is None or pd.isna(v):
        return "—"
    return f"{v:.1%}" if k in PCT_RATINGS else f"{v:.2f}"


def _rating_table(lu: L.Lineup, group: tuple, tbl: pd.DataFrame, proj: pd.DataFrame, model,
                  recent: pd.DataFrame) -> pd.DataFrame:
    """One position group: per player his ratings (editable), the model's rating, last 10 and tonight."""
    poss, keys = group
    pj = proj.set_index("player_id") if len(proj) else pd.DataFrame()
    rows = []
    for pid in lu.players:
        pos = lu.positions.get(pid) or (tbl.pos.get(pid, "M") if pid in tbl.index else "M")
        if pos not in poss:
            continue
        base = model.player_ratings(pid, pos)
        mine = lu.ratings.get(pid, {})
        rc = recent.loc[pid] if pid in recent.index else None
        row = {"Pos": pos, "Player": tbl.name.get(pid, pid), "GP": int(base.get("games", 0))}
        for k in keys:
            lab = RATING_COLS[k][0]
            mv = base.get(k, np.nan)
            v = mine.get(k, mv)
            row[lab] = round(float(v) * 100, 1) if k in PCT_RATINGS and pd.notna(v) else (
                round(float(v), 2) if pd.notna(v) else np.nan)
            row[f"{lab} · model"] = _fmt_r(k, mv)
            row[f"{lab} · last 10"] = _fmt_r(k, rc.get(k) if rc is not None else np.nan)
        q = pj.loc[pid] if pid in pj.index else None
        if pos == "G":
            tonight = f"{float(q.saves):.1f} saves" if q is not None and "saves" in q and pd.notna(q.saves) else "—"
        elif pos == "FO":
            tonight = (f"{float(q.fo_pct):.0%} vs opp · {float(q.faceoffs_won):.1f} FOW"
                       if q is not None and "fo_pct" in q and pd.notna(q.get("fo_pct")) else "not taking draws")
        elif q is not None:
            tonight = (f"{q.goals:.2f} G · {q.assists:.2f} A · {q.shots:.1f} S" if pos in ("A", "M")
                       else f"{q.ground_balls:.1f} GB · {q.caused_turnovers:.2f} CT · {q.points:.2f} PTS")
        else:
            tonight = "—"
        row["Tonight"] = tonight
        row["✎"] = "✎" if mine else ""
        row["player_id"], row["_pos"] = pid, pos
        rows.append(row)
    t = pd.DataFrame(rows)
    if len(t):
        lead = RATING_COLS[keys[0]][0]
        t["_o"] = t.Pos.map(POS_ORDER).fillna(9)
        t = t.sort_values(["_o", lead], ascending=[True, False]).drop(columns="_o").reset_index(drop=True)
    return t


def _checks(t: pd.DataFrame) -> list[tuple[str, str]]:
    out = []
    n = len(t)
    pos = t.Pos.value_counts()
    if not 17 <= n <= 21:
        out.append(("amber", f"{n} active (PLL gameday rosters have 19)"))
    if pos.get("G", 0) == 0:
        out.append(("amber", "no goalie active"))
    if pos.get("FO", 0) == 0:
        out.append(("amber", "no faceoff specialist active: draws go to the best available player"))
    hurt = t[t.Inj.isin(["Out", "IR", "Doubtful"])]
    if len(hurt):
        out.append(("amber", "listed Out / IR: " + ", ".join(hurt.Player)))
    return out


def _shape_html(t: pd.DataFrame) -> str:
    counts = t.Pos.value_counts() if len(t) else pd.Series(dtype=int)
    chips = "".join(f"<span class='{'ok' if counts.get(p, 0) == w else 'warn'}'>{p} <b>{counts.get(p, 0)}</b>"
                    f"<i>/{w}</i></span>" for p, w in USUAL.items())
    return f"<div class='shape'>{chips}<span>Active <b>{len(t)}</b><i>/19</i></span></div>"


def _roster_rows(lu: L.Lineup, tbl: pd.DataFrame, proj: pd.DataFrame) -> pd.DataFrame:
    pj = proj.set_index("player_id") if len(proj) else pd.DataFrame()
    rows = []
    for pid in lu.players:
        r = tbl.loc[pid] if pid in tbl.index else None
        pos = lu.positions.get(pid) or (r.pos if r is not None else "M")
        role_s, role_lab = _role(pos)
        q = pj.loc[pid] if pid in pj.index else None
        pv = float(q[role_s]) if q is not None and role_s in q and pd.notna(q[role_s]) else np.nan
        inj = (r.injury if r is not None else "") or ""
        rows.append({"Active": True, "Pos": pos, "Usual": r.pos if r is not None else "",
                     "Player": r["name"] if r is not None else pid, "Inj": INJ_LAB.get(inj, inj),
                     "Tonight": f"{pv:.2f} {role_lab}" if pd.notna(pv) else ("backup" if pos == "G" else "—"),
                     "_k": pv if pd.notna(pv) else -1, "player_id": pid})
    t = pd.DataFrame(rows)
    if t.empty:
        return t
    t["_o"] = t.Pos.map(POS_ORDER).fillna(9)
    return t.sort_values(["_o", "_k"], ascending=[True, False]).drop(columns=["_o", "_k"]).reset_index(drop=True)


def matchup_card(pr: dict, base: dict, hl: L.Lineup, al: L.Lineup) -> str:
    mk, mb = markets(pr), markets(base)
    ph, pa = mk["p_home"], 1 - mk["p_home"]
    changed = base is not pr

    def delta(v, b):
        d = v - b
        if not changed or abs(d) < 0.05:
            return "" if not changed else "<span class='dl eq'>same as the model</span>"
        return f"<span class='dl {'up' if d > 0 else 'dn'}'>{d:+.1f} vs the model</span>"

    src = LINEUP_SOURCE
    dwp = (ph - mb["p_home"]) * 100
    wtxt = f" · {dwp:+.0f} pts" if changed and abs(dwp) >= 0.5 else ""
    return (f"<div class='mu'><div class='side'><span class='nm'>{esc(L.team_name(pr['away']))}</span>"
            f"<span class='src'>{esc(src.get(al.source, al.source))}</span><span class='sc'>{pr['mu_a']:.1f}</span>"
            f"{delta(pr['mu_a'], base['mu_a'])}</div>"
            f"<div class='mid'><div class='wpl'><span>{american(pa) if odds_mode() else f'{pa:.0%}'}</span>"
            f"<span>win probability{wtxt}</span><span>{american(ph) if odds_mode() else f'{ph:.0%}'}</span></div>"
            f"<div class='wp'><span style='width:{pa:.1%};background:{ACT}'></span>"
            f"<span style='width:{ph:.1%};background:{PROJ}'></span></div>"
            f"<div class='tot'>Total {pr['mu_a'] + pr['mu_h']:.1f} · true {american(ph)} home</div></div>"
            f"<div class='side r'><span class='nm'>{esc(L.team_name(pr['home']))}</span>"
            f"<span class='src'>{esc(src.get(hl.source, hl.source))}</span><span class='sc'>{pr['mu_h']:.1f}</span>"
            f"{delta(pr['mu_h'], base['mu_h'])}</div></div>")


def team_header(team: str, lu: L.Lineup, t: pd.DataFrame, score: float, base_score: float, proj: pd.DataFrame):
    d = score - base_score
    badge = ui.pill("Your changes saved", "amber") if lu.source == "override" else ui.pill("Model lineup", "grey")
    fo = proj[proj.Pos == "FO"] if len(proj) else proj
    fo_txt = f"{float(fo.fo_pct.iloc[0]):.0%}" if len(fo) and "fo_pct" in fo and pd.notna(fo.fo_pct.iloc[0]) else "—"
    g = proj[proj.Pos == "G"] if len(proj) else proj
    sv_txt = f"{float(g.saves.iloc[0]):.1f}" if len(g) and "saves" in g and pd.notna(g.saves.iloc[0]) else "—"
    dtxt = f"<small>{d:+.1f} vs model</small>" if abs(d) >= 0.05 else "<small>model</small>"
    st.html(ui.CSS + LINEUP_CSS + f"<div class='tm-h'><span class='n'>{esc(L.team_name(team))} {badge}</span>"
            f"<div class='tm-k'><div><div class='l'>Projected goals</div><div class='v'>{score:.1f}{dtxt}</div></div>"
            f"<div><div class='l'>Faceoff win tonight</div><div class='v'>{fo_txt}</div></div>"
            f"<div><div class='l'>Goalie saves</div><div class='v'>{sv_txt}</div></div></div></div>"
            + _shape_html(t))
    for kind, m_ in _checks(t) if len(t) else []:
        st.markdown(ui.pill("Check", kind) + esc(m_), unsafe_allow_html=True)


def roster_panel(day: str, gid, lu: L.Lineup, tbl: pd.DataFrame, t: pd.DataFrame):
    """Who is active, where he plays, add players, the starting goalie."""
    m, _ = fitted(day)
    team, key = lu.team_id, _okey(gid, day, lu.team_id)
    with st.form(key=f"{key}_form", border=False):
        edited = st.data_editor(
            t, key=f"{key}_table", hide_index=True, width="stretch", height=ui.fit_height(len(t)),
            disabled=["Usual", "Player", "Inj", "Tonight"],
            column_order=["Active", "Pos", "Player", "Usual"] + ([] if len(t) and t.Inj.eq("").all() else ["Inj"])
            + ["Tonight"],
            column_config={
                "Active": st.column_config.CheckboxColumn("✓", width=36, help="Untick to make him inactive tonight"),
                "Pos": st.column_config.SelectboxColumn(
                    "Plays as", options=list(POS_ORDER), required=True, width=90,
                    help="Where he plays tonight (M → A, M ↔ SSDM, LSM ↔ D...). " + POS_HELP),
                "Usual": st.column_config.TextColumn("Usual", width=60, help="Where he has played"),
                "Player": st.column_config.TextColumn("Player", width=170),
                "Inj": st.column_config.TextColumn("Inj", width=60, help="Current-roster injury status"),
                "Tonight": st.column_config.TextColumn("Tonight", width=110,
                                                       help="Role stat: points (A/M), FOW, GB (D, LSM, SSDM), saves"),
                "player_id": None})
        cur = set(t.player_id) if len(t) else set()
        own = tbl[(tbl.current_team == team) & ~tbl.index.isin(cur)].sort_values(["pos", "name"])
        rest = tbl[(tbl.current_team != team) & (tbl.current_team != "") & ~tbl.index.isin(cur)].sort_values("name")
        fa = tbl[(tbl.current_team == "") & ~tbl.index.isin(cur)]
        fa = fa[pd.to_datetime(fa.last_game, errors="coerce").dt.year >= dt.date.today().year - 2].sort_values("name")
        opts = list(own.index) + list(rest.index) + list(fa.index)
        lab = {i: f"{tbl.at[i, 'name']} · {tbl.at[i, 'pos']} · {tbl.at[i, 'current_team'] or 'free agent'}"
               + (f" · {tbl.at[i, 'injury']}" if tbl.at[i, "injury"] else "") for i in opts}
        add = st.multiselect("Add players", opts, format_func=lab.get, key=f"{key}_add",
                             placeholder=f"Search: {L.team_name(team)} roster first, then the league")
        gks = [p for p in (list(t.player_id) if len(t) else []) if tbl.pos.get(p) == "G"]
        gks += [p for p in tbl[(tbl.current_team == team) & (tbl.pos == "G")].index if p not in gks]
        g_opts = [None] + gks

        def glab(i):
            if i is None:
                return "Model picks (most recent starter)"
            return (f"{tbl.name.get(i, i)} · {m._goalie_sv(i):.1%} save rate"
                    + ("" if i in cur else " · not active"))
        goalie = st.radio("Starting goalie", g_opts, index=g_opts.index(lu.goalie) if lu.goalie in g_opts else 0,
                          format_func=glab, key=f"{key}_goalie", horizontal=True)
        saved = st.form_submit_button("Save roster", type="primary", width="stretch", icon=":material/save:")
    hurt = t[t.Inj.isin(["Out", "IR", "Doubtful"])] if len(t) else t
    bench = reset = False
    if len(hurt) or lu.source == "override":
        b1, b2 = st.columns(2)
        if len(hurt):
            bench = b1.button(f"Make injured inactive ({len(hurt)})", key=f"{key}_scr", width="stretch",
                              icon=":material/personal_injury:")
        if lu.source == "override":
            reset = b2.button("Reset to the model", key=f"{key}_reset", width="stretch", icon=":material/restart_alt:")
    if saved:
        keep = edited[edited.Active] if len(edited) else edited
        ids = list(keep.player_id) + [p for p in add if p not in set(keep.player_id)]
        ids += [goalie] if goalie and goalie not in ids else []
        pos = {p: v for p, v in lu.positions.items() if p not in cur}
        for _, r in keep.iterrows():
            nat = tbl.pos.get(r.player_id, r.Pos)
            if r.Pos != nat and (r.Pos == "G") == (nat == "G"):
                pos[r.player_id] = r.Pos
        _save_lu(gid, day, lu, f"Saved {L.team_name(team)} roster", players=ids, goalie=goalie,
                 positions={p: v for p, v in pos.items() if p in ids})
    if bench:
        _save_lu(gid, day, lu, f"{len(hurt)} injured players inactive for {team}",
                 players=[p for p in lu.players if p not in set(hurt.player_id)])
    if reset:
        _reset_lu(gid, day, team, f"{team} back to the model")


def ratings_panel(day: str, gid, lu: L.Lineup, tbl: pd.DataFrame, proj: pd.DataFrame):
    """Player ratings by position group: only the inputs that drive each role are editable."""
    m, _ = fitted(day)
    key = _okey(gid, day, lu.team_id)
    recent = _recent(day, _mtime())
    tables = {}
    with st.form(key=f"{key}_rform", border=False):
        for gname, group in RATING_GROUPS.items():
            t = _rating_table(lu, group, tbl, proj, m, recent)
            if t.empty:
                continue
            keys = group[1]
            st.html(ui.CSS + LINEUP_CSS + f"<div class='rg-h'>{esc(gname)}</div><div class='rg-s'>"
                    + esc(" · ".join(RATING_COLS[k][2] for k in keys[:1])) + "</div>")
            cfg = {"player_id": None, "_pos": None,
                   "Pos": st.column_config.TextColumn(width=52), "Player": st.column_config.TextColumn(width=150),
                   "GP": st.column_config.NumberColumn(width=44, help="PLL games behind his rating (fewer games = "
                                                                      "closer to his position's average)"),
                   "Tonight": st.column_config.TextColumn(width=170, help="Tonight's projection: his ratings after "
                                                                          "the opponent, game context and team score"),
                   "✎": st.column_config.TextColumn("", width=28, help="✎ = you changed his ratings")}
            order = ["Pos", "Player", "GP"]
            for k in keys:
                lab, _, hlp = RATING_COLS[k]
                pct = k in PCT_RATINGS
                cfg[lab] = st.column_config.NumberColumn(
                    lab, help=hlp, width=78, min_value=0.0, max_value=100.0 if pct else 25.0,
                    step=0.5 if pct else 0.05, format="%.1f%%" if pct else "%.2f")
                cfg[f"{lab} · model"] = st.column_config.TextColumn("model", width=64,
                                                                    help=f"The model's {lab} rating")
                cfg[f"{lab} · last 10"] = st.column_config.TextColumn("last 10", width=64,
                                                                      help=f"His {lab} over his last 10 PLL games")
                order += [lab, f"{lab} · model", f"{lab} · last 10"]
            order += ["Tonight", "✎"]
            tables[gname] = (t, st.data_editor(
                t, key=f"{key}_r_{gname}", hide_index=True, width="stretch", height=ui.fit_height(len(t)),
                disabled=[c for c in t.columns if c not in {RATING_COLS[k][0] for k in keys}],
                column_order=order, column_config=cfg), keys)
        go = st.form_submit_button("Save ratings", type="primary", width="stretch", icon=":material/save:")
    st.caption("A rating is the player's level against an average opponent: the model's starting point before "
               "tonight's matchup. Tonight = what the model projects after the opponent, the game context and the "
               "team's projected score. Goals and assists are shared within the team, so raising one player's "
               "scoring rating gives him a bigger share and his teammates a little less; to change how much the "
               "team scores, use Team ratings.")
    if go:
        new = {p: dict(v) for p, v in lu.ratings.items()}
        for gname, (orig, ed, keys) in tables.items():
            o = orig.set_index("player_id")
            for _, r in ed.iterrows():
                pid = r.player_id
                base = m.player_ratings(pid, r._pos)
                for k in keys:
                    lab = RATING_COLS[k][0]
                    v = r[lab]
                    if pd.isna(v):
                        continue
                    v = float(v) / 100 if k in PCT_RATINGS else float(v)
                    was = o.at[pid, lab]
                    was = float(was) / 100 if k in PCT_RATINGS and pd.notna(was) else was
                    if pd.notna(was) and abs(v - float(was)) < 1e-6:
                        continue                               # untouched
                    mv = base.get(k)
                    if mv is not None and abs(v - mv) < (0.0005 if k in PCT_RATINGS else 0.005):
                        new.get(pid, {}).pop(k, None)          # set back to the model's
                    else:
                        new.setdefault(pid, {})[k] = round(v, 4)
        _save_lu(gid, day, lu, f"Saved {L.team_name(lu.team_id)} ratings",
                 ratings={p: v for p, v in new.items() if v})


def team_ratings_panel(day: str, gid, lu: L.Lineup, score: float, model_score: float):
    """Team ratings in goals: attack (scored) and defence (allowed) per game against an average team."""
    m, _ = fitted(day)
    team, key = lu.team_id, _okey(gid, day, lu.team_id)
    base = m.team_ratings(team)
    cur = {k: float(lu.team.get(k, base[k])) for k in ("attack", "defence")}
    with st.form(key=f"{key}_tform", border=False):
        c1, c2 = st.columns(2)
        att = c1.number_input("Attack: goals scored per game", 4.0, 25.0, round(cur["attack"], 2), 0.25,
                              key=f"{key}_att", help="Goals this team scores against an average team at a neutral "
                                                     "site (2-point goals count 2). +1 here is +1 goal tonight.")
        c1.caption(f"Model {base['attack']:.2f}")
        dfn = c2.number_input("Defence: goals allowed per game", 4.0, 25.0, round(cur["defence"], 2), 0.25,
                              key=f"{key}_def", help="Goals this team allows against an average team (lower is "
                                                     "better). −1 here is one goal fewer for the opponent tonight.")
        c2.caption(f"Model {base['defence']:.2f}")
        go = st.form_submit_button("Save team ratings", type="primary", width="stretch", icon=":material/save:")
    st.caption(f"Projected goals tonight {score:.1f} (model {model_score:.1f}). The ratings come from the team's "
               "shot share and its recent scoring and goals allowed; tonight's projection then adds home field and "
               "the opponent's ratings. A league-average team is about 11.8 both ways. The faceoff specialist's and "
               "goalie's ratings are on Player ratings.")
    if go:
        team_d = {k: v for k, v in lu.team.items() if k not in ("attack", "defence", "score")}
        for k, v in (("attack", att), ("defence", dfn)):
            if abs(v - base[k]) > 0.005:
                team_d[k] = float(v)
        _save_lu(gid, day, lu, f"Saved {L.team_name(team)} team ratings", team=team_d)


def _adj_text(v) -> str:
    if not isinstance(v, dict):
        return f"{v:.0%}"
    lab = {"all": "overall", "scoring": "scoring", "shots": "shots", "poss": "GB/CT", "fo": "FO", "saves": "saves"}
    return ", ".join(f"{lab.get(k, k)} {x:.0%}" for k, x in v.items() if abs(x - 1) > 1e-9)


def _changes(lu: L.Lineup, default: L.Lineup, tbl: pd.DataFrame) -> list:
    """(kind, text, field changes that undo it) for each override against the model lineup."""
    if lu.source != "override":
        return []
    nm = lambda p: tbl.name.get(p, p)   # noqa: E731
    out = []
    for p in [p for p in lu.players if p not in default.players]:
        out.append(("Added", nm(p), dict(players=[x for x in lu.players if x != p],
                                          goalie=None if lu.goalie == p else lu.goalie,
                                          ratings={k: v for k, v in lu.ratings.items() if k != p})))
    for p in [p for p in default.players if p not in lu.players]:
        out.append(("Inactive", nm(p), dict(players=lu.players + [p])))
    for p, v in lu.positions.items():
        if v != tbl.pos.get(p, v):
            out.append(("Position", f"{nm(p)}: {tbl.pos.get(p)} → {v}",
                        dict(positions={k: x for k, x in lu.positions.items() if k != p})))
    for p, v in lu.ratings.items():
        txt = ", ".join(f"{RATING_LAB.get(k, k)} {_fmt_r(k, x)}" for k, x in v.items())
        out.append(("Rating", f"{nm(p)}: {txt}", dict(ratings={k: x for k, x in lu.ratings.items() if k != p})))
    for p, v in lu.adj.items():
        if not L.adj_is_default(v):
            out.append(("Older % change", f"{nm(p)}: {_adj_text(v)}",
                        dict(adj={k: x for k, x in lu.adj.items() if k != p})))
    if lu.off != 1:
        out.append(("Older % change", f"offence {(lu.off - 1) * 100:+.0f}%", dict(off=1.0)))
    if lu.dfn != 1:
        out.append(("Older % change", f"defence {(1 - lu.dfn) * 100:+.0f}%", dict(dfn=1.0)))
    lab = {"attack": lambda v: f"attack {v:.2f} goals per game", "defence": lambda v: f"defence {v:.2f} goals "
                                                                                      f"allowed per game",
           "score": lambda v: f"{v:.1f} goals",
           "margin": lambda v: f"{v:+.2f} goals margin", "pace": lambda v: f"pace {(v - 1) * 100:+.0f}%",
           "fo": lambda v: f"{v:.0%} faceoff win rate", "sv": lambda v: f"{v:.1%} save rate"}
    for k, v in lu.team.items():
        kind = "Team rating" if k in ("attack", "defence") else "Older team change"
        out.append((kind, lab.get(k, str)(v), dict(team={a: b for a, b in lu.team.items() if a != k})))
    if lu.goalie is not None:
        out.append(("Goalie", f"{nm(lu.goalie)} starts", dict(goalie=None)))
    return out


def changes_panel(day: str, gid, lu: L.Lineup, default: L.Lineup, tbl: pd.DataFrame):
    key = _okey(gid, day, lu.team_id)
    ch = _changes(lu, default, tbl)
    if not ch:
        st.caption("The model's lineup and ratings, nothing changed.")
    for i, (kind, txt, undo) in enumerate(ch):
        c1, c2 = st.columns([5, 1])
        c1.markdown(ui.pill(kind, "green" if kind == "Added" else "amber") + esc(txt), unsafe_allow_html=True)
        if c2.button("Undo", key=f"{key}_undo_{i}"):
            _save_lu(gid, day, lu, f"Undid: {txt}", **undo)
    if ch and st.button("Reset to the model", key=f"{key}_reset_c", width="stretch"):
        _reset_lu(gid, day, lu.team_id, f"{lu.team_id} back to the model")
    if lu.removed:
        st.caption("Left out of the last game's lineup automatically: "
                   + ", ".join(f"{tbl.name.get(k, k)} ({v})" for k, v in lu.removed.items()))


def _n_changes(lu: L.Lineup, default: L.Lineup, tbl: pd.DataFrame) -> int:
    return len(_changes(lu, default, tbl))


def team_editor(day: str, gid, lu: L.Lineup, default: L.Lineup, tbl: pd.DataFrame, proj: pd.DataFrame,
                score: float, base_score: float):
    t = _roster_rows(lu, tbl, proj)
    team_header(lu.team_id, lu, t, score, base_score, proj)
    tabs = st.tabs(["Roster", "Player ratings", "Team ratings", f"Changes ({_n_changes(lu, default, tbl)})"])
    with tabs[0]:
        roster_panel(day, gid, lu, tbl, t)
    with tabs[1]:
        ratings_panel(day, gid, lu, tbl, proj)
    with tabs[2]:
        team_ratings_panel(day, gid, lu, score, base_score)
    with tabs[3]:
        changes_panel(day, gid, lu, default, tbl)


def _model_base(day: str, gid, home: str, away: str, playoff: bool, hl: L.Lineup, al: L.Lineup, pr: dict,
                n_sims: int) -> dict:
    """The projection with the model's own lineups (pr itself when nothing is overridden)."""
    if hl.source != "override" and al.source != "override":
        return pr
    m, _ = fitted(day)
    hd, ad = L.default_lineup(m, gid, home), L.default_lineup(m, gid, away)
    return _project(day, _lu_key(hd), _lu_key(ad), playoff, n_sims, _mtime())


def page_lineups():
    day = pick_day()
    if no_fit(day):
        return
    gid, home, away, playoff, row = pick_game(day)
    odds_toggle()
    ui.header(f"Lineups · {L.team_name(away)} @ {L.team_name(home)}", kicker=day_kicker(day),
              sub="Who plays and where, the starting goalie, and the player and team ratings the projections are "
                  "built from. Saved changes drive every page and the BOSS file.",
              meta=ui.pill("Saved to: " + ("shared gist" if store.backend() == "gist" else "this machine"), "grey"))
    if store.on_cloud() and store.backend() != "gist":
        st.warning("Saved lineups on Streamlit Cloud need the `gist_id` and `github_token` secrets, "
                   "otherwise they are lost when the app restarts.")
    m, _ = fitted(day)
    hl, al = lineups(day, gid, home, away)
    hd, ad = L.default_lineup(m, gid, home), L.default_lineup(m, gid, away)
    pr, _, _ = project(day, gid, home, away, playoff, n_sims=LINEUP_SIMS)
    base = _model_base(day, gid, home, away, playoff, hl, al, pr, LINEUP_SIMS)
    st.html(ui.CSS + LINEUP_CSS + matchup_card(pr, base, hl, al))
    with st.expander("How lineups and ratings work", icon=":material/help:"):
        st.markdown(OVERRIDE_HELP)
    tbl = players(day)
    side = st.segmented_control(
        "Team", [away, home], default=away, key=f"lu_side_{gid or 'custom-' + day}",
        format_func=lambda t_: f"{L.team_name(t_)} ({'away' if t_ == away else 'home'})"
        + (" ✎" if (hl if t_ == home else al).source == "override" else ""),
        label_visibility="collapsed") or away
    lu, dl = (hl, hd) if side == home else (al, ad)
    score, mscore = (pr["mu_h"], base["mu_h"]) if side == home else (pr["mu_a"], base["mu_a"])
    team_editor(day, gid, lu, dl, tbl, pr["players"][pr["players"].Team == side], score, mscore)


OVERRIDE_HELP = """
**You change the model's inputs, not its answers.** Every projection starts from *ratings*: what a player does
per game against an average opponent, and how good each team is. The model then applies tonight's opponent,
the game context and each team's projected score to turn those ratings into tonight's numbers. Change a rating
and tonight's projection follows, still adjusted for the matchup.

**Roster** who is active (untick to make a player inactive, or add anyone from the league), where each player
plays tonight, and the starting goalie. Players do move: midfielders slide to attack, offensive midfielders run
SSDM shifts and the other way round, LSMs drop to close defence and close defenders pick up a long pole. His
ratings come with him; the new position changes the matchup and context he's judged in.

**Player ratings** grouped by role, and only the ratings that drive that role:
- **Attack & midfield:** goals, assists and shots per game.
- **Defensive midfield & poles:** ground balls, caused turnovers, and goals for the odd transition goal.
- **Faceoff:** win rate against an average specialist (tonight's opponent specialist is applied on top) and GBs.
- **Goalie:** save rate. It moves his saves and how many goals the opponent scores.

Each rating shows the **model**'s value (his history, pulled toward his position's average when he has few games:
see **GP**) and his **last 10** games, so you can judge what's realistic. **Tonight** is the result.
Goals and assists are shared: the team scores what its ratings say, and a higher scoring rating gives that player
a bigger share of it. To make the team score more, change the team ratings.

**Team ratings** in goals, against an average team at a neutral site:
- **Attack:** goals the team scores per game. +1 here is +1 goal for this team tonight.
- **Defence:** goals the team allows per game (lower is better). −1 here is one goal fewer for the opponent.
The model builds them from the team's shot share (the best single predictor of who wins) and its recent scoring
and goals allowed. A league-average team is about 11.8 both ways.

**Saving.** Each tab has its own Save button. **Changes** lists everything with Undo, and **Reset to the model**
clears the team. Changes cover this game only (season-long changes live under Season › Teams) and feed every
page and the BOSS file. Lineups simulates 4,000 times for speed; Game, Slate and BOSS use the full 10,000.
"""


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
    ui.header(f"Trends · {pd.Timestamp(day):%A, %B %d}".replace(" 0", " "), kicker=day_kicker(day),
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
    hot = sk[sk.kind == "Hot"].sort_values("odds") if len(sk) else sk
    if len(hot):
        r = hot.iloc[0]
        a.metric(f"Rarest streak · {r.Player}", f"{r.games} straight {r.streak}",
                 f"usually {r.usual:.0%} · 1 in {1 / max(r.odds, 1e-6):,.0f}", delta_color="off", delta_arrow="off")
    else:
        a.metric("Rarest streak", "—")
    reg = fm[fm.b_points >= TR.REGULAR_PTS] if len(fm) else fm
    if len(reg):
        r = reg.sort_values("heat", ascending=False).iloc[0]
        b.metric(f"Hottest · {r.Player}", f"{r.r_points * r.gp_r:.0f} PTS in {int(r.gp_r)}",
                 f"usually {r.b_points * r.gp_r:.1f} · proj tonight {r.proj_pts:.1f}", delta_color="off", delta_arrow="off")
        r = reg.sort_values("heat").iloc[0]
        c.metric(f"Coldest · {r.Player}", f"{r.r_points * r.gp_r:.0f} PTS in {int(r.gp_r)}",
                 f"usually {r.b_points * r.gp_r:.1f} · proj tonight {r.proj_pts:.1f}", delta_color="off", delta_arrow="off")
    else:
        b.metric("Hottest", "—")
        c.metric("Coldest", "—")
    if len(ms):
        r = ms[ms.stat != "games"].sort_values(["needs", "target"], ascending=[True, False]).head(1)
        if len(r):
            r = r.iloc[0]
            d.metric(f"Milestone · {r.Player}", f"{r.target} PLL {r.stat.replace('_', ' ')}",
                     f"needs {r.needs} · proj {r.proj:.1f}", delta_color="off", delta_arrow="off")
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
                        f"Last {TR.FORM_N} PTS": x.log.map(lambda v: " · ".join(str(v).split())),
                        "PTS now": x.r_points, "PTS usual": x.b_points, "Shots now": x.r_shots,
                        "Shots usual": x.b_shots, "Form": x.heat, "Proj PTS": x.proj_pts, "Why": x.driver}),
                        hide_index=True, width="stretch", column_config={
                            "Player": st.column_config.TextColumn(pinned=True),
                            **{k: st.column_config.NumberColumn(format="%.2f", width="small")
                               for k in ("PTS now", "PTS usual", "Shots now", "Shots usual", "Proj PTS")},
                            "Form": st.column_config.NumberColumn(
                                format="%+.1f", width="small",
                                help="How far his recent games are above (+) or below (−) his usual. ±1 is notable, "
                                     "±2 is rare. A run built on shooting % alone tends to fade; one built on more "
                                     "shots tends to last."),
                            "Proj PTS": st.column_config.NumberColumn(
                                format="%.2f", width="small", help="The model's projection tonight (already weights "
                                                                   "recent games)"),
                            "Why": st.column_config.TextColumn(width="large")})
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
                st.caption(f"Per game. Now = his last {TR.FORM_N} games; usual = the {TR.BASE_N} before those.")
    with tabs[1]:
        if tabs[1].open:
            if sk.empty:
                st.info("No active streaks of note.")
            else:
                for kind, title in (("Hot", "Active streaks"), ("Cold", "Droughts")):
                    x = sk[sk.kind == kind].sort_values("odds")
                    st.markdown(f"#### {title}")
                    if x.empty:
                        st.caption("None of note.")
                        continue
                    lad = pp.set_index("player_id")
                    pr_ = [ge(lad.at[r.player_id, f"{r.stat}_lad"], int(r.k)) if r.player_id in lad.index and
                           f"{r.stat}_lad" in lad.columns else np.nan for r in x.itertuples()]
                    pr_ = np.array(pr_, dtype=float) if kind == "Hot" else 1 - np.array(pr_, dtype=float)
                    t = pd.DataFrame({"Player": x.Player, "Team": x.Team, "Tonight": x.Team.map(tonight),
                                      "Streak": x.streak, "Games": x.games,
                                      "Since": pd.to_datetime(x.since).dt.strftime("%b %d"), "During it": x.during,
                                      "Usual": ((x.usual if kind == "Hot" else 1 - x.usual) * 100).round(0),
                                      "Odds of this run": x.odds.map(lambda v: f"1 in {1 / max(v, 1e-6):,.0f}"),
                                      "Continues tonight": pr_})
                    t, cfg = _pct_cols(t, ["Continues tonight"])
                    cfg["Usual"] = st.column_config.NumberColumn(
                        format="%.0f%%", width="small",
                        help="How often he usually clears (drought: misses) this line: his games before the run, "
                             "shrunk toward his position")
                    st.dataframe(t, hide_index=True, width="stretch", column_config=cfg)
                st.caption(f"Active runs this season that are rare for that player: under {TR.RARE:.0%} likely at his "
                           f"usual rate, so a point streak by someone who scores every game doesn't count. One row "
                           f"per player. Continues tonight = the model's chance he does it again.")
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
# Rest of season in season, the whole next season off season (pll/season.py). Season overrides (team
# strength, roster moves, depth charts, expected games, player ratings) are saved per season in the lineup
# store and feed every tab. One simulation per (as-of date, data version, overrides) is cached.

SEASON_STATS = ["points", "goals", "assists", "two_point_goals", "shots", "shots_on_goal", "ground_balls",
                "caused_turnovers", "turnovers", "faceoffs_won", "saves"]


@st.cache_data(max_entries=8, show_spinner="Simulating the season 10,000 times...")
def _season(as_of: str, mtime: float, ov_json: str):
    from pll import season as S
    m, lock = fitted(as_of)
    with lock:
        return S.season(m, as_of, overrides=json.loads(ov_json))


def season_year(as_of: str) -> int:
    from pll import season as S
    return S.season_schedule(as_of)[0]


def season_ov(year: int) -> dict:
    from pll import season as S
    try:
        return S.load_overrides(year)
    except Exception:          # noqa: BLE001 - the store must never take the page down
        return {}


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


SEASON_SUB = {"standings": "Projected final standings, win totals and where each team finishes",
              "playoffs": "Who makes the playoffs, the likely bracket and each team's title chances",
              "players": "Projected season totals for every player, and who's likely to lead the league",
              "overrides": "Each team's depth chart, games played, goalie starts, roster moves and strength for the season"}


def _season_ctx(page: str):
    """Sidebar (as-of date, overrides switch), the cached simulation and the shared header. None = no fit."""
    odds_toggle()
    today = str(dt.date.today())
    s = schedule()
    reg = s[s.competition_type == "regular"]
    past = sorted(reg[(reg.season == reg.season.max()) & reg.final].date.unique(), reverse=True)
    opts = [today] + [d for d in past if d != today]
    as_of = st.sidebar.selectbox("Projected as of", opts, key="se_asof",
                                 format_func=lambda d: "Today" if d == today else f"{pd.Timestamp(d):%b %d, %Y} (backtest)",
                                 help="Pick a past date to see what the model projected from that morning.")
    if no_fit(as_of):
        return None
    year = season_year(as_of)
    ov = season_ov(year)
    use_ov = True
    if ov and page != "overrides":
        use_ov = st.sidebar.toggle("Apply season overrides", value=True, key="se_use_ov",
                                   help="Turn off to see the model alone, next to your overrides")
    sp = _season(as_of, _mtime(), json.dumps(ov if use_ov else {}, sort_keys=True))
    mode = {"rest of season": f"{len(sp.played)} games played · {len(sp.remaining)} to go",
            "full season (schedule template)": "Preseason projection",
            "complete": "Season complete"}[sp.mode]
    note = ("The schedule isn't out yet, so this uses last season's matchups with today's rosters. "
            if sp.mode.startswith("full") else "")
    n_ov = _n_season_ov(ov)
    meta = fresh() + (ui.pill(f"{n_ov} override{'s' * (n_ov != 1)}" + ("" if use_ov else " · off"),
                              "amber" if use_ov else "grey") if n_ov else "")
    title = {"standings": "Standings", "playoffs": "Playoffs", "players": "Player totals",
             "overrides": "Teams"}[page]
    ui.header(f"{sp.season} {title}", kicker=f"Season · {mode}", sub=note + SEASON_SUB[page] + ".", meta=meta)
    T = sp.teams.copy()
    T["Team"] = T.team.map(L.team_name)
    return sp, T, as_of, year, ov


def _season_metrics(sp, T: pd.DataFrame):
    fav = T.sort_values("champion", ascending=False).iloc[0]
    top_p = sp.players.sort_values("points", ascending=False).iloc[0] if len(sp.players) else None
    a, b, c, d = st.columns(4)
    a.metric("Title favourite", fav.Team, f"{fav.champion:.0%} · true odds {american(fav.champion)}", delta_color="off", delta_arrow="off")
    best = T.iloc[0]
    b.metric("Best projected record", f"{best.Team} {best.proj_w:.1f}-{best.proj_l:.1f}",
             f"{best.w_p10:.0f}–{best.w_p90:.0f} wins in 8 of 10 seasons", delta_color="off", delta_arrow="off")
    bub = T.iloc[(T.playoffs - 0.5).abs().argsort()[:1]].iloc[0]
    c.metric("On the bubble", bub.Team, f"{bub.playoffs:.0%} to make the playoffs", delta_color="off", delta_arrow="off")
    if top_p is not None:
        d.metric("Projected points leader", top_p["name"], f"{top_p.points:.0f} points · {L.team_name(top_p.team)}",
                 delta_color="off", delta_arrow="off")


def page_standings():
    ctx = _season_ctx("standings")
    if ctx:
        sp, T, *_ = ctx
        _season_metrics(sp, T)
        season_regular(sp, T)


def page_playoffs():
    ctx = _season_ctx("playoffs")
    if ctx:
        sp, T, *_ = ctx
        _season_metrics(sp, T)
        season_playoffs(sp, T)


def page_season_players():
    ctx = _season_ctx("players")
    if ctx:
        sp, T, *_ = ctx
        view = st.segmented_control("View", ["Season totals", "League leaders"], default="Season totals",
                                    key="se_pview") or "Season totals"
        if view == "Season totals":
            season_players(sp)
        else:
            season_leaders(sp)




def season_regular(sp, T: pd.DataFrame):
    import altair as alt
    confs = sorted(c for c in T.conference.unique() if c)
    view = st.segmented_control("Group", ["League"] + [c.title() for c in confs], default="League", key="se_group") \
        or "League"
    t = T if view == "League" else T[T.conference == view.lower()]
    show_ = pd.DataFrame({
        "Team": t.Team, "Conf": t.conference.str.title().str[:4], "Now": t.w.astype(str) + "-" + t.l.astype(str),
        "Proj W": t.proj_w, "Proj L": t.proj_l, "Wins 80%": t.w_p10.astype(int).astype(str) + "–" +
        t.w_p90.astype(int).astype(str), "Diff": t.proj_diff.round(0) + 0.0, "Rating": t.rating,
        "Best record": t.first_overall, "Conf. 1 seed": t.get("conf_first", t.bye), "Playoffs": t.playoffs,
        "Worst record": t.last_overall})
    if len(sp.played) == 0:
        show_ = show_.drop(columns="Now")
    show_, cfg = _pct_cols(show_, ["Best record", "Conf. 1 seed", "Playoffs", "Worst record"])
    cfg |= {"Proj W": st.column_config.NumberColumn(format="%.1f", width="small"),
            "Proj L": st.column_config.NumberColumn(format="%.1f", width="small"),
            "Diff": st.column_config.NumberColumn(format="%+.0f", width="small"),
            "Rating": st.column_config.NumberColumn(format="%+.2f", width="small",
                                                    help="Projected margin per game vs an average team, neutral site "
                                                         "(includes season overrides)"),
            "Team": st.column_config.TextColumn(pinned=True, width=120)}
    st.dataframe(show_, hide_index=True, width="stretch", column_config=cfg, height=ui.fit_height(len(show_)))
    st.caption("Ranked by projected wins, then score differential (the PLL's first tiebreakers). 80% range: wins "
               "in 8 of 10 simulated seasons. Each simulated season draws a team-strength shock, because preseason "
               "forecasts of team strength are only loosely right; that is why the odds stay wide.")
    left, right = st.columns(2, gap="large")
    order = T.Team.tolist()
    with left:
        wd = sp.wins_dist.reset_index(names="Wins").melt("Wins", var_name="team", value_name="p")
        wd["Team"] = wd.team.map(L.team_name)
        st.markdown("##### Final win totals")
        st.altair_chart(alt.Chart(wd[wd.p > 0.002]).mark_rect().encode(
            x=alt.X("Wins:O", axis=alt.Axis(labelAngle=0)), y=alt.Y("Team:N", sort=order, title=None),
            color=alt.Color("p:Q", scale=alt.Scale(scheme="blues"), legend=None),
            tooltip=["Team", "Wins", alt.Tooltip("p:Q", format=".1%")]).properties(height=34 * len(order)),
            width="stretch")
    with right:
        sd = sp.seeds.copy()
        sd.index = sd.index.map(L.team_name)
        long = sd.reset_index(names="Team").melt("Team", var_name="Seed", value_name="p")
        st.markdown("##### Final league position")
        st.altair_chart((alt.Chart(long).mark_rect().encode(
            x=alt.X("Seed:O", title="Finish (1 = best record)", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Team:N", sort=order, title=None),
            color=alt.Color("p:Q", scale=alt.Scale(scheme="greens"), legend=None),
            tooltip=["Team", "Seed", alt.Tooltip("p:Q", format=".1%")])
            + alt.Chart(long[long.p >= 0.08]).mark_text(fontSize=10).encode(
                x="Seed:O", y=alt.Y("Team:N", sort=order), text=alt.Text("p:Q", format=".0%")))
            .properties(height=34 * len(order)), width="stretch")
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


def season_playoffs(sp, T: pd.DataFrame):
    confs = sorted(c for c in T.conference.unique() if c)
    t = pd.DataFrame({"Team": T.Team, "Conf": T.conference.str.title().str[:4], "Make playoffs": T.playoffs,
                      "Bye (1 seed)": T.bye, "Reach semis": T.semis, "Reach final": T.final, "Win title": T.champion,
                      "Title | made": T.champion / T.playoffs.where(T.playoffs > 0)})
    t = t.sort_values("Win title", ascending=False)
    t, cfg = _pct_cols(t, ["Make playoffs", "Bye (1 seed)", "Reach semis", "Reach final", "Win title", "Title | made"])
    cfg["Title | made"] = (cfg["Title | made"] if odds_mode() else st.column_config.ProgressColumn(
        "Title if in", format="%.0f%%", min_value=0, max_value=100, width=88,
        help="Chance of winning the title given the team makes the playoffs"))
    cfg["Team"] = st.column_config.TextColumn(pinned=True, width=120)
    st.dataframe(t, hide_index=True, width="stretch", column_config=cfg, height=ui.fit_height(len(t)))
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
                <table><tr><td class="m">1</td><td><b>{esc(s1.Team)}</b></td>
                <td class="r">bye {s1.bye:.0%} · final {s1.final:.0%} · title {s1.champion:.0%}</td></tr>
                <tr><td class="m">2</td><td>{esc(s2.Team)}</td>
                <td class="r">final {s2.final:.0%} · title {s2.champion:.0%}</td></tr>
                <tr><td class="m">3</td><td>{esc(s3.Team)}</td>
                <td class="r">final {s3.final:.0%} · title {s3.champion:.0%}</td></tr></table>
                <div class="s">Quarterfinal: 2 hosts 3. Semifinal: the 1 seed hosts the winner. Conference champions
                meet in the final at a neutral site.</div></div>""")
    st.markdown("##### Head-to-head in a playoff game")
    rp = sp.teams.set_index("team")
    po_adj = {k: v.get("playoff", 0.0) for k, v in (sp.overrides.get("team") or {}).items()}
    r_ = {k: rp.rating[k] + po_adj.get(k, 0.0) for k in rp.index}
    from scipy.stats import norm
    tm = sorted(r_, key=r_.get, reverse=True)
    mat = pd.DataFrame([[norm.cdf((r_[a] - r_[b]) / sp.sigma) if a != b else np.nan for b in tm] for a in tm],
                       index=[L.team_name(x) for x in tm], columns=tm)
    if odds_mode():
        st.dataframe(mat.map(lambda v: american(v) if pd.notna(v) else ""), width="stretch")
    else:
        st.dataframe((mat * 100).round(0).map(lambda v: f"{v:.0f}%" if pd.notna(v) else "—"), width="stretch")
    st.caption("Row team's chance of beating the column team at a neutral site, from each team's rating plus any "
               "playoff-only adjustment (Season › Teams). Home field adds about 0.4 goals.")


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
        "Left": st.column_config.NumberColumn(format="%.1f", width=52,
                                              help="Expected games left (his share of the team's remaining games)"),
        **{SHORT[s]: st.column_config.NumberColumn(format=fmt, width="small") for s in SEASON_STATS}})
    st.caption("Season total = actual so far + the projection for each remaining game he is expected to play. Change "
               "who plays, games, positions and player ratings on Season › Teams.")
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
               "(±25%) for role and health; ties for the lead split the credit.")


# ---- Teams (season overrides)
#
# One page per team for the season: a field view of the depth chart, then tabs to change who is active
# (by position group), games played and ratings, goalie starts, roster moves (sign / trade / release) and
# team strength. Everything saves to the season override record (pll/season.py) and feeds Standings, Playoffs
# and Player totals. Overrides: team {margin, playoff}, moves {pid: team | ""}, depth {team: [ids]},
# games {pid: share}, ratings {pid: {rating: value}} (older: rating {pid: mult}), starts {team: {goalie: share}}.

SOV_CSS = """<style>
.sov-row {display:grid; grid-template-columns: repeat(4, 1fr); gap:10px; margin:2px 0 6px;}
.sov-k {border:1px solid var(--line); border-radius:10px; padding:9px 12px; background:var(--card);}
.sov-k .l {font-size:.72rem; color:var(--ink2); text-transform:uppercase; letter-spacing:.05em;}
.sov-k .v {font-size:1.35rem; font-weight:700; color:var(--ink); font-variant-numeric:tabular-nums;}
.sov-k .d {font-size:.78rem; color:var(--ink2);}
.sov-k .v.up {color:var(--green-ink);} .sov-k .v.dn {color:#c0392b;}
.sov-steps {display:flex; gap:8px; flex-wrap:wrap; font-size:.8rem; color:var(--ink2); margin:0 0 6px;}
.sov-steps b {color:var(--ink);}
</style>"""

# a lacrosse field, attack on the left (the opponent's goal), the team's own goal on the right
FIELD_CSS = """<style>
.fld {position:relative; width:100%; aspect-ratio: 2.15 / 1; border-radius:14px; overflow:hidden;
  background: repeating-linear-gradient(90deg, #3f8f4f 0 9.09%, #3a874a 9.09% 18.18%); border:1px solid #2f6f3c;}
.st-dark .fld {background: repeating-linear-gradient(90deg, #2c6a39 0 9.09%, #286336 9.09% 18.18%);}
.fld .ln {position:absolute; background:rgba(255,255,255,.75);}
.fld .mid {left:50%; top:0; bottom:0; width:2px;}
.fld .rl {left:30%; top:0; bottom:0; width:2px; opacity:.6;} .fld .rr {left:70%; top:0; bottom:0; width:2px; opacity:.6;}
.fld .wing {left:46%; width:8%; height:2px;} .fld .w1 {top:14%;} .fld .w2 {bottom:14%;}
.fld .x {left:calc(50% - 6px); top:calc(50% - 6px); width:12px; height:12px; background:none;
  border:2px solid rgba(255,255,255,.85); transform:rotate(45deg);}
.fld .crease {position:absolute; top:calc(50% - 7%); width:7%; aspect-ratio:1; border:2px solid rgba(255,255,255,.8);
  border-radius:50%;}
.fld .cl {left:9%;} .fld .cr {right:9%;}
.fld .zone {position:absolute; top:6px; font-size:.68rem; letter-spacing:.08em; text-transform:uppercase;
  color:rgba(255,255,255,.85); font-weight:700;}
.fld .p {position:absolute; transform:translate(-50%,-50%); min-width:104px; max-width:132px; background:var(--card);
  border-radius:9px; padding:4px 7px 5px; box-shadow:0 2px 6px rgba(0,0,0,.25); text-align:center; line-height:1.15;}
.fld .p .n {font-size:.76rem; font-weight:700; color:var(--ink); white-space:nowrap; overflow:hidden; text-overflow:ellipsis;}
.fld .p .s {font-size:.68rem; color:var(--ink2); white-space:nowrap;}
.fld .p .pos {display:inline-block; font-size:.6rem; font-weight:700; color:#fff; border-radius:4px; padding:0 4px;
  margin-right:3px; vertical-align:1px;}
.fld .p.part {outline:2px dashed #f0a020;} .fld .p.hurt {outline:2px solid #c0392b;}
.fld-leg {display:flex; gap:14px; flex-wrap:wrap; font-size:.75rem; color:var(--ink2); margin:6px 0 2px;}
.fld-leg i {display:inline-block; width:10px; height:10px; border-radius:3px; margin-right:4px; vertical-align:-1px;}
</style>"""
DEPTH_CSS = """<style>
.dcs {display:flex; gap:8px; flex-wrap:wrap; margin:4px 0 8px;}
.dc {border:1px solid var(--line); border-radius:999px; padding:3px 11px; font-size:.82rem; color:var(--ink);
  background:var(--card); font-variant-numeric:tabular-nums;}
.dc b {margin-right:4px;} .dc i {font-style:normal; color:var(--ink2);}
.dc.ok {background:var(--green-bg); border-color:var(--green-line); color:var(--green-ink);}
.dc.warn {background:var(--amber-bg); border-color:var(--amber-line); color:var(--amber-ink);}
.dc.bad {background:#fdecea; border-color:#f5c6c0; color:#a5281b;}
.st-dark .dc.bad {background:#3a1a17; border-color:#6b2a22; color:#f3a093;}
.dc.tot {margin-left:6px;} .dc.g {color:var(--ink2);}
.dmv {font-size:.8rem; color:var(--ink2); margin:0 0 6px;} .dmv b {color:var(--ink);}
</style>"""
POS_COLOR = {"A": "#d9534f", "M": "#2a78d6", "FO": "#8e44ad", "SSDM": "#16a085", "LSM": "#e67e22", "D": "#34495e",
             "G": "#1d1d1b"}
# where each position group sits on the field (x %, list of y % by slot); attack on the left
FIELD_SPOTS = {"A": (14, [22, 50, 78, 36, 64]), "M": (33, [12, 31, 50, 69, 88, 22, 78]), "FO": (50, [50, 30]),
               "SSDM": (63, [18, 82, 50, 34, 66]), "LSM": (63, [34, 66, 50]), "D": (80, [22, 50, 78, 36, 64]),
               "G": (93, [50, 30, 70])}
ROLE_SEASON = {"A": ("points", "PTS"), "M": ("points", "PTS"), "FO": ("faceoffs_won", "FOW"),
               "SSDM": ("ground_balls", "GB"), "LSM": ("ground_balls", "GB"), "D": ("ground_balls", "GB"),
               "G": ("saves", "SV")}


def field_html(ids: list, tbl: pd.DataFrame, pl: pd.DataFrame, left_t: int, games_: dict, starts_: dict) -> str:
    by = {}
    for p in ids:
        by.setdefault(tbl.pos.get(p, "M"), []).append(p)
    cards = []
    for pos, (x, ys) in FIELD_SPOTS.items():
        grp = by.get(pos, [])
        if pos == "M" and len(grp) > len(ys):
            ys = ys + [41, 59]
        for i, p in enumerate(grp):
            y = ys[i] if i < len(ys) else 50
            xx = x + (6 if i >= len(FIELD_SPOTS[pos][1]) else 0)
            stat, lab = ROLE_SEASON.get(pos, ("points", "PTS"))
            v = pl[stat].get(p, np.nan) if stat in pl else np.nan
            gl = pl.games_left.get(p, np.nan) if "games_left" in pl else np.nan
            share = starts_.get(p, games_.get(p, 1.0))
            inj = tbl.injury.get(p, "")
            cls = "hurt" if inj in ("O", "IR") else ("part" if share < 0.999 else "")
            nm_ = str(tbl.name.get(p, p))
            short = nm_ if len(nm_) <= 16 else nm_.split()[0][0] + ". " + " ".join(nm_.split()[1:])
            sub = (f"{v:.0f} {lab}" if pd.notna(v) else "—") + (f" · {gl:.0f} gp" if pd.notna(gl) else "")
            cards.append(f"<div class='p {cls}' style='left:{xx}%;top:{y}%'><div class='n'>"
                         f"<span class='pos' style='background:{POS_COLOR.get(pos, '#555')}'>{pos}</span>{esc(short)}</div>"
                         f"<div class='s'>{esc(sub)}</div></div>")
    lines = ("<div class='ln mid'></div><div class='ln rl'></div><div class='ln rr'></div><div class='ln wing w1'></div>"
             "<div class='ln wing w2'></div><div class='ln x'></div><div class='crease cl'></div><div class='crease cr'></div>"
             "<div class='zone' style='left:12px'>Attack</div><div class='zone' style='left:calc(50% - 22px)'>Midfield</div>"
             "<div class='zone' style='right:12px'>Defence</div>")
    leg = "".join(f"<span><i style='background:{c}'></i>{k}</span>" for k, c in POS_COLOR.items())
    leg += ("<span><i style='outline:2px dashed #f0a020;background:none'></i>part-time</span>"
            "<span><i style='outline:2px solid #c0392b;background:none'></i>injured</span>")
    return (ui.CSS + FIELD_CSS + f"<div class='fld'>{lines}{''.join(cards)}</div>"
            f"<div class='fld-leg'>{leg}<span>· numbers = projected season total and games</span></div>")


def _n_season_ov(ov: dict) -> int:
    return (sum(len(v) for v in (ov.get("team") or {}).values()) + len(ov.get("moves") or {}) +
            len(ov.get("depth") or {}) + len(ov.get("games") or {}) + len(ov.get("rating") or {}) +
            len(ov.get("starts") or {}) + len(ov.get("positions") or {}) + len(ov.get("ratings") or {}))


def _save_season(year: int, ov: dict, msg: str):
    from pll import season as S
    clean = {k: v for k, v in ov.items() if v}
    S.save_overrides(year, clean)
    for k in _pkeys("sov_"):
        if not k.startswith("sov_team"):
            del st.session_state[k]
    st.toast(msg, icon=":material/check_circle:")
    st.rerun()


def _sgn(v: float, d: int = 2) -> str:
    return "±0" if abs(v) < 0.005 else f"{v:+.{d}f}"


def _team_changes(ov: dict, team: str, tbl: pd.DataFrame) -> int:
    n = len((ov.get("team") or {}).get(team, {})) + int(team in (ov.get("depth") or {})) + \
        int(team in (ov.get("starts") or {}))
    n += sum(1 for p_, to in (ov.get("moves") or {}).items() if to == team or tbl.team_id.get(p_) == team)
    for k in ("games", "rating", "positions", "ratings"):
        n += sum(1 for p_ in (ov.get(k) or {}) if tbl.current_team.get(p_) == team)
    return n


def page_teams():
    ctx = _season_ctx("overrides")
    if not ctx:
        return
    sp, T, as_of, year, ov = ctx
    try:
        teams_body(sp, T, as_of, year, ov)
    except Exception as e:   # noqa: BLE001 - a bad saved override must not take the page down
        st.error(f"Couldn't build this page: {type(e).__name__}: {e}", icon=":material/error:")
        st.caption("Your saved season overrides may be from an older version of the app. Clearing them usually "
                   "fixes it; the model then starts fresh.")
        if st.button("Clear saved season overrides", key="sov_clear_err", icon=":material/delete_sweep:"):
            _save_season(year, {}, "Season overrides cleared")
        with st.expander("Details"):
            st.exception(e)


def teams_body(sp, T: pd.DataFrame, as_of: str, year: int, ov: dict):
    from pll import season as S
    for f_ in ("roster_shift", "offseason", "lineups", "overrides"):   # tolerate a projection from older code
        if not hasattr(sp, f_):
            setattr(sp, f_, {})
    st.html(ui.CSS + SOV_CSS)
    m, _ = fitted(as_of)
    tbl = players(as_of).copy()
    moves = dict(ov.get("moves") or {})
    for p_, to in moves.items():
        if p_ in tbl.index:
            tbl.at[p_, "current_team"] = to
    natural = tbl.pos.to_dict()                      # where he has played; "Plays as" may differ
    for p_, pos_ in (ov.get("positions") or {}).items():
        if p_ in tbl.index and (tbl.at[p_, "pos"] == "G") == (pos_ == "G"):
            tbl.at[p_, "pos"] = pos_
    teams = sorted(sp.teams.team)
    nm = tbl.name.to_dict()
    team_ov = ov.get("team") or {}
    Ti = T.set_index("team")

    c1, c2 = st.columns([1.2, 3])
    team_ = c1.selectbox("Team", teams, format_func=L.team_name, key="sov_team_pick")
    where = "everyone using the app" if store.backend() == "gist" else "this computer"
    c2.markdown(f"<div style='padding-top:30px;font-size:.88rem;color:var(--ink2)'>Changes here feed Standings, "
                f"Playoffs and Player totals for {year}, and are saved for {where}. Single-game changes go on "
                f"<b>Lineups</b>.</div>", unsafe_allow_html=True)
    r = Ti.loc[team_]
    shift = sp.roster_shift.get(team_, 0.0)
    turn = sp.offseason.get(team_, 0.0)
    adj = team_ov.get(team_, {}).get("margin", 0.0)
    n_t = _team_changes(ov, team_, tbl)
    st.html(ui.CSS + SOV_CSS + f"""<div class="sov-row">
        <div class="sov-k"><div class="l">Team rating</div><div class="v {'up' if r.rating > 0 else 'dn'}">{_sgn(r.rating)}</div>
          <div class="d">goals per game vs an average team</div></div>
        <div class="sov-k"><div class="l">Projected record</div><div class="v">{r.proj_w:.1f}-{r.proj_l:.1f}</div>
          <div class="d">{r.w_p10:.0f}–{r.w_p90:.0f} wins in 8 of 10 seasons</div></div>
        <div class="sov-k"><div class="l">Playoffs · title</div><div class="v">{r.playoffs:.0%} · {r.champion:.0%}</div>
          <div class="d">title true odds {american(r.champion)}</div></div>
        <div class="sov-k"><div class="l">Your changes · {n_t}</div><div class="v">{_sgn(shift + adj)}</div>
          <div class="d">roster {_sgn(shift)} · team {_sgn(adj)}{' · offseason moves ' + _sgn(turn) if sp.offseason else ''}</div></div></div>""")

    ids = sp.lineups.get(team_, [])
    pl = sp.players.set_index("player_id")
    left_t = int(r.left) if pd.notna(r.left) else 0
    games_ = ov.get("games") or {}
    starts_ = (ov.get("starts") or {}).get(team_, {})
    st.html(field_html(ids, tbl, pl, left_t, games_, starts_))

    t_depth, t_games, t_gk, t_moves, t_str, t_all, t_league = st.tabs(
        ["Depth chart", "Games & ratings", "Goalies", "Roster moves", "Team strength", f"All changes ({_n_season_ov(ov)})",
         "League overview"])
    roster = tbl[tbl.current_team == team_]
    par = S.player_value(m)
    custom = team_ in (ov.get("depth") or {})

    # ---- depth chart: one board, active / position per player, live position counts
    with t_depth:
        field_pos = [p for p in S.POS_SHAPE if p != "G"]
        pool = [p for p in dict.fromkeys(list(roster.index) + ids) if tbl.pos.get(p) != "G"]
        dkey = f"sov_depth_{team_}"
        base = pd.DataFrame({
            "Active": [p in ids for p in pool],
            "Plays as": [tbl.pos.get(p, "M") for p in pool],
            "Player": [nm.get(p, p) for p in pool],
            "Natural": [natural.get(p, tbl.pos.get(p, "")) for p in pool],
            "Status": [{"O": "Out", "IR": "IR", "D": "Doubtful", "Q": "Questionable"}.get(tbl.injury.get(p, ""), "")
                       for p in pool],
            "Value": [par.get(p, np.nan) for p in pool],
            "Season proj": [(lambda s_, lab_: f"{pl[s_].get(p, np.nan):.0f} {lab_}" if p in ids and s_ in pl and
                             pd.notna(pl[s_].get(p, np.nan)) else "")(*ROLE_SEASON.get(tbl.pos.get(p, "M"), ("points", "PTS")))
                            for p in pool],
            "player_id": pool})
        base["_o"] = base["Plays as"].map(POS_ORDER).fillna(9)
        base = base.sort_values(["Active", "_o", "Value"], ascending=[False, True, False]).drop(columns="_o") \
            .reset_index(drop=True)
        # live state: the editor's pending edits, applied to the base table (no form, so the counts update as you go)
        cur = base.copy()
        for i, chg in (st.session_state.get(dkey, {}) or {}).get("edited_rows", {}).items():
            for c, v in chg.items():
                if int(i) < len(cur) and c in cur:
                    cur.at[int(i), c] = v
        active = cur[cur.Active]
        counts = active["Plays as"].value_counts().to_dict()
        chips = []
        for pos in field_pos:
            n, want = counts.get(pos, 0), S.POS_SHAPE[pos]
            kind = "ok" if n == want else ("warn" if abs(n - want) == 1 else "bad")
            chips.append(f"<span class='dc {kind}'><b>{pos}</b> {n}<i>/{want}</i></span>")
        n_sk = len(active)
        tot_kind = "ok" if n_sk == 17 else ("warn" if abs(n_sk - 17) <= 1 else "bad")
        moved = cur[cur.Active & (cur["Plays as"] != cur.Natural)]
        src_lab = "Your depth chart" if custom else "Model's depth chart"
        st.html(ui.CSS + DEPTH_CSS + f"<div class='dcs'>{''.join(chips)}<span class='dc {tot_kind} tot'><b>Field players</b> "
                f"{n_sk}<i>/17</i></span><span class='dc g'><b>+ 2 G</b> set on Goalies</span><span class='dc g'>{src_lab}</span></div>"
                + ("<div class='dmv'>Out of position: " + ", ".join(
                    f"{esc(x.Player)} <b>{esc(x.Natural)}→{esc(x['Plays as'])}</b>" for _, x in moved.iterrows())
                   + "</div>" if len(moved) else ""))
        ed = st.data_editor(
            base, key=dkey, hide_index=True, width="stretch", height=min(760, ui.fit_height(len(base))),
            disabled=["Player", "Natural", "Status", "Value", "Season proj"],
            column_config={
                "player_id": None,
                "Active": st.column_config.CheckboxColumn("Active", width=62,
                                                          help="On the active gameday roster for the remaining games"),
                "Plays as": st.column_config.SelectboxColumn(
                    "Plays as", options=field_pos, required=True, width=95,
                    help="The position he plays this season. Common moves: M ↔ A, offensive M ↔ SSDM, LSM ↔ D. "
                         "His own stats still lead; the position changes who he's compared with and his role."),
                "Player": st.column_config.TextColumn(width=170),
                "Natural": st.column_config.TextColumn("Usual pos", width=80, help="Where he has played"),
                "Status": st.column_config.TextColumn(width=95),
                "Value": st.column_config.NumberColumn(format="%+.2f", width=70,
                                                       help="Career goals of margin per game above a replacement player"),
                "Season proj": st.column_config.TextColumn(width=95, help="Projected season total (active players)")})
        b1, b2 = st.columns([3, 1])
        go = b1.button("Save depth chart", type="primary", width="stretch", icon=":material/save:", key=f"sov_dsave_{team_}")
        rs = b2.button("Back to the model's", width="stretch", icon=":material/restart_alt:", key=f"sov_dreset_{team_}")
        st.caption("Tick who is active and pick the position each player plays. The chips above count the active "
                   "field players against a usual gameday roster (A 3 · M 5 · FO 1 · SSDM 3 · LSM 2 · D 3, plus 2 "
                   "goalies = 19). Moving a player changes "
                   "his role, not his talent: a midfielder at attack keeps his own scoring rate, nudged toward attack "
                   "norms, and more so the fewer games he has played.")
        if go:
            keep = ed[ed.Active]
            gks = [p for p in ids if tbl.pos.get(p) == "G"]
            new = json.loads(json.dumps(ov))
            new.setdefault("depth", {})[team_] = list(keep.player_id) + gks
            pos_new = {k: v for k, v in (new.get("positions") or {}).items() if k not in set(ed.player_id)}
            for _, x in ed.iterrows():
                if x["Plays as"] != natural.get(x.player_id, x.Natural):
                    pos_new[x.player_id] = x["Plays as"]
            new["positions"] = pos_new
            st.session_state.pop(dkey, None)
            _save_season(year, new, f"Saved {L.team_name(team_)} depth chart ({len(keep)} field players)")
        if rs:
            new = json.loads(json.dumps(ov))
            new["depth"] = {k: v for k, v in (new.get("depth") or {}).items() if k != team_}
            new["positions"] = {k: v for k, v in (new.get("positions") or {}).items() if k not in set(pool)}
            st.session_state.pop(dkey, None)
            _save_season(year, new, f"{L.team_name(team_)} depth chart back to the model's")

    # ---- games played and season ratings, grouped by role
    with t_games:
        sk = [p for p in ids if tbl.pos.get(p) != "G"]
        rating_ = ov.get("rating") or {}                 # older % ratings (still applied, listed under All changes)
        sr = {p: dict(v) for p, v in (ov.get("ratings") or {}).items()}
        recent = _recent(as_of, _mtime())
        st.caption(f"**Games** = how many of the {left_t} remaining games he plays (injury, rest, a late signing); "
                   "the best healthy bench player at his position covers the rest. **Ratings** are his level per game "
                   "against an average opponent, the model's starting point for every game; each game still applies "
                   "the opponent and context. Goals and assists are shared within the team, so a higher scoring "
                   "rating means a bigger share; the team's strength is on Team strength.")
        season_lu = L.Lineup(team_, list(ids), positions={p: tbl.pos.get(p, "M") for p in ids}, ratings=sr)
        edits = {}
        with st.form("sov_games"):
            gtab = pd.DataFrame({"Pos": [tbl.pos.get(p, "") for p in sk], "Player": [nm.get(p, p) for p in sk],
                                 "Status": [{"O": "Out", "IR": "IR", "D": "Doubtful", "Q": "Questionable"}.get(
                                     tbl.injury.get(p, ""), "") for p in sk],
                                 "Games": [round(games_.get(p, 1.0) * left_t) for p in sk], "player_id": sk})
            gtab["_o"] = gtab.Pos.map(POS_ORDER).fillna(9)
            gtab = gtab.sort_values("_o").drop(columns="_o").reset_index(drop=True)
            st.markdown("**Games played**")
            ged = st.data_editor(gtab, key="sov_gp", hide_index=True, width="stretch",
                                 height=min(420, ui.fit_height(len(gtab))), disabled=["Pos", "Player", "Status"],
                                 column_config={"player_id": None, "Pos": st.column_config.TextColumn(width=52),
                                                "Games": st.column_config.NumberColumn(
                                                    min_value=0, max_value=max(left_t, 1), step=1, format="%d",
                                                    width=80)})
            for gname, group in RATING_GROUPS.items():
                t = _rating_table(season_lu, group, tbl, pd.DataFrame(), m, recent).drop(columns=["Tonight"])
                if t.empty:
                    continue
                keys = group[1]
                st.markdown(f"**{gname}**")
                cfg = {"player_id": None, "_pos": None, "Pos": st.column_config.TextColumn(width=52),
                       "Player": st.column_config.TextColumn(width=150), "GP": st.column_config.NumberColumn(width=44),
                       "✎": st.column_config.TextColumn("", width=28)}
                for k in keys:
                    lab, _, hlp = RATING_COLS[k]
                    pct = k in PCT_RATINGS
                    cfg[lab] = st.column_config.NumberColumn(lab, help=hlp, width=78, min_value=0.0,
                                                             max_value=100.0 if pct else 25.0,
                                                             step=0.5 if pct else 0.05,
                                                             format="%.1f%%" if pct else "%.2f")
                    cfg[f"{lab} · model"] = st.column_config.TextColumn("model", width=64)
                    cfg[f"{lab} · last 10"] = st.column_config.TextColumn("last 10", width=64)
                edits[gname] = (t, st.data_editor(
                    t, key=f"sov_r_{gname}", hide_index=True, width="stretch", height=ui.fit_height(len(t)),
                    disabled=[c for c in t.columns if c not in {RATING_COLS[k][0] for k in keys}],
                    column_config=cfg), keys)
            b1, b2 = st.columns([3, 1])
            go = b1.form_submit_button("Save games & ratings", type="primary", width="stretch", icon=":material/save:")
            rs = b2.form_submit_button("Back to the model's", width="stretch", icon=":material/restart_alt:")
        if go:
            g2 = {k: v for k, v in games_.items() if k not in sk}
            for _, x in ged.iterrows():
                if left_t and x.Games < left_t:
                    g2[x.player_id] = round(float(x.Games) / left_t, 3)
            for gname, (orig, ed, keys) in edits.items():
                o = orig.set_index("player_id")
                for _, r_ in ed.iterrows():
                    pid = r_.player_id
                    base_r = m.player_ratings(pid, r_._pos)
                    for k in keys:
                        lab = RATING_COLS[k][0]
                        if pd.isna(r_[lab]):
                            continue
                        v = float(r_[lab]) / 100 if k in PCT_RATINGS else float(r_[lab])
                        was = o.at[pid, lab]
                        was = float(was) / 100 if k in PCT_RATINGS and pd.notna(was) else was
                        if pd.notna(was) and abs(v - float(was)) < 1e-6:
                            continue
                        mv = base_r.get(k)
                        if mv is not None and abs(v - mv) < (0.0005 if k in PCT_RATINGS else 0.005):
                            sr.get(pid, {}).pop(k, None)
                        else:
                            sr.setdefault(pid, {})[k] = round(v, 4)
            _save_season(year, {**ov, "games": g2, "ratings": {k: v for k, v in sr.items() if v}},
                         f"Saved {L.team_name(team_)} games & ratings")
        if rs:
            mine = set(sk) | set(ids)
            _save_season(year, {**ov, "games": {k: v for k, v in games_.items() if k not in mine},
                                "ratings": {k: v for k, v in sr.items() if k not in mine},
                                "rating": {k: v for k, v in rating_.items() if k not in mine}},
                         f"{L.team_name(team_)} games & ratings back to the model's")

    # ---- goalie starts
    with t_gk:
        gk_all = list(roster[roster.pos == "G"].index)
        gk_all += [p for p in ids if tbl.pos.get(p) == "G" and p not in gk_all]
        starter = next((p for p in ids if tbl.pos.get(p) == "G"), None)
        cur = starts_ or ({starter: 1.0} if starter else {})
        st.caption(f"Split the remaining {left_t} starts between the goalies. Each goalie's saves follow his starts, "
                   "and the goals the team allows follow each one's save rate.")
        with st.form("sov_gk"):
            vals = {}
            cols = st.columns(max(len(gk_all), 1))
            for c, g in zip(cols, gk_all):
                sv = m._goalie_sv(g)
                inj = {"O": " · Out", "IR": " · IR"}.get(tbl.injury.get(g, ""), "")
                vals[g] = c.number_input(f"{nm.get(g, g)}{inj}", 0, max(left_t, 1), int(round(cur.get(g, 0.0) * left_t)),
                                         1, key=f"sov_gs_{team_}_{g}", help=f"Projected save rate {sv:.1%}")
                c.caption(f"{sv:.1%} save rate · {pl.saves.get(g, 0) if 'saves' in pl else 0:.0f} proj saves")
            b1, b2 = st.columns([3, 1])
            go = b1.form_submit_button("Save goalie starts", type="primary", width="stretch", icon=":material/save:")
            rs = b2.form_submit_button("Back to the model's", width="stretch", icon=":material/restart_alt:")
        tot = sum(vals.values())
        if tot and tot != left_t:
            st.caption(f"Starts add up to {tot}; they're used as shares of the {left_t} games.")
        if go:
            if tot == 0:
                st.warning("Give at least one goalie some starts.")
            else:
                new = json.loads(json.dumps(ov))
                new.setdefault("starts", {})[team_] = {g: round(v / tot, 4) for g, v in vals.items() if v > 0}
                _save_season(year, new, f"Saved {L.team_name(team_)} goalie starts")
        if rs:
            new = json.loads(json.dumps(ov))
            new["starts"] = {k: v for k, v in (new.get("starts") or {}).items() if k != team_}
            _save_season(year, new, f"{L.team_name(team_)} goalie starts back to the model's")

    # ---- signings, trades, releases
    with t_moves:
        c1, c2 = st.columns(2, gap="large")
        with c1:
            st.markdown(f"**Add to {L.team_name(team_)}**")
            src = st.segmented_control("From", ["Free agents", "Other teams"], default="Free agents", key="sov_src") \
                or "Free agents"
            pool_ = tbl[(tbl.current_team == "") if src == "Free agents" else
                        (tbl.current_team != team_) & (tbl.current_team != "")].copy()
            pool_["last"] = pd.to_datetime(pool_.last_game, errors="coerce")
            if src == "Free agents":
                pool_ = pool_[pool_["last"].dt.year >= pool_["last"].dt.year.max() - 2]
            pool_["val"] = pool_.index.map(lambda p: par.get(p, -9))
            pool_ = pool_.sort_values("val", ascending=False)
            lab = {f"{x['name']} · {x.pos} · " + (L.team_name(x.current_team) if x.current_team else
                                                  f"last played {x['last']:%Y}" if pd.notna(x["last"]) else "no PLL games")
                   + (f" · value {x.val:+.2f}" if x.val > -9 else ""): i for i, x in pool_.iterrows()}
            with st.form("sov_add"):
                pick = st.selectbox("Player", list(lab), index=None, placeholder="Search by name", key="sov_who")
                go = st.form_submit_button(f"Add to {team_}", type="primary", width="stretch", icon=":material/person_add:")
            st.caption("Free agents = played in the last three seasons and not on a current roster, best value first. "
                       "He joins the depth chart if he's among the best at his position.")
            if go and pick:
                who = lab[pick]
                _save_season(year, {**ov, "moves": {**moves, who: team_}}, f"{nm.get(who, who)} → {L.team_name(team_)}")
        with c2:
            st.markdown(f"**Remove from {L.team_name(team_)}**")
            mine = tbl[tbl.current_team == team_].sort_values(["pos", "name"])
            rl = {f"{x['name']} · {x.pos}": i for i, x in mine.iterrows()}
            with st.form("sov_rel"):
                pick = st.selectbox("Player", list(rl), index=None, placeholder="Search by name", key="sov_rel_who")
                why = st.radio("Reason", ["Out for the season", "Released / retired"], horizontal=True, key="sov_why")
                go = st.form_submit_button("Remove for the season", width="stretch", icon=":material/person_remove:")
            st.caption("To trade him, pick the other team at the top and add him from Other teams.")
            if go and pick:
                who = rl[pick]
                _save_season(year, {**ov, "moves": {**moves, who: ""}}, f"{nm.get(who, who)}: {why.lower()}")
        mv = {p_: to for p_, to in moves.items() if to == team_ or tbl.team_id.get(p_) == team_}
        if mv:
            st.markdown("**Moves involving this team**")
            for p_, to in mv.items():
                a, b = st.columns([5, 1])
                a.markdown(f"{esc(nm.get(p_, p_))} → **{esc(L.team_name(to) if to else 'out for the season')}**")
                if b.button("Undo", key=f"sov_unmove_{p_}", icon=":material/undo:"):
                    _save_season(year, {**ov, "moves": {k: v for k, v in moves.items() if k != p_}}, "Move undone")
        with st.expander(f"Full {L.team_name(team_)} roster ({len(roster)})"):
            rr = roster.assign(_o=roster.pos.map(POS_ORDER).fillna(9)).sort_values(["_o", "name"])
            st.dataframe(pd.DataFrame({
                "Player": rr.name, "Pos": rr.pos, "Active": ["✓" if p in ids else "" for p in rr.index],
                "Status": rr.injury.map({"O": "Out", "IR": "IR", "D": "Doubtful", "Q": "Questionable"}).fillna(""),
                "Value": [par.get(p, np.nan) for p in rr.index]}), hide_index=True, width="stretch",
                column_config={"Value": st.column_config.NumberColumn(format="%+.2f")})

    # ---- team strength
    with t_str:
        cur = team_ov.get(team_, {})
        st.markdown(f"For what the model can't see about **{L.team_name(team_)}**: a coaching change, a new system, "
                    "chemistry. Roster changes already move the rating, so don't count them twice.")
        with st.form("sov_strength"):
            a, b = st.columns(2, gap="large")
            mg = a.slider("Regular season (goals per game)", -3.0, 3.0, float(cur.get("margin", 0.0)), 0.25,
                          key=f"sov_team_m_{team_}", help="+1 is roughly one more win over a 10-game season")
            po = b.slider("Playoffs only, extra (goals per game)", -3.0, 3.0, float(cur.get("playoff", 0.0)), 0.25,
                          key=f"sov_team_p_{team_}", help="On top of the regular-season change, playoff games only")
            go = st.form_submit_button("Save team strength", type="primary", width="stretch", icon=":material/save:")
        base = r.rating - adj
        st.caption(f"Rating without your team adjustment: {_sgn(base)}. With these settings: {_sgn(base + mg)} in the "
                   f"regular season, {_sgn(base + mg + po)} in the playoffs.")
        if go:
            t2 = {k: v for k, v in (("margin", mg), ("playoff", po)) if abs(v) > 1e-9}
            new = {**team_ov}
            if t2:
                new[team_] = t2
            else:
                new.pop(team_, None)
            _save_season(year, {**ov, "team": new}, f"Saved {L.team_name(team_)} team strength")

    # ---- everything saved
    with t_all:
        items = []
        for t, v in team_ov.items():
            for k, x in v.items():
                items.append(("Team", f"{L.team_name(t)}: {'playoffs' if k == 'playoff' else 'regular season'} "
                                      f"{x:+.2f} goals a game", ("team", t, k)))
        for p_, to in moves.items():
            items.append(("Move", f"{nm.get(p_, p_)} → {L.team_name(to) if to else 'out for the season'}", ("moves", p_)))
        for t, d_ in (ov.get("depth") or {}).items():
            items.append(("Depth", f"{L.team_name(t)}: custom depth chart ({len(d_)} active)", ("depth", t)))
        for t, sp_ in (ov.get("starts") or {}).items():
            items.append(("Goalies", f"{L.team_name(t)}: " + ", ".join(f"{nm.get(g, g)} {v:.0%}" for g, v in sp_.items()),
                          ("starts", t)))
        for p_, pos_ in (ov.get("positions") or {}).items():
            items.append(("Position", f"{nm.get(p_, p_)} plays {LONG_POS.get(pos_, pos_)} "
                                      f"(usually {LONG_POS.get(natural.get(p_, ''), natural.get(p_, ''))})", ("positions", p_)))
        for p_, f in (ov.get("games") or {}).items():
            items.append(("Games", f"{nm.get(p_, p_)} plays {f:.0%} of remaining games", ("games", p_)))
        for p_, v_ in (ov.get("ratings") or {}).items():
            items.append(("Rating", f"{nm.get(p_, p_)}: " + ", ".join(f"{RATING_LAB.get(k, k)} {_fmt_r(k, x)}"
                                                                      for k, x in v_.items()), ("ratings", p_)))
        for p_, f in (ov.get("rating") or {}).items():
            items.append(("Older % change", f"{nm.get(p_, p_)} at {f:.0%}", ("rating", p_)))
        if not items:
            st.info("No season overrides yet. Everything is the model.", icon=":material/info:")
        for i, (kind, txt, ref) in enumerate(items):
            a, b = st.columns([6, 1])
            a.markdown(ui.pill(kind, "amber") + esc(txt), unsafe_allow_html=True)
            if b.button("Undo", key=f"sov_undo_{i}", icon=":material/undo:"):
                new = json.loads(json.dumps(ov))
                if ref[0] == "team":
                    new["team"][ref[1]].pop(ref[2], None)
                    if not new["team"][ref[1]]:
                        new["team"].pop(ref[1])
                else:
                    new[ref[0]].pop(ref[1], None)
                _save_season(year, new, f"Removed: {txt}")
        if items and st.button("Clear all season overrides", key="sov_clear", width="stretch",
                               icon=":material/delete_sweep:"):
            _save_season(year, {}, "Season overrides cleared")

    # ---- league overview
    with t_league:
        over = pd.DataFrame({
            "Team": [L.team_name(t) for t in teams], "Rating": [Ti.rating.get(t, np.nan) for t in teams],
            "Offseason moves": [sp.offseason.get(t, 0.0) for t in teams],
            "Your roster": [sp.roster_shift.get(t, 0.0) for t in teams],
            "Your team adj.": [team_ov.get(t, {}).get("margin", 0.0) for t in teams],
            "Proj W": [Ti.proj_w.get(t, np.nan) for t in teams], "Playoffs": [Ti.playoffs.get(t, np.nan) for t in teams],
            "Changes": [_team_changes(ov, t, tbl) for t in teams]}).sort_values("Rating", ascending=False)
        if not sp.offseason:
            over = over.drop(columns="Offseason moves")
        over, cfg = _pct_cols(over, ["Playoffs"])
        cfg |= {c: st.column_config.NumberColumn(format="%+.2f", width="small")
                for c in ("Rating", "Offseason moves", "Your roster", "Your team adj.")}
        cfg |= {"Proj W": st.column_config.NumberColumn(format="%.1f", width="small"),
                "Team": st.column_config.TextColumn(pinned=True, width=120)}
        st.dataframe(over, hide_index=True, width="stretch", height=ui.fit_height(len(over)), column_config=cfg)
        st.caption("Goals of margin per game vs an average team. Rating = the model (last season's results) + "
                   "offseason moves (players who left or joined, automatic) + your roster changes + your team adjustment.")


LONG_POS = {"A": "Attack", "M": "Midfield", "FO": "Faceoff", "SSDM": "SSDM", "LSM": "LSM", "D": "Defence", "G": "Goalie"}


# ---------------------------------------------------------------- Player
#
# One player in depth, like the NHL / NBA tools: the matchup projection on the chosen date (tiles, projection
# vs his averages, prop lines with true odds and hit rates, game log against a line), then his season
# projection (so far + rest, games left, leader odds) and his history.

PLAYER_STATS = {"A": ["points", "goals", "assists", "two_point_goals", "shots", "shots_on_goal", "ground_balls", "turnovers"],
                "M": ["points", "goals", "assists", "two_point_goals", "shots", "shots_on_goal", "ground_balls", "turnovers"],
                "FO": ["faceoffs_won", "ground_balls", "points", "goals", "assists", "shots", "turnovers"],
                "SSDM": ["ground_balls", "caused_turnovers", "points", "goals", "shots", "turnovers"],
                "LSM": ["ground_balls", "caused_turnovers", "points", "goals", "shots", "turnovers"],
                "D": ["ground_balls", "caused_turnovers", "turnovers", "points", "shots"],
                "G": ["saves", "ground_balls"]}


@st.cache_data(show_spinner=False)
def _roster_card(mtime: float) -> pd.DataFrame:
    f = L.REF / "current_rosters.csv"
    if not f.exists():
        return pd.DataFrame()
    c = pd.read_csv(f)
    c["player_id"] = c.Official_ID.map(L.pid)
    return c.drop_duplicates("player_id").set_index("player_id")


def page_player():
    day = pick_day()
    odds_toggle()
    if no_fit(day):
        return
    games = schedule()
    games = games[games.date == day]
    tbl = players(day)
    slate = pd.DataFrame()
    if len(games):
        slate = pd.concat([project(day, r.game_id, r.home_team_id, r.away_team_id, r.competition_type == "post")[0]
                           ["players"].assign(game_id=r.game_id, home=r.home_team_id, away=r.away_team_id)
                           for r in games.itertuples()], ignore_index=True)
    on_slate = list(slate.sort_values(["Team", "Pos"]).player_id) if len(slate) else []
    rest = tbl[(tbl.current_team != "") & ~tbl.index.isin(on_slate)].sort_values("name").index.tolist()
    opts = on_slate + rest
    if not opts:
        st.info("No players to show.")
        return
    lab = {p: f"{tbl.name.get(p, p)} · {tbl.pos.get(p, '')} · {tbl.current_team.get(p, '') or 'free agent'}"
           + ("" if p in on_slate else " · no game") for p in opts}
    default = slate.sort_values("points", ascending=False).player_id.iloc[0] if len(slate) else opts[0]
    pid = st.sidebar.selectbox("Player", opts, index=opts.index(st.session_state.get("pl_pid", default))
                               if st.session_state.get("pl_pid", default) in opts else 0,
                               format_func=lab.get, help="Players in the date's games first; type to search")
    st.session_state["pl_pid"] = pid
    _, _, P = _data(_mtime())
    h = P[(P.player_id.astype(str) == pid) & (P.date < pd.Timestamp(day))].sort_values("date")
    card = _roster_card(_mtime())
    me = card.loc[pid] if pid in card.index else None
    pos = tbl.pos.get(pid, "M")
    team = tbl.current_team.get(pid, "") or tbl.team_id.get(pid, "")
    row = slate[slate.player_id == pid].iloc[0] if pid in on_slate else None

    # ---- header: one card (photo, name, bio line, matchup tiles), not two loose columns
    bits = [f"#{me['Jersey']}" if me is not None and pd.notna(me.get("Jersey")) else None,
            L.team_name(team) if team else "Free agent", LONG_POS.get(pos, pos),
            f"age {int(me['Age'])}" if me is not None and pd.notna(me.get("Age")) else None,
            str(me["College"]) if me is not None and isinstance(me.get("College"), str) else None]
    n_season = int((h.season == h.season.max()).sum()) if len(h) else 0
    tiles = []
    if row is not None:
        opp = row.away if row.Team == row.home else row.home
        where = "vs" if row.Team == row.home else "@"
        tiles.append((f"{pd.Timestamp(day):%a %b %d}", f"{where} {L.team_name(opp)}", ""))
    else:
        tiles.append((f"{pd.Timestamp(day):%a %b %d}", "No game", "season projection below"))
    tiles.append(("PLL games", str(len(h)), f"{n_season} this season" if len(h) else ""))
    if tbl.injury.get(pid):
        tiles.append(("Injury", str(tbl.injury.get(pid)), ""))
    photo = me.get("Image_URL") if me is not None else None
    ui.player_header(tbl.name.get(pid, pid), " · ".join(b for b in bits if b), photo, tiles)


    stats = [s for s in PLAYER_STATS.get(pos, PLAYER_STATS["M"]) if s in P.columns]
    cur_season = int(P.season.max()) if len(P) else 0
    # ---- matchup
    if row is not None:
        st.markdown("#### Matchup projection")
        tiles = [s for s in stats if s in row.index and pd.notna(row[s])][:6]
        for c, s in zip(st.columns(len(tiles) or 1), tiles):
            c.metric(LONG[s], f"{row[s]:.2f}" if s != "saves" else f"{row[s]:.1f}")
        if pos == "FO" and pd.notna(row.get("fo_pct", np.nan)):
            st.caption(f"Projected faceoff win rate tonight: {row.fo_pct:.1%} against {L.team_name(opp)}'s specialist.")
        windows = [("Last 5", h.tail(5)), ("This season", h[h.season == cur_season]),
                   ("Last season", h[h.season == cur_season - 1]), ("Career", h), (f"vs {opp}", h[h.opponent_team_id == opp])]
        comp = pd.DataFrame({"Tonight": [row.get(s, np.nan) for s in stats],
                             **{f"{w} ({len(x)})": [pd.to_numeric(x[s], errors="coerce").mean() if len(x) else np.nan
                                                    for s in stats] for w, x in windows}},
                            index=[LONG[s] for s in stats])
        st.dataframe(comp, width="stretch", height=ui.fit_height(len(comp)),
                     column_config={c: st.column_config.NumberColumn(format="%.2f") for c in comp.columns})
        st.caption("Per-game averages; the number in brackets is games in each window.")

        st.markdown("#### Prop lines and hit rates")
        rows = []
        for s in stats:
            lad = row.get(f"{s}_lad")
            if not isinstance(lad, list):
                continue
            line = PR.balanced_line(lad)
            for ln in sorted({line - 1, line, line + 1}):
                if ln < 0.5:
                    continue
                po = PR.p_over(lad, ln) or 0.0
                if ln != line and not 0.04 < po < 0.96:
                    continue
                k = int(ln + 0.5)
                d = {"Line": f"o{ln:g} {LONG[s]}" + (" · balanced" if ln == line else ""), "Model over": po,
                     "Over": american(po), "Under": american(1 - po)}
                for w, x in windows:
                    v = pd.to_numeric(x[s], errors="coerce").dropna() if len(x) else pd.Series(dtype=float)
                    d[w] = (v >= k).mean() if len(v) else np.nan
                rows.append(d)
        if rows:
            hr = pd.DataFrame(rows)
            pc = ["Model over"] + [w for w, _ in windows]
            hr[pc] = (hr[pc] * 100).round()
            st.dataframe(hr, hide_index=True, width="stretch", height=ui.fit_height(len(hr)), column_config={
                "Line": st.column_config.TextColumn(pinned=True, width=200),
                **{c: st.column_config.ProgressColumn(c, format="%d%%", min_value=0, max_value=100, width=95) for c in pc}})
            st.caption("Model over = the model's chance of the over tonight; Over / Under = true odds (no margin). The other "
                       "columns: how often he went over that line in each window.")

    # ---- game log
    st.markdown("#### Game log")
    if h.empty:
        st.info("No PLL games yet.")
    else:
        import altair as alt
        c1, c2, c3 = st.columns([5, 1.4, 1])
        stat = c1.segmented_control("Stat", stats, format_func=lambda s: SHORT[s], default=stats[0], key=f"pl_s_{pos}") \
            or stats[0]
        n = c2.segmented_control("Games", [10, 20, 40], default=20, key="pl_n") or 20
        proj_v = float(row[stat]) if row is not None and stat in row.index and pd.notna(row[stat]) else np.nan
        dl = PR.balanced_line(row[f"{stat}_lad"]) if row is not None and isinstance(row.get(f"{stat}_lad"), list) else \
            max(0.5, np.floor(pd.to_numeric(h[stat], errors="coerce").tail(10).mean()) + 0.5)
        line = c3.number_input("Line", value=float(dl), step=1.0, key=f"pl_line_{pid}_{stat}")
        log = h.tail(n).copy()
        log["value"] = pd.to_numeric(log[stat], errors="coerce")
        log["game"] = log.date.dt.strftime("%y-%m-%d") + np.where(log.is_home.astype(bool), " v ", " @ ") + \
            log.opponent_team_id.astype(str)
        log["result"] = np.where(log.value > line, f"over {line:g}", f"under {line:g}")
        bars = alt.Chart(log).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
            x=alt.X("game:N", sort=None, title=None, axis=alt.Axis(labelAngle=-45)),
            y=alt.Y("value:Q", title=LONG[stat]),
            color=alt.Color("result:N", scale=alt.Scale(domain=[f"over {line:g}", f"under {line:g}"],
                                                        range=[PROJ, "#c3c2b7"]),
                            legend=alt.Legend(title=None, orient="top")),
            tooltip=[alt.Tooltip("game:N", title="Game"), alt.Tooltip("value:Q", title=SHORT[stat])])
        layers = bars + alt.Chart(pd.DataFrame({"y": [line]})).mark_rule(color=MUTED, strokeDash=[4, 3]).encode(y="y:Q")
        if np.isfinite(proj_v):
            layers += alt.Chart(pd.DataFrame({"y": [proj_v]})).mark_rule(color=ACT, strokeWidth=2).encode(y="y:Q")
        st.altair_chart(layers.properties(height=280), width="stretch")
        st.caption(f"Over {line:g} in {(log.value > line).mean():.0%} of the last {len(log)} games."
                   + (f" Orange line: the projection ({proj_v:.2f})." if np.isfinite(proj_v) else "")
                   + " Dashed: the line.")

    # ---- season
    st.markdown("#### Season projection")
    try:
        sctx_as_of = str(dt.date.today())
        if no_fit(sctx_as_of):
            raise ValueError("no fit")
        year = season_year(sctx_as_of)
        sp = _season(sctx_as_of, _mtime(), json.dumps(season_ov(year), sort_keys=True))
        me_s = sp.players[sp.players.player_id == pid]
        if me_s.empty:
            st.caption(f"Not in a {year} depth chart, so no season projection. Add him to a team on Teams.")
        else:
            x = me_s.iloc[0]
            from pll import season as S
            key = ROLE_SEASON.get(pos, ("points", "PTS"))[0]
            tiles = [key] + [s for s in ("goals", "assists", "ground_balls", "caused_turnovers") if s != key][:3]
            cols = st.columns(len(tiles) + 1)
            cols[0].metric("Games left", f"{x.games_left:.0f}", f"{int(x.gp)} played", delta_color="off", delta_arrow="off")
            for c, s in zip(cols[1:], tiles):
                lp = S.leader_probs(sp, s)
                pl_ = lp[lp.player_id == pid] if len(lp) and "player_id" in lp else pd.DataFrame()
                rank = int((sp.players[s] > x[s]).sum()) + 1 if s in sp.players else None
                c.metric(f"{LONG[s]} ({year})", f"{x[s]:.0f}",
                         f"#{rank} in the league" + (f" · {pl_.p_lead.iloc[0]:.0%} to lead" if len(pl_) and
                                                     pl_.p_lead.iloc[0] >= 0.01 else ""),
                         delta_color="off", delta_arrow="off")
            st.caption(f"Season total = actual so far + the projection for each game he's expected to play"
                       f" ({sp.mode}). Change his games or ratings on Season › Teams.")
    except Exception as e:   # noqa: BLE001 - the season sim must never take the player page down
        st.caption(f"Season projection unavailable ({type(e).__name__}).")

    # ---- history
    t1, t2 = st.tabs(["Recent games", "Season by season"])
    with t1:
        if len(h):
            rec = h.tail(15).iloc[::-1]
            show_ = pd.DataFrame({"Date": rec.date.dt.strftime("%Y-%m-%d"),
                                  "Opp": np.where(rec.is_home.astype(bool), "vs ", "@ ") + rec.opponent_team_id.astype(str),
                                  "Team": rec.team_id})
            for s in stats:
                show_[SHORT[s]] = pd.to_numeric(rec[s], errors="coerce")
            st.dataframe(show_, hide_index=True, width="stretch")
    with t2:
        if len(h):
            g = h.assign(**{s: pd.to_numeric(h[s], errors="coerce") for s in stats}).groupby(["season", "team_id"])
            ss = g[stats].sum()
            ss.insert(0, "GP", g.size())
            ss = ss.reset_index().rename(columns={"season": "Season", "team_id": "Team", **{s: SHORT[s] for s in stats}})
            per = st.toggle("Per game", value=False, key="pl_per")
            if per:
                for s in stats:
                    ss[SHORT[s]] = ss[SHORT[s]] / ss.GP
            st.dataframe(ss.sort_values("Season", ascending=False), hide_index=True, width="stretch",
                         column_config={SHORT[s]: st.column_config.NumberColumn(format="%.2f" if per else "%d")
                                        for s in stats})


# ---------------------------------------------------------------- History

@st.cache_data(show_spinner=False)
def _backtest_2026(_v: float = 0.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """2026 walk-forward backtest (research/backtest.py --seasons 2026, packed into research/results/):
    the History page's content until live pre-game projections have been graded."""
    d = ROOT / "research" / "results"
    try:
        g = pd.read_parquet(d / "backtest_2026_games.parquet")
        p = pd.read_parquet(d / "backtest_2026_players.parquet")
    except Exception:   # noqa: BLE001
        return pd.DataFrame(), pd.DataFrame()
    return g, p


def page_history():
    ui.header("History", kicker="Research", sub="Pre-game projections saved by the refresh workflow, graded against results",
              meta=fresh())
    try:
        g, p = history.graded()
    except Exception as e:     # noqa: BLE001 - missing/partial history must not break the page
        g, p = pd.DataFrame(), pd.DataFrame()
        st.caption(f"History unavailable: {e}")
    bt_g, bt_p = _backtest_2026()
    sources = (["Saved pre-game projections"] if not g.empty else []) + (["2026 backtest"] if not bt_g.empty else [])
    if not sources:
        st.info("No graded games yet. Projections are saved before each game and graded here once it's final.",
                icon=":material/hourglass_empty:")
        st.page_link(PAGES["model"], label="See how the model did on past seasons", icon=":material/arrow_forward:")
        return
    src = (st.segmented_control("Results", sources, default=sources[0], key="h_src") or sources[0]
           if len(sources) > 1 else sources[0])
    if src == "2026 backtest":
        g, p = bt_g, bt_p
        st.info("**2026 backtest.** Every 2026 game (regular season and playoffs) projected by today's model using "
                "only the games before it, with the players who actually played. Live pre-game projections start "
                "being saved and graded here when the 2027 season begins.", icon=":material/science:")
    seasons = sorted(pd.to_datetime(g.date).dt.year.unique(), reverse=True)
    season = (st.segmented_control("Season", seasons, default=seasons[0], key="h_season") or seasons[0]
              if len(seasons) > 1 else seasons[0])
    g = g[pd.to_datetime(g.date).dt.year == season]
    p = p[p.game_id.isin(g.game_id)]
    a, b, c, d = st.columns(4)
    a.metric("Games graded", len(g))
    b.metric("Winner picked", f"{((g.p_home > .5) == (g.home_win == 1)).mean():.0%}")
    c.metric("Win-prob score", f"{((g.p_home - g.home_win) ** 2).mean():.3f}",
             help="Brier score: 0 = perfect, 0.250 = coin flip. Lower is better.")
    d.metric("Avg miss on total", f"{(g.proj_total - g.total).abs().mean():.1f} goals")
    t1, t2, t3 = st.tabs(["Games", "Player props", "Calibration"], key="hist_tab", on_change="rerun")
    with t1:
        if t1.open:
            st.dataframe(pd.DataFrame({
                "Date": g.date, "Game": g.away + " @ " + g.home,
                "Proj": g.proj_away.round(1).astype(str) + " – " + g.proj_home.round(1).astype(str),
                "Final": g.away_score.astype(int).astype(str) + " – " + g.home_score.astype(int).astype(str),
                "Home win %": (g.p_home * 100).round(), "Proj total": g.proj_total, "Total": g.total,
                "Lineups": g.home_source.map(lambda x: LINEUP_SOURCE.get(x, x))}).sort_values("Date", ascending=False),
                hide_index=True, width="stretch",
                column_config={"Home win %": st.column_config.ProgressColumn(format="%d%%", min_value=0, max_value=100),
                               "Proj total": st.column_config.NumberColumn(format="%.1f")})
    with t2:
        if t2.open:
            if p.empty:
                st.info("No player results yet.")
            else:
                s = p.groupby("stat").apply(lambda x: pd.Series({
                    "Props graded": len(x), "Avg miss": (x["mean"] - x.actual).abs().mean(),
                    "Bias": (x["mean"] - x.actual).mean(), "Over hit": x.over.mean() * 100,
                    "Model over": x.p_over.mean() * 100}), include_groups=False).reset_index()
                s["stat"] = s.stat.map(LONG)
                st.dataframe(s.rename(columns={"stat": "Stat"}), hide_index=True, width="stretch", column_config={
                    "Avg miss": st.column_config.NumberColumn(format="%.2f", help="Average absolute miss"),
                    "Bias": st.column_config.NumberColumn(format="%+.2f", help="Projected − actual; + = too high"),
                    "Over hit": st.column_config.NumberColumn(format="%.0f%%", help="How often the balanced line went over"),
                    "Model over": st.column_config.NumberColumn(format="%.0f%%", help="How often the model said it would")})
                st.caption("Well calibrated = Over hit close to Model over.")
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
- **Every game is simulated 10,000 times** from the active players, so each score, prop and line comes from the
  same simulated games and adds up.
- **True odds** are the model's prices with no bookmaker margin: 50% = +100, 60% = -150, 25% = +300.
- **No betting odds are used.** Projections come from PLL game data only: who played, how they played, and how
  much (players with few games are pulled toward their position's average).
- **You can change the inputs**: who plays and where, the starting goalie, and the player and team ratings the
  projections are built from on Lineups; rosters, depth charts, positions and ratings for the season on Season › Teams.
""")
    with st.expander("Glossary"):
        st.markdown("""
- **Balanced line**: the half-point line closest to a 50/50 over / under.
- **oX.5**: the over on that line; o1.5 points = 2 or more points.
- **True odds**: the American odds equal to the model's probability, with no margin.
- **Override**: a change you save (lineup, a player or team rating, team strength) that every page then uses.
- **Rating**: a model input: a player's per-game level against an average opponent, or a team's goals
  scored / allowed against an average team. Tonight's projection = ratings + matchup + context.
- **Value (PAR)**: goals of margin per game a player is expected to add above a replacement-level player: a predictive rating (each part of his game trusted only as far as it repeats), used to move team strength when the roster changes. The Analytics app's PAR is the record of what his games were actually worth.
- **BOSS file**: a JSON export of one game's prices for the BOSS Tool.
""")
    with st.expander("Technical detail"):
        st.markdown("""
**Game.** The margin is a home edge plus a ridge on each team's recent shot share. The total is the league's
rolling scoring level adjusted by both teams' recent offence and defence, blended 75/25 with the sum of the
active players' projections. Playoff games run slightly lower (shrunk toward 1 with a 40-game prior).
Team scores are drawn from a correlated simulation; ties go to overtime.

**Players.** Each stat is a recency-weighted average shrunk toward the player's position average by how much
he has played (empirical Bayes — sample size is the only shrinkage), then adjusted for what the opponent
allows at his position and for the game's scoring context. A few targeted terms: a decline after age 30,
recent shot volume for shots and shots on goal, and a fitted debut projection for players with no PLL games.
Players' stats are simulated inside each game simulation, so player totals add up to the team's score.

**Specialists.** Saves combine the goalie's save rate with the opponent's projected shots on goal. Faceoff
wins = the game's draw count (which follows the simulated score) × the specialist's share × his log5 win rate
against the opponent's active specialist.

**Your inputs.** Lineups (who plays and where, the starting goalie) and the player and team ratings you set feed
straight into every page and the BOSS export. No odds are used anywhere in the model.
""")
    if BACKTEST.exists():
        b = pd.read_csv(BACKTEST)
        st.markdown("#### Walk-forward backtest, 2020–2026")
        st.caption("Every game projected with only the games before it. Baseline = league / position averages "
                   "(game) or the player's own season-to-date average (players).")
        g = b[b.stat == "game"][["metric", "model", "baseline"]].copy()
        hi = g.metric.str.contains("accuracy", case=False)
        g["Better"] = np.where(np.where(hi, g.model > g.baseline, g.model < g.baseline), "✓", "")
        st.dataframe(g.rename(columns={"metric": "Measure", "model": "Model", "baseline": "Baseline"}),
                     hide_index=True, width="stretch",
                     column_config={c: st.column_config.NumberColumn(format="%.3f") for c in ("Model", "Baseline")})
        pm = b[(b.stat != "game") & b.metric.isin(["MAE", "main-line Brier"])]
        pm = pm.pivot(index="stat", columns="metric", values=["model", "baseline"])
        pm.columns = [f"{m} ({w})" for w, m in pm.columns]
        pm.index = pm.index.map(lambda s: LONG.get(s, s))
        st.dataframe(pm.reset_index().rename(columns={"stat": "Stat"}), hide_index=True, width="stretch",
                     column_config={c: st.column_config.NumberColumn(format="%.3f") for c in pm.columns})
        st.caption("Lower is better for every measure except accuracy. Full write-up: "
                   "[research notes on GitHub](https://github.com/ajpayzant/PLL-Platform/tree/main/research).")


# ---------------------------------------------------------------- navigation

_start = os.environ.get("APP_PAGE", "slate")   # headless tests pick the page to open
SECTIONS = {
    "Today": [("slate", page_slate, "Slate", ":material/calendar_today:"),
              ("game", page_game, "Game", ":material/sports:"),
              ("props", page_props, "Props", ":material/format_list_numbered:"),
              ("lineups", page_lineups, "Lineups", ":material/groups:"),
              ("player", page_player, "Player", ":material/person_search:"),
              ("trends", page_trends, "Trends", ":material/trending_up:")],
    "Season": [("standings", page_standings, "Standings", ":material/leaderboard:"),
               ("playoffs", page_playoffs, "Playoffs", ":material/emoji_events:"),
               ("season", page_season_players, "Player totals", ":material/person:"),
               ("season_overrides", page_teams, "Teams", ":material/groups_3:")],
    "Research": [("history", page_history, "History", ":material/history:"),
                 ("model", page_model, "How it works", ":material/info:")],
}
# The default page (Slate) lives at the app root; Streamlit ignores its url_path, so links should point at the
# root, not /slate. (A hidden redirect page was tried: switch_page on every rerun swallowed form submissions.)
PAGES = {k: st.Page(f, title=t, icon=ic, url_path=k, default=_start == k)
         for items in SECTIONS.values() for k, f, t, ic in items}
st.navigation({sec: [PAGES[k] for k, *_ in items] for sec, items in SECTIONS.items()}, expanded=True).run()
