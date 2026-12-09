"""App-facing layer over pll.model: games, default lineups, overrides, projections.

Default lineup for a team in an upcoming game, in order of trust:
  1. the PLL gameday roster for that game (published before games; data/reference_tables/gameday_rosters)
  2. the team's most recent dressed lineup, minus players the current roster lists as Out / IR
     (data/reference_tables/current_rosters.csv)
The user can then override players, starting goalie and offence/defence levers (pll.store).
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from pll import model as M
from pll import store

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "data" / "reference_tables"
TEAMS = {"ARC": "Archers", "ATL": "Atlas", "CAN": "Cannons", "CHA": "Chaos", "OUT": "Outlaws",
         "RED": "Redwoods", "WAT": "Waterdogs", "WHP": "Whipsnakes"}
OUT_STATUSES = {"O", "IR", "D"}     # current-roster injury codes treated as not dressing (Q stays in)


def team_name(tid: str) -> str:
    return TEAMS.get(tid, tid)


def pid(x) -> str:
    """Stats-API player ids are 6-digit strings; roster scrapes drop the leading zeros."""
    try:
        return str(int(float(x))).zfill(6)
    except (TypeError, ValueError):
        return str(x)


# ---------------------------------------------------------------- schedule
def schedule() -> pd.DataFrame:
    s = pd.read_parquet(M.DATA / "game_schedule_all.parquet")
    s = s.rename(columns={"event_id": "game_id"})
    s["start"] = pd.to_datetime(s.game_date_guess, utc=True)
    s["date"] = s.start.dt.tz_convert("America/New_York").dt.date.astype(str)
    s["final"] = s.event_status_label.eq("final") & s.home_score.notna()
    return s[["game_id", "season", "competition_type", "round_label", "official_week", "date", "start", "venue",
              "location", "home_team_id", "away_team_id", "home_score", "away_score", "final"]].sort_values("start")


def upcoming(days: int = 10, today: Optional[dt.date] = None) -> pd.DataFrame:
    today = today or dt.date.today()
    s = schedule()
    d = pd.to_datetime(s.date).dt.date
    return s[(~s.final) & (d >= today) & (d <= today + dt.timedelta(days=days))]


# ---------------------------------------------------------------- rosters
def _gameday(game_id: str, team_id: str) -> List[str]:
    gd = REF / "gameday_rosters"
    if not gd.exists():
        return []
    for f in sorted(gd.glob("gameday_*_week*.csv"), reverse=True):
        try:
            g = pd.read_csv(f, dtype=str)
        except Exception:
            continue
        g = g[(g.game_id == game_id) & (g.team_id == team_id)]
        if "is_active" in g:
            g = g[g.is_active.str.lower().ne("false")]
        if len(g):
            return [pid(x) for x in g.player_id]
    return []


def current_roster() -> pd.DataFrame:
    f = REF / "current_rosters.csv"
    if not f.exists():
        return pd.DataFrame(columns=["player_id", "name", "team_id", "pos", "injury", "injury_note"])
    c = pd.read_csv(f)
    return pd.DataFrame({"player_id": c.Official_ID.map(pid), "name": c.Player, "team_id": c.Team_ID,
                         "pos": c.Position, "injury": c.Injury_Status.fillna("H"),
                         "injury_note": c.Injury_Description.fillna("")})


def injured() -> Dict[str, str]:
    c = current_roster()
    c = c[c.injury.isin(OUT_STATUSES)]
    return dict(zip(c.player_id, c.injury))


@dataclass
class Lineup:
    team_id: str
    players: List[str]
    goalie: Optional[str] = None
    positions: Dict[str, str] = field(default_factory=dict)
    off: float = 1.0
    dfn: float = 1.0
    source: str = "last game"        # gameday roster | last game | override
    removed: Dict[str, str] = field(default_factory=dict)   # id -> reason, for the UI
    adj: Dict[str, object] = field(default_factory=dict)    # id -> multiplier, or {all, scoring, shots, poss, saves, fo}
    team: Dict[str, float] = field(default_factory=dict)    # team: score (goals), fo, sv; legacy margin, pace
    ratings: Dict[str, Dict[str, float]] = field(default_factory=dict)  # id -> {rating: value} (model inputs)


def adj_overall(v) -> float:
    """The overall multiplier of a player override (float or dict)."""
    return float(v.get("all", 1.0)) if isinstance(v, dict) else float(v)


def adj_is_default(v) -> bool:
    if isinstance(v, dict):
        return all(abs(float(x) - 1.0) < 1e-9 for x in v.values())
    return abs(float(v) - 1.0) < 1e-9


def roster_applies(model: M.PLLModel) -> bool:
    """The official current roster describes teams from the last completed game on. For a date inside a past
    season (backtests, graded games) the lineup that actually played is the truth instead."""
    s = schedule()
    done = s[s.final]
    return done.empty or pd.Timestamp(model.as_of) > pd.Timestamp(done.date.max())


def _roster_fill(model: M.PLLModel, team_id: str, keep: List[str], need: Dict[str, int]) -> List[str]:
    """Best healthy current-roster players of `team_id` not in `keep`, `need[pos]` per position."""
    cr = current_roster()
    cr = cr[(cr.team_id == team_id) & ~cr.player_id.isin(keep) & ~cr.injury.isin(OUT_STATUSES)]
    st = model._pstate
    out = []
    for pos, k in need.items():
        c = cr[cr.pos == pos].player_id.tolist()
        key = {"G": "saves", "FO": "faceoffs_won"}.get(pos, "points" if pos in ("A", "M") else "ground_balls")

        def score(p):
            if p not in st.index:
                return (0, 0.0)
            v = st.loc[p].get(f"{key}_e")
            return (1, float(v) if pd.notna(v) else 0.0)
        out += sorted(c, key=score, reverse=True)[:k]
    return out


def default_lineup(model: M.PLLModel, game_id: Optional[str], team_id: str) -> Lineup:
    gd = _gameday(game_id, team_id) if game_id else []
    if gd:
        return Lineup(team_id, gd, source="gameday roster")
    last = model._last_lineup(team_id)
    inj = injured()
    removed = {p: f"injury: {inj[p]}" for p in last if p in inj}
    keep = [p for p in last if p not in inj]
    if roster_applies(model):
        cr = current_roster()
        cur = dict(zip(cr.player_id, cr.team_id))
        gone = [p for p in keep if cur.get(p) != team_id]
        for p in gone:
            removed[p] = f"now {team_name(cur[p])}" if p in cur else "not on a current roster"
        keep = [p for p in keep if p not in gone]
        # refill every hole (gone or injured) at the same position from the current roster
        need: Dict[str, int] = {}
        pos_of = model._pstate.pos.to_dict()
        for p in removed:
            ps = pos_of.get(p)
            if ps:
                need[ps] = need.get(ps, 0) + 1
        keep += _roster_fill(model, team_id, keep, need)
    return Lineup(team_id, keep, source="last game", removed=removed)


def lineup(model: M.PLLModel, game_id: Optional[str], team_id: str, date: str) -> Lineup:
    key_game = game_id or f"custom-{date}"
    o = store.get(key_game, team_id)
    if o:
        return Lineup(team_id, list(o.get("players") or []), o.get("goalie"), dict(o.get("positions") or {}),
                      float(o.get("off", 1.0)), float(o.get("def", 1.0)), source="override",
                      adj={k: ({a: float(b) for a, b in v.items()} if isinstance(v, dict) else float(v))
                           for k, v in (o.get("adj") or {}).items()},
                      team={k: float(v) for k, v in (o.get("team") or {}).items()},
                      ratings={k: {a: float(b) for a, b in v.items()} for k, v in (o.get("ratings") or {}).items()
                               if v})
    return default_lineup(model, game_id, team_id)


def save_lineup(game_id: Optional[str], date: str, lu: Optional[Lineup]) -> None:
    key_game = game_id or f"custom-{date}"
    if lu is None:
        return
    store.put(key_game, lu.team_id, {"date": date, "players": lu.players, "goalie": lu.goalie,
                                     "positions": lu.positions, "off": lu.off, "def": lu.dfn,
                                     "adj": {k: v for k, v in lu.adj.items() if not adj_is_default(v)},
                                     "team": {k: v for k, v in lu.team.items() if v is not None},
                                     "ratings": {k: v for k, v in lu.ratings.items() if v}})


def clear_lineup(game_id: Optional[str], date: str, team_id: str) -> None:
    store.put(game_id or f"custom-{date}", team_id, None)


# ---------------------------------------------------------------- players
def player_table(model: M.PLLModel) -> pd.DataFrame:
    """Everyone the model knows plus current-roster players with no PLL games (for lineup pickers)."""
    st = model._pstate.reset_index()[["player_id", "full_name", "team_id", "pos", "date"]]
    st = st.rename(columns={"full_name": "name", "date": "last_game"})
    cr = current_roster()
    new = cr[~cr.player_id.isin(st.player_id)][["player_id", "name", "team_id", "pos"]]
    out = pd.concat([st, new.assign(last_game=pd.NaT)], ignore_index=True)
    cur = dict(zip(cr.player_id, cr.team_id))
    # current team = the official current roster only. Before, anyone off it kept the last team he played
    # for, so retired / released players stayed on teams forever (55-76 per team instead of 25-30).
    # With no roster file at all (fresh pipeline) fall back to the last team.
    out["current_team"] = out.player_id.map(cur).fillna("" if len(cr) else out.team_id)
    out["injury"] = out.player_id.map(dict(zip(cr.player_id, cr.injury))).fillna("")
    return out


def names(model: M.PLLModel) -> Dict[str, str]:
    t = player_table(model)
    return dict(zip(t.player_id, t.name))


# ---------------------------------------------------------------- projection
def _team_r(lu: Lineup) -> Dict[str, float]:
    """Team ratings stored on the lineup's team dict (attack, defence: goals vs an average team)."""
    return {k: float(lu.team[k]) for k in ("attack", "defence") if lu.team.get(k)}


def project(model: M.PLLModel, home: Lineup, away: Lineup, date: str, playoff: bool = False,
            n_sims: Optional[int] = None) -> M.GameProjection:
    if n_sims:
        model.n_sims = n_sims
    pos = {**home.positions, **away.positions}
    new = [p for p in home.players + away.players if p not in pos and p not in model._pstate.index]
    if new:                                           # roster position for players with no PLL games
        tbl = player_table(model).set_index("player_id")
        for p in new:
            if p in tbl.index:
                pos[p] = tbl.loc[p, "pos"]
    adjust = {home.team_id: {"off": home.off, "def": home.dfn, **home.team},
              away.team_id: {"off": away.off, "def": away.dfn, **away.team}}
    return model.project(home.team_id, away.team_id, date, home.players, away.players, home.goalie, away.goalie,
                         adjust=adjust, positions=pos, playoff=playoff, player_adj={**home.adj, **away.adj},
                         ratings={**home.ratings, **away.ratings},
                         team_ratings={t: v for t, v in ((home.team_id, _team_r(home)), (away.team_id, _team_r(away)))
                                       if v})
