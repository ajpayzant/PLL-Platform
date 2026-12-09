"""Render every page of both apps headlessly (Streamlit AppTest) and fail on any exception or error box.

    python tests/smoke_apps.py                 # both apps
    python tests/smoke_apps.py projections     # one app

Needs the local data (python pipeline/run_all.py, or the app's first sync). Uses PLL_DATA_SYNC=0 so the
run never replaces local data, a small simulation count, and a past game date with a final result so
the Projections pages exercise projected-vs-actual too. The lineup override round trip (save -> the
projection moves -> reset -> it moves back) runs on a custom matchup, so it never touches a real game.
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
os.environ.update(PLL_DATA_SYNC="0", PLL_SIMS="2000", PLL_KEEP_DAYS="3650")

from streamlit.testing.v1 import AppTest  # noqa: E402

from pll import live as L  # noqa: E402

PROJ_PAGES = ["slate", "game", "props", "lineups", "player", "trends", "standings", "playoffs", "season", "season_overrides",
              "history", "model"]
AN_PAGES = ["home", "league", "schedule", "game", "leaderboards", "teams", "styles", "possessions", "compare_teams",
            "matchup", "ratings", "players", "assists", "specialists", "compare_players", "guide", "rankings", "qa"]
# lazy tabs on the new analytics pages: (page, tabs key, tab labels after the first)
AN_TABS = [("ratings", "par_tabs", ["Player card", "Career", "How it works"]),
           ("game", "gc_tabs", ["Team box", "Players", "Shots"]),
           ("possessions", "ps_tabs", ["How possessions end", "Shooting by situation", "Shooters"])]
fails: list[str] = []


def day() -> str:
    s = L.schedule()
    return str(s[s.final].date.max())


def run(app: str, page: str, **state) -> AppTest:
    os.environ["APP_PAGE"] = page
    at = AppTest.from_file(app, default_timeout=600)
    for k, v in state.items():
        at.session_state[k] = v
    at.run()
    return at


def check(label: str, at: AppTest, need_tables: bool = True) -> None:
    errs = [str(e.value)[:300] for e in at.exception] + [str(e.value)[:300] for e in at.error]
    if need_tables and not errs and not (len(at.dataframe) or len(at.metric)):
        errs.append("rendered no tables or metrics")
    print(f"  {'FAIL' if errs else 'ok  '} {label}" + (f": {errs}" if errs else ""), flush=True)
    if errs:
        fails.append(label)


def projections() -> None:
    d = day()
    print(f"projections_app.py (date {d})")
    for p in PROJ_PAGES:
        check(p, run("projections_app.py", p, day=d), need_tables=p not in ("history", "lineups", "season_overrides"))
    # tabs only run when opened (lazy tabs): open each one
    for page, key, labels in (("game", "game_tab", ["Goalies & faceoffs", "Chart", "Projected vs actual", "BOSS export", "Edit lineup"]),
                              ("slate", "slate_tab", ["Goalies & faceoffs"]),
                              ("trends", "trends_tab", ["Streaks", "Hit rates", "Matchups", "Milestones", "Teams"]),
                              ("season", "se_pview", ["League leaders"])):
        for lab in labels:
            check(f"{page} › {lab}", run("projections_app.py", page, day=d, **{key: lab}), need_tables=False)
    import pll.live as LV
    s_ = LV.schedule()
    for d2 in sorted(set(s_[s_.final].date))[-12:]:
        for r_ in s_[s_.date == d2].itertuples():
            for side_ in (r_.away_team_id, r_.home_team_id):
                at = run("projections_app.py", "lineups", day=d2, **{f"game_{d2}": r_.game_id,
                                                                     f"lu_side_{r_.game_id}": side_})
                if at.exception or at.error:
                    check(f"lineups {d2} {r_.game_id} {side_}", at, need_tables=False)
    print("  ok   lineups: every game and team on the last 12 dates checked")
    # lineup override round trip on a custom matchup; overrides go to a throwaway file
    os.environ["PLL_OVERRIDES_FILE"] = str(Path(tempfile.mkdtemp()) / "pll_lineups.json")
    cm = dict(day=d, **{f"game_{d}": "custom", "c_away": "OUT", "c_home": "WAT"})

    def home_score(at):
        return float([m.value for m in at.metric if m.label == "Score"][1])
    base = home_score(run("projections_app.py", "game", **cm))
    side = {f"lu_side_custom-{d}": "WAT"}                                 # edit the home team
    at = run("projections_app.py", "lineups", **cm, **side)
    check("lineups (home team)", at, need_tables=False)
    gf = [n for n in at.number_input if n.label == "Attack: goals scored per game"][0]
    target = round(float(gf.value) + 2.0, 2)
    gf.set_value(target)
    [b for b in at.button if b.label == "Save team ratings"][0].click()
    at.run()
    check("lineups after save", at, need_tables=False)
    from pll import store
    saved = store.load().get(f"custom-{d}|WAT") or {}
    up = home_score(run("projections_app.py", "game", **cm))
    at = run("projections_app.py", "lineups", **cm, **side)
    [b for b in at.button if b.label == "Reset to the model" and "WAT" in str(b.key)][0].click()
    at.run()
    back = home_score(run("projections_app.py", "game", **cm))
    ok = abs(up - base - 2.0) < 0.3 and abs(back - base) < 0.3 \
        and abs(saved.get("team", {}).get("attack", 0) - target) < 1e-6 \
        and len(saved.get("players", [])) >= 17
    print(f"  {'ok  ' if ok else 'FAIL'} team rating: home {base:.1f} -> {up:.1f} with attack +2 ({target}) "
          f"({len(saved.get('players', []))} active) -> {back:.1f} after reset")
    if not ok:
        fails.append("lineup override")
    # player ratings: a higher goals rating gives him a bigger share, teammates less, team score ~unchanged
    from pll import live as L
    from pll import model as M
    m = M.PLLModel(n_sims=2000).fit(d)
    h, a = L.default_lineup(m, None, "WAT"), L.default_lineup(m, None, "OUT")
    gp0 = L.project(m, h, a, d)
    star = max((p for p in gp0.players if p.team_id == "WAT" and "points" in p.mean), key=lambda p: p.mean["points"])
    r0 = m.player_ratings(star.player_id, star.pos)
    g_set = round(r0["goals"] + 1.0, 2)
    h.ratings = {star.player_id: {"goals": g_set, "ground_balls": 4.0}}
    L.save_lineup(None, d, h)
    h2 = L.lineup(m, None, "WAT", d)
    gp1 = L.project(m, h2, a, d)
    s0 = star.mean["goals"]
    p1 = next(p for p in gp1.players if p.player_id == star.player_id)
    s1 = p1.mean["goals"]
    mates0 = sum(p.mean["goals"] for p in gp0.players if p.team_id == "WAT" and p.player_id != star.player_id
                 and "goals" in p.mean)
    mates1 = sum(p.mean["goals"] for p in gp1.players if p.team_id == "WAT" and p.player_id != star.player_id
                 and "goals" in p.mean)
    ok = h2.ratings == {star.player_id: {"goals": g_set, "ground_balls": 4.0}} and s1 > s0 + 0.3 \
        and p1.mean["ground_balls"] > star.mean["ground_balls"] + 1 and mates1 < mates0 \
        and abs(gp1.home_scores - gp0.home_scores) < 0.5
    print(f"  {'ok  ' if ok else 'FAIL'} player rating: {star.name} goals rating {r0['goals']:.2f} -> {g_set} gives "
          f"{s0:.2f} -> {s1:.2f} tonight, teammates {mates0:.2f} -> {mates1:.2f}, team {gp0.home_scores:.2f} -> "
          f"{gp1.home_scores:.2f}")
    if not ok:
        fails.append("player rating")
    L.clear_lineup(None, d, "WAT")
    # season overrides: save one, the page shows it and moves the team, clear it from the page
    from pll import season as S
    import datetime as dt
    yr = S.season_schedule(str(dt.date.today()))[0]
    def wat_wins(at):
        return [m.value for m in at.metric if m.label == "Best projected record"]
    at0 = run("projections_app.py", "standings", day=d)
    S.save_overrides(yr, {"team": {"WAT": {"margin": 2.0}}})
    at1 = run("projections_app.py", "standings", day=d)
    at = run("projections_app.py", "season_overrides", day=d)
    check("season overrides tab (with an override)", at, need_tables=False)
    undo = [b for b in at.button if b.label == "Clear all season overrides"]
    ok = bool(undo) and wat_wins(at1) != wat_wins(at0)
    if undo:
        undo[0].click()
        at.run()
    ok = ok and S.load_overrides(yr) == {}
    print(f"  {'ok  ' if ok else 'FAIL'} season override: {wat_wins(at0)} -> WAT +2 -> cleared")
    if not ok:
        fails.append("season override")
    # Teams depth chart: a saved position change survives "Save depth chart", "Back to the model's" clears it
    tb = L.player_table(m).drop_duplicates("player_id").set_index("player_id")
    mid = next(p for p in h.players if tb.pos.get(p) == "M")
    S.save_overrides(yr, {"positions": {mid: "A"}})
    at = run("projections_app.py", "season_overrides", day=d, sov_team_pick="WAT")
    check("teams depth chart (with a position change)", at, need_tables=False)
    [b for b in at.button if b.label == "Save depth chart"][0].click()
    at.run()
    o1 = S.load_overrides(yr)
    [b for b in at.button if b.label == "Back to the model's"][0].click()
    at.run()
    o2 = S.load_overrides(yr)
    ok = o1.get("positions") == {mid: "A"} and len(o1.get("depth", {}).get("WAT", [])) >= 17 and o2 == {}
    print(f"  {'ok  ' if ok else 'FAIL'} teams depth chart: M->A kept on save "
          f"({len(o1.get('depth', {}).get('WAT', []))} active), cleared on reset")
    if not ok:
        fails.append("teams depth chart")
    S.save_overrides(yr, {})
    # game lineup position change: a midfielder at attack scores more, the team score barely moves
    h3 = L.default_lineup(m, None, "WAT")
    h3.positions = {mid: "A"}
    gp3 = L.project(m, h3, a, d)
    p0 = next(p for p in gp0.players if p.player_id == mid)
    p3 = next(p for p in gp3.players if p.player_id == mid)
    ok = p3.pos == "A" and p3.mean["points"] > p0.mean["points"] and abs(gp3.home_scores - gp0.home_scores) < 0.3
    print(f"  {'ok  ' if ok else 'FAIL'} lineup position: {p0.name} {p0.pos}->{p3.pos} team {gp0.home_scores:.3f}->{gp3.home_scores:.3f} points {p0.mean['points']:.2f} -> "
          f"{p3.mean['points']:.2f}")
    if not ok:
        fails.append("lineup position")


def analytics() -> None:
    print("analytics_app.py")
    only = os.environ.get("AN_ONLY", "").split(",") if os.environ.get("AN_ONLY") else None
    for p in AN_PAGES:
        if only is None or p in only:
            check(p, run("analytics_app.py", p), need_tables=p != "home")
    for p, key, tabs in AN_TABS:
        if only is None or p in only:
            for t in tabs:
                check(f"{p} / {t}", run("analytics_app.py", p, **{key: t}))


if __name__ == "__main__":
    which = sys.argv[1:] or ["projections", "analytics"]
    if "projections" in which:
        projections()
    if "analytics" in which:
        analytics()
    print(f"\n{len(fails)} failure(s)" + (f": {fails}" if fails else ""))
    sys.exit(1 if fails else 0)
