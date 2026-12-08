"""League reference tables the warehouse build does not produce: standings and the player directory.

    python pipeline/build_reference.py            # all seasons 2019..current
    python pipeline/build_reference.py --refresh  # re-download everything (else cached JSON is reused,
                                                  # except the current season and player bios, which change)

Writes to data/curated_data/all_requested_seasons/:
    standings.parquet          one row per season x segment x team (regular-season seed, W-L-T, scores for/against)
    player_season_rosters.parquet
                               one row per season x player from /players?year= (team, position, jersey,
                               contract, injury / scratch flags as of the end of that season; 2021 onward,
                               the API returns nothing for 2019-2020)
    player_bios.parquet        one row per player who appears in any box score 2019+ or any season roster:
                               DOB, handedness, height (inches), weight, college, hometown, country, first PLL
                               season, current team / position / jersey, current injury / scratch / status
Team ids are mapped to today's franchises the same way the warehouse does (Chrome -> Outlaws), with the
raw id kept alongside.
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
import time
from datetime import date
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pll_api as A  # noqa: E402

ROOT = A.ROOT
RAW = ROOT / "data" / "source_data" / "api_responses" / "reference"
OUT = ROOT / "data" / "curated_data" / "all_requested_seasons"
FIRST_SEASON = 2019
TEAM_CANON = {"CHR": "OUT"}
TEAM_NAME = {"ATL": "Atlas", "OUT": "Outlaws", "CAN": "Cannons", "RED": "Redwoods", "WAT": "Waterdogs",
             "WHP": "Whipsnakes", "CHA": "Chaos", "ARC": "Archers"}


def current_season() -> int:
    return date.today().year


def cached(path: Path, fetch, refresh: bool):
    """Return cached JSON at path, or call fetch() -> (status, json), cache a 200 and return it."""
    if path.exists() and not refresh:
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            return json.load(fh)
    status, js = fetch()
    if status != 200 or js is None:
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        json.dump(js, fh)
    time.sleep(0.05)
    return js


def items(js) -> list:
    if not js:
        return []
    d = js.get("data", js)
    if isinstance(d, dict):
        d = d.get("items", d)
    return d if isinstance(d, list) else []


def height_in(h) -> float | None:
    m = re.match(r"\s*(\d+)\s*'\s*(\d+)?", str(h or ""))
    return int(m.group(1)) * 12 + int(m.group(2) or 0) if m else None


def canon(t):
    return TEAM_CANON.get(t, t) if isinstance(t, str) else t


# ------------------------------------------------------------------ standings
def build_standings(s, refresh: bool) -> pd.DataFrame:
    rows = []
    for yr in range(FIRST_SEASON, current_season() + 1):
        # /standings ignores seasonSegment=post (returns the regular table again), so only
        # the regular season is stored; playoff results live in the game tables.
        for seg in ("regular",):
            js = cached(RAW / "standings" / f"standings_{yr}_{seg}.json.gz",
                        lambda: A.get("/standings", s, year=yr, seasonSegment=seg),
                        refresh or yr == current_season())
            for it in items(js):
                rows.append({
                    "season": yr, "segment": seg, "team_id_raw": it.get("teamId"),
                    "team_id": canon(it.get("teamId")), "team_name_raw": it.get("fullName"),
                    "team_name": TEAM_NAME.get(canon(it.get("teamId")), it.get("fullName")),
                    "seed": it.get("seed"), "wins": it.get("wins"), "losses": it.get("losses"),
                    "ties": it.get("ties"), "scores": it.get("scores"), "scores_against": it.get("scoresAgainst"),
                    "score_diff": it.get("scoreDiff"), "conference": it.get("conference"),
                    "conference_seed": it.get("conferenceSeed"),
                })
    df = pd.DataFrame(rows)
    if len(df):
        # Flag where the league's table disagrees with the summed box scores (2019 has a few
        # 1-3 point gaps; the box scores reconcile game by game, so they are the reference).
        try:
            ts = pd.read_parquet(OUT / "team_season_stats.parquet",
                                 columns=["season", "team_id", "wins", "losses", "scores", "scores_against"])
            ts = ts.groupby(["season", "team_id"], as_index=False).sum()
            m = df.merge(ts, on=["season", "team_id"], how="left", suffixes=("", "_box"))
            df["matches_box_scores"] = ((m.wins == m.wins_box) & (m.losses == m.losses_box)
                                        & (m.scores == m.scores_box) & (m.scores_against == m.scores_against_box)).to_numpy()
            df["scores_box"] = m.scores_box.to_numpy()
            df["scores_against_box"] = m.scores_against_box.to_numpy()
        except Exception as e:
            print("  standings reconcile skipped:", e)
        df["games"] = df[["wins", "losses", "ties"]].fillna(0).sum(axis=1)
        df["win_pct"] = (df.wins / df.games.where(df.games > 0)).round(4)
    return df


# ------------------------------------------------------------------ rosters / bios
def build_season_rosters(s, refresh: bool) -> pd.DataFrame:
    rows = []
    for yr in range(FIRST_SEASON, current_season() + 1):
        js = cached(RAW / "players" / f"players_{yr}.json.gz",
                    lambda: A.get("/players", s, year=yr, includeZPP="false", limit=1000),
                    refresh or yr == current_season())
        for it in items(js):
            rows.append({
                "season": yr, "player_id": it.get("officialId"), "player_slug": it.get("slug"),
                "first_name": it.get("firstName"), "last_name": it.get("lastName"),
                "team_id_raw": it.get("teamId"), "team_id": canon(it.get("teamId")),
                "position": it.get("position"), "jersey_number": it.get("jerseyNum"),
                "contract_status": it.get("contractStatus"), "roster_status": it.get("status"),
                "is_captain": it.get("isCaptain"), "scratch": it.get("scratch"),
                "injury_status": it.get("injuryStatus"), "injury_description": it.get("injuryDescription"),
            })
    return pd.DataFrame(rows)


def build_bios(s, refresh: bool, rosters: pd.DataFrame) -> pd.DataFrame:
    # Everyone who appears in a box score (2019+) or a season roster.
    pg = pd.read_parquet(OUT / "player_game_stats_all.parquet", columns=["player_id", "player_slug", "season"])
    who = pd.concat([pg[["player_id", "player_slug", "season"]],
                     rosters[["player_id", "player_slug", "season"]] if len(rosters) else None])
    who = who.dropna(subset=["player_slug"]).groupby(["player_id", "player_slug"], as_index=False).season.agg(["min", "max"])
    rows, missing = [], []
    for i, r in enumerate(who.itertuples()):
        js = cached(RAW / "player_bios" / f"{r.player_slug}.json.gz",
                    lambda: A.get(f"/players/{r.player_slug}", s), refresh)
        d = (js or {}).get("data") or {}
        if not d:
            missing.append(r.player_slug)
            continue
        tm = d.get("team") or {}
        rows.append({
            "player_id": d.get("officialId") or r.player_id, "player_slug": r.player_slug,
            "first_name": d.get("firstName"), "last_name": d.get("lastName"), "nickname": d.get("nickname"),
            "dob": pd.to_datetime(d.get("dob"), errors="coerce"), "handedness": d.get("handedness"),
            "height": d.get("height"), "height_in": height_in(d.get("height")), "weight": d.get("weight"),
            "college": d.get("college"), "college_year": d.get("collegeYear"), "high_school": d.get("highSchool"),
            "hometown": d.get("hometown"), "country": d.get("country"), "country_code": d.get("countryCode"),
            "pll_first_season": d.get("expFromYear"),
            "pll_years": "|".join(str(y) for y in sorted(d.get("allYears") or [])),
            "first_stat_season": r.min, "last_stat_season": r.max,
            "current_team_id_raw": tm.get("officialId"), "current_team_id": canon(tm.get("officialId")),
            "current_team_season": tm.get("year"), "current_position": tm.get("position"),
            "current_position_name": tm.get("positionName"), "current_jersey_number": tm.get("jerseyNum"),
            "roster_status": d.get("status"), "contract_status": d.get("contractStatus"),
            "is_captain": d.get("isCaptain"), "scratch": d.get("scratch"),
            "injury_status": d.get("injuryStatus"), "injury_description": d.get("injuryDescription"),
            "profile_url": d.get("profileUrl"),
        })
        if (i + 1) % 100 == 0:
            print(f"  bios {i + 1}/{len(who)}", flush=True)
    if missing:
        print(f"  no bio for {len(missing)} slugs (e.g. {missing[:5]})")
    df = pd.DataFrame(rows).drop_duplicates("player_id", keep="last")
    df["age_today"] = ((pd.Timestamp.today() - df.dob).dt.days / 365.25).round(1)
    return df


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="re-download everything")
    a = ap.parse_args(argv)
    s = A.session()
    OUT.mkdir(parents=True, exist_ok=True)

    st = build_standings(s, a.refresh)
    st.to_parquet(OUT / "standings.parquet", index=False)
    print(f"standings: {len(st)} rows, seasons {sorted(st.season.unique().tolist())}")

    ro = build_season_rosters(s, a.refresh)
    ro.to_parquet(OUT / "player_season_rosters.parquet", index=False)
    print(f"player_season_rosters: {len(ro)} rows, by season {ro.groupby('season').size().to_dict()}")

    # Bios: current status changes, so refresh those always (cheap: ~1 call per player).
    bi = build_bios(s, True, ro)
    bi.to_parquet(OUT / "player_bios.parquet", index=False)
    print(f"player_bios: {len(bi)} players; DOB {bi.dob.notna().mean():.0%}, handedness "
          f"{bi.handedness.notna().mean():.0%}, height {bi.height_in.notna().mean():.0%}, weight "
          f"{bi.weight.notna().mean():.0%}")


if __name__ == "__main__":
    main()
