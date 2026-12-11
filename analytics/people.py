"""Player identity helpers shared by the player pages: headshots, bio line, PAR lookups, sensible defaults.

Headshots are the PLL's own image URLs (player_directory.profile_url / player_bios.profile_url), shown with a
plain <img> tag so the visitor's browser loads them from img.premierlacrosseleague.com. That server refuses
non-browser clients (403 for python/curl user agents) but serves browsers from any page, so nothing is
downloaded or stored here. A broken or missing image falls back to the player's initials.
"""
from __future__ import annotations

from html import escape

import pandas as pd
import streamlit as st

from analytics import pbp

POS_NAME = {"A": "Attack", "M": "Midfield", "FO": "Faceoff", "SSDM": "SSDM", "LSM": "LSM", "D": "Defense",
            "G": "Goalie"}

CSS = """
<style>
/* Theme-neutral colours (the analytics theme's translucent greys), so cards work in light and dark mode. */
.pp-card {display:flex; gap:20px; align-items:center; padding:16px 20px; border:1px solid var(--pll-border);
  border-radius:14px; background:var(--pll-surface-strong); margin:.25rem 0 1rem 0;}
.pp-photo {width:112px; height:112px; border-radius:50%; overflow:hidden; flex:0 0 112px;
  background:rgba(128,128,128,.18); display:flex; align-items:center; justify-content:center; font-weight:700;
  font-size:2rem; color:var(--pll-muted); position:relative;}
.pp-photo .pp-img {position:absolute; inset:0; background-size:cover; background-position:top center;
  background-repeat:no-repeat;}
.pp-photo.sm {width:64px; height:64px; flex-basis:64px; font-size:1.2rem;}
.pp-main {flex:1; min-width:0;}
.pp-name {font-size:1.7rem; font-weight:800; line-height:1.15;}
.pp-sub {color:var(--pll-muted); margin-top:2px; font-size:.95rem;}
.pp-bio {color:var(--pll-muted); margin-top:6px; font-size:.85rem;}
.pp-tiles {display:flex; gap:10px; flex-wrap:wrap; justify-content:flex-end;}
.pp-tile {border:1px solid var(--pll-border); border-radius:10px; padding:6px 12px; min-width:92px;
  background:var(--pll-surface);}
.pp-tile .l {font-size:.68rem; letter-spacing:.06em; text-transform:uppercase; color:var(--pll-muted);}
.pp-tile .v {font-size:1.25rem; font-weight:700;}
.pp-tile .s {font-size:.72rem; color:var(--pll-muted);}
.pp-mini {display:flex; gap:12px; align-items:center;}
.pp-mini .pp-name {font-size:1.1rem;}
@media (max-width: 800px) {.pp-card {flex-wrap:wrap;} .pp-tiles {justify-content:flex-start;}}
</style>
"""


def _css():
    st.markdown(CSS, unsafe_allow_html=True)


@st.cache_data(show_spinner=False, max_entries=4)
def _bios(mtime: float) -> pd.DataFrame:
    b = pbp.read("player_bios")
    d = pbp.read("player_directory")[["player_id", "profile_url", "full_name"]]
    out = d.merge(b.drop(columns=["profile_url"], errors="ignore"), on="player_id", how="outer")
    if "profile_url" in b.columns:   # prefer the bios URL (newer season photo) when both exist
        out = out.merge(b[["player_id", "profile_url"]].rename(columns={"profile_url": "bio_url"}),
                        on="player_id", how="left")
        out["profile_url"] = out["bio_url"].where(out["bio_url"].notna(), out["profile_url"])
        out = out.drop(columns="bio_url")
    return out.drop_duplicates("player_id").set_index("player_id")


def bios() -> pd.DataFrame:
    return _bios(pbp._mtime("player_bios") + pbp._mtime("player_directory"))


def initials(name: str) -> str:
    parts = [p for p in str(name).replace("-", " ").split() if p[:1].isalpha()]
    return (parts[0][0] + (parts[-1][0] if len(parts) > 1 else "")).upper() if parts else "?"


def photo_html(pid, name: str, small: bool = False) -> str:
    url = None
    b = bios()
    if pid in b.index:
        u = b.at[pid, "profile_url"]
        url = u if isinstance(u, str) and u.startswith("https://") else None
    # A CSS background image, not <img>: a failed load leaves an empty grey circle instead of a broken-image
    # icon (Streamlit strips onerror handlers).
    bg = f' style="background-image:url(\'{escape(url)}\')"' if url else ""
    if url:   # photo only; initials are just the fallback for players without one
        return f'<div class="pp-photo{" sm" if small else ""}"><i class="pp-img"{bg}></i></div>'
    return f'<div class="pp-photo{" sm" if small else ""}"><span>{escape(initials(name))}</span></div>'


def bio_line(pid) -> str:
    b = bios()
    if pid not in b.index:
        return ""
    r = b.loc[pid]
    bits = []
    if pd.notna(r.get("age_today")):
        bits.append(f"age {int(r['age_today'])}")
    if isinstance(r.get("height"), str) and r["height"]:
        bits.append(r["height"] + (f", {int(r['weight'])} lb" if pd.notna(r.get("weight")) else ""))
    if isinstance(r.get("handedness"), str) and r["handedness"]:
        bits.append(f"shoots {r['handedness'].lower()}")
    if isinstance(r.get("college"), str) and r["college"]:
        bits.append(r["college"])
    if isinstance(r.get("hometown"), str) and r["hometown"]:
        bits.append(r["hometown"])
    if pd.notna(r.get("pll_first_season")):
        bits.append(f"PLL since {int(r['pll_first_season'])}")
    return " · ".join(bits)


INJ = {"O": "Out", "IR": "Injured reserve", "Q": "Questionable", "D": "Doubtful"}


def _roster() -> pd.DataFrame:
    """The official current roster (same source as the Projections app): player_id -> team, injury."""
    try:
        from pll import live as L
        return L.current_roster().drop_duplicates("player_id").set_index("player_id")
    except Exception:
        return pd.DataFrame()


def jersey_team(pid) -> str:
    """'#22 · Waterdogs' from the official current roster; 'Not on a current roster' otherwise. Adds the
    injury status when it isn't healthy."""
    b, cr = bios(), _roster()
    out = []
    if pid in b.index:
        num = b.at[pid, "current_jersey_number"]
        if pd.notna(num) and str(num).strip() not in ("", "nan"):
            try:
                out.append(f"#{int(float(num))}")
            except ValueError:
                out.append(f"#{num}")
    if pid in cr.index and isinstance(cr.at[pid, "team_id"], str) and cr.at[pid, "team_id"]:
        out.append(pbp.team_names().get(cr.at[pid, "team_id"], cr.at[pid, "team_id"]))
        inj = str(cr.at[pid, "injury"] or "H")
        if inj not in ("H", "", "nan"):
            note = str(cr.at[pid, "injury_note"] or "")
            out.append(f"{INJ.get(inj, inj)}{f' ({note})' if note and note != 'nan' else ''}")
    else:
        out = [x for x in out if not x.startswith("#")] + ["Not on a current roster"]
    return " · ".join(out)


def tile(label: str, value: str, sub: str = "") -> str:
    return (f'<div class="pp-tile"><div class="l">{escape(label)}</div><div class="v">{escape(value)}</div>'
            f'{f"<div class=s>{escape(sub)}</div>" if sub else ""}</div>')


def player_card(pid, name: str, sub: str, tiles: list[str] | None = None) -> None:
    """Profile header: photo, name, role / team line, bio line, and optional stat tiles on the right."""
    _css()
    bio = bio_line(pid)
    st.markdown(
        f'<div class="pp-card">{photo_html(pid, name)}<div class="pp-main"><div class="pp-name">{escape(name)}</div>'
        f'<div class="pp-sub">{escape(sub)}</div>{f"<div class=pp-bio>{escape(bio)}</div>" if bio else ""}</div>'
        f'<div class="pp-tiles">{"".join(tiles or [])}</div></div>', unsafe_allow_html=True)


def mini_card(pid, name: str, sub: str) -> str:
    return (f'<div class="pp-mini">{photo_html(pid, name, small=True)}<div><div class="pp-name">{escape(name)}'
            f'</div><div class="pp-sub">{escape(sub)}</div></div></div>')


# ---------------- PAR ----------------

def par_season(pid, season=None) -> pd.Series | None:
    """The player's PAR row for `season` (latest season if None), with overall / position rank among
    ranked players. None when the player has no rated games."""
    from pll import ratings as R
    s = pbp.ratings()[0]
    h = s[s.player_id == pid]
    if not len(h):
        return None
    season = season if season is not None else h.season.max()
    pool = pbp.ranked(s[s.season == season], R.MIN_GAMES_RANKED)
    row = pool[pool.player_id == pid]
    return row.iloc[0] if len(row) else None


def par_career(pid) -> pd.Series | None:
    c = pbp.ratings()[1]
    row = c[c.player_id == pid]
    return row.iloc[0] if len(row) else None


def featured_players(n: int = 2) -> list[str]:
    """Names of the top players by PAR total in the latest season: the default for player pickers, so a
    page never opens on an alphabetically-first two-game defender."""
    s = pbp.ratings()[0]
    if not len(s):
        return []
    last = s[s.season == s.season.max()].sort_values("par_total", ascending=False)
    return last.name.head(n).tolist()


def par_tiles(pid, season=None) -> list[str]:
    out = []
    r = par_season(pid, season)
    if r is not None:
        rank = (f"#{int(r.overall_rank)} overall · #{int(r.pos_rank)} {r.pos}" if pd.notna(r.overall_rank)
                else f"{int(r.games)} games (unranked)")
        out.append(tile(f"{int(r.season)} PAR/g", f"{r.par_rep:+.2f}", rank))
    c = par_career(pid)
    if c is not None:
        out.append(tile("Career PAR/g", f"{c.par_rep:+.2f}", f"{int(c.games)} games · {c.par_total:+.1f} total"))
    return out
