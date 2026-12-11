"""Shared look for both apps: CSS, page header, cards, badges, small formatting helpers.

Same design system as the NHL Game Projections tool, so every page renders headers, tables and badges
the same way. Light and dark themes are in .streamlit/config.toml.
"""
from __future__ import annotations

import html

import pandas as pd
import streamlit as st

PROJ, ACT, MUTED = "#2a78d6", "#eb6834", "#8a8984"
INK, INK2, LINE, SURF = "#1d1d1b", "#5f5e5a", "#e4e3dd", "#f7f7f4"

CSS = """
<style>
:root {--acc:#2a78d6; --ink:#1d1d1b; --ink2:#5f5e5a; --line:#e4e3dd; --line2:#efeee9; --card:#ffffff; --surf:#f5f5f2;
  --pill-bg:#eef4fc; --pill-ink:#1f5fae; --pill-line:#d6e5f8; --grey-bg:#f2f2ef; --green-bg:#eaf6ee; --green-ink:#1e7a3c;
  --green-line:#cfe9d7; --amber-bg:#fdf4e6; --amber-ink:#94600d; --amber-line:#f3e0bd; --tint:rgba(42,120,214,.10);
  --tint2:rgba(42,120,214,.08); --cell:#f6f6f4;}
:root.st-dark {--acc:#5a9ff0; --ink:#e8e8e4; --ink2:#a9a8a2; --line:#2e323a; --line2:#272a31;
  --card:#1b1e23; --surf:#22262d; --pill-bg:#1b2a3d; --pill-ink:#8fbdf3; --pill-line:#2a4060; --grey-bg:#262a31;
  --green-bg:#14301f; --green-ink:#7fd39a; --green-line:#24503a; --amber-bg:#36290f; --amber-ink:#f0c46f; --amber-line:#5a4520;
  --tint:rgba(90,159,240,.18); --tint2:rgba(90,159,240,.14); --cell:#242830;}

.block-container {padding-top: 3.4rem; padding-bottom: 3rem; padding-left: 2.2rem; padding-right: 2.2rem; max-width: 1640px;}
h1 {font-size: 1.85rem !important; font-weight: 700 !important; letter-spacing: -0.01em; margin-bottom: 0 !important;}
h2 {font-size: 1.25rem !important; font-weight: 650 !important;}
h3 {font-size: 1.05rem !important; font-weight: 650 !important;}
[data-testid="stSidebarNav"] span {font-size: 0.92rem;}
[data-testid="stMetric"] {background: var(--card); border: 1px solid var(--line); border-radius: 10px; padding: 10px 14px;}
[data-testid="stMetricLabel"] p {font-size: 0.78rem; color: var(--ink2); text-transform: uppercase; letter-spacing: .04em;}
[data-testid="stMetricValue"] {font-size: 1.55rem;}
[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] * {white-space: normal !important; overflow: visible !important; text-overflow: clip !important;}
[data-testid="stMetricDelta"], [data-testid="stMetricDelta"] * {white-space: normal !important; overflow: visible !important; text-overflow: clip !important; height:auto !important;}
.hdr {display:flex; align-items:flex-end; justify-content:space-between; gap:16px; border-bottom:1px solid var(--line);
      padding-bottom:10px; margin-bottom:14px;}
.hdr .kicker {line-height:1.4; font-size:.72rem; text-transform:uppercase; letter-spacing:.08em; color:var(--acc); font-weight:650;}
.hdr .ttl {font-size:1.8rem; font-weight:700; color:var(--ink); line-height:1.15;}
.hdr .sub {font-size:.9rem; color:var(--ink2); margin-top:2px;}
.hdr .meta {text-align:right; font-size:.8rem; color:var(--ink2); white-space:nowrap;}
.pill {display:inline-block; padding:2px 9px; border-radius:999px; font-size:.75rem; font-weight:600;
       background:var(--pill-bg); color:var(--pill-ink); margin-right:6px; border:1px solid var(--pill-line);}
.pill.grey {background:var(--grey-bg); color:var(--ink2); border-color:var(--line);}
.pill.green {background:var(--green-bg); color:var(--green-ink); border-color:var(--green-line);}
.pill.amber {background:var(--amber-bg); color:var(--amber-ink); border-color:var(--amber-line);}
.cards {display:grid; grid-template-columns: repeat(auto-fill, minmax(260px, 1fr)); gap:10px; margin: 4px 0 12px;}
.card {border:1px solid var(--line); border-radius:10px; padding:10px 12px; background:var(--card);}
.card .t {display:flex; justify-content:space-between; font-weight:650; color:var(--ink); font-size:.95rem;}
.card .s {font-size:.78rem; color:var(--ink2); margin-top:2px;}
.card table {width:100%; border-collapse:collapse; margin-top:6px; font-size:.82rem;}
.card td {padding:2px 0; color:var(--ink);} .card td.r {text-align:right; font-variant-numeric: tabular-nums;}
.card td.m {color:var(--ink2);}
.note {font-size:.8rem; color:var(--ink2);}
.cards.games {grid-auto-rows: 1fr;}
.cards.games .card {display:flex; flex-direction:column;}
.card table.gl {table-layout:fixed; margin-top:auto; padding-top:6px;}
.card table.gl col.tm {width:13%;} .card table.gl col.w {width:auto;} .card table.gl col.n {width:12%;} .card table.gl col.ml {width:14%;}
.card table.gl td.gk {color:var(--ink2);}
.card table.gl td {white-space:nowrap; overflow:hidden; text-overflow:ellipsis; padding:3px 0 3px 4px;}
.card table.gl td:first-child {padding-left:0;}
.card table.gl tr.h td {font-size:.74rem; overflow:visible; text-overflow:clip; border-bottom:1px solid var(--line2);}
.phdr {display:flex; align-items:center; gap:18px; border-bottom:1px solid var(--line); padding-bottom:14px; margin-bottom:16px;}
.phdr .ph {width:96px; height:96px; flex:0 0 96px; border-radius:50%; overflow:hidden; position:relative; background:var(--grey-bg);
  display:flex; align-items:center; justify-content:center; font-weight:700; font-size:1.7rem; color:var(--ink2);}
.phdr .ph .pim {position:absolute; inset:0; background-size:cover; background-position:top center; background-repeat:no-repeat;}
.phdr .who {flex:1; min-width:0;}
.phdr .kicker {font-size:.72rem; text-transform:uppercase; letter-spacing:.08em; color:var(--acc); font-weight:650;}
.phdr .ttl {font-size:1.8rem; font-weight:700; color:var(--ink); line-height:1.15;}
.phdr .sub {font-size:.9rem; color:var(--ink2); margin-top:2px;}
.phdr .tiles {display:flex; gap:10px; flex-wrap:wrap; justify-content:flex-end;}
.phdr .tl {border:1px solid var(--line); border-radius:10px; padding:6px 12px; background:var(--card); min-width:96px;}
.phdr .tl .l {font-size:.68rem; text-transform:uppercase; letter-spacing:.06em; color:var(--ink2);}
.phdr .tl .v {font-size:1.05rem; font-weight:700; color:var(--ink);}
.phdr .tl .s {font-size:.72rem; color:var(--ink2);}
@media (max-width: 900px) {.phdr {flex-wrap:wrap;} .phdr .tiles {justify-content:flex-start;}}
</style>
"""


# Light / dark: Streamlit doesn't expose the active theme to CSS, so a tiny script reads the app's
# background brightness and sets `st-dark` on <html>; the CSS variables above switch on it. It
# re-checks twice a second, so switching theme in Settings (or the system) updates at once.
THEME_JS = r"""<script>
(function(){
  function upd(){ var a=document.querySelector('.stApp'); if(!a) return;
    var c=(getComputedStyle(a).backgroundColor.match(/\d+/g)||[255,255,255]).map(Number);
    document.documentElement.classList.toggle('st-dark', 0.299*c[0]+0.587*c[1]+0.114*c[2] < 128); }
  upd(); if(!window.__stDarkTimer){ window.__stDarkTimer=setInterval(upd, 500); }
})();
</script>"""


def setup():
    st.markdown(CSS, unsafe_allow_html=True)
    st.html(THEME_JS, unsafe_allow_javascript=True)


def dark() -> bool:
    """The viewer's theme as Streamlit reports it (for chart colours); light if unknown."""
    try:
        return st.context.theme.type == "dark"
    except Exception:
        return False


def header(title: str, sub: str = "", kicker: str = "", meta: str = ""):
    st.markdown(
        f'<div class="hdr"><div>{f"<div class=kicker>{html.escape(kicker)}</div>" if kicker else ""}'
        f'<div class="ttl">{html.escape(title)}</div>{f"<div class=sub>{sub}</div>" if sub else ""}</div>'
        f'<div class="meta">{meta}</div></div>', unsafe_allow_html=True)


def pill(text: str, kind: str = "") -> str:
    return f'<span class="pill {kind}">{html.escape(str(text))}</span>'


def fresh(built_at: str) -> str:
    """'Updated 2h ago' badge for the page header."""
    try:
        age = pd.Timestamp.now() - pd.Timestamp(built_at)
        h = age.total_seconds() / 3600
        txt = f"{int(age.total_seconds() // 60)} min ago" if h < 1 else (f"{h:.0f}h ago" if h < 48 else f"{h / 24:.0f} days ago")
        kind = "green" if h < 8 else ("amber" if h < 30 else "grey")
        return pill(f"Updated {txt}", kind)
    except Exception:
        return ""


def et(ts, fmt="%a %b %d · %I:%M %p ET") -> str:
    try:
        return pd.Timestamp(ts).tz_convert("America/New_York").strftime(fmt).replace(" 0", " ")
    except Exception:
        return ""


def fit_height(n: int, row: int = 35) -> int:
    return row * (n + 1) + 3


# stat-group views for the projection tables: (label, columns shown after the identity columns)
VIEWS = {
    "Overview": ["PTS", "G", "A", "SOG", "GB", "o0.5 PTS", "o1.5 PTS", "o2.5 PTS", "o0.5 G", "o1.5 G"],
    "Scoring": ["PTS", "G", "2PG", "A", "o0.5 G", "o1.5 G", "o2.5 G", "o0.5 A", "o1.5 A", "o0.5 2PG"],
    "Shots": ["Shots", "SOG", "o2.5 Shots", "o4.5 Shots", "o6.5 Shots", "o1.5 SOG", "o2.5 SOG", "o3.5 SOG"],
    "Defence & possession": ["GB", "CT", "TO", "o0.5 GB", "o1.5 GB", "o2.5 GB", "o0.5 CT", "o1.5 CT"],
}


def player_header(name: str, sub: str, photo_url: str | None = None, tiles: list[tuple[str, str, str]] | None = None,
                  kicker: str = "Player"):
    """Player page header: headshot (loaded by the visitor's browser straight from the PLL image server, which
    serves browsers but refuses scripts; initials show if it fails), name, sub line, and tiles on the right."""
    from html import escape as e
    ini = "".join(w[0] for w in str(name).split()[:2] if w).upper()
    img = (f'<i class="pim" style="background-image:url(\'{e(photo_url)}\')"></i>'
           if isinstance(photo_url, str) and photo_url.startswith("https://") else "")
    tl = "".join(f'<div class="tl"><div class="l">{e(a)}</div><div class="v">{e(b)}</div>'
                 f'{f"<div class=s>{e(c)}</div>" if c else ""}</div>' for a, b, c in (tiles or []))
    st.markdown(f'<div class="phdr"><div class="ph">{img or e(ini)}</div><div class="who"><div class="kicker">'
                f'{e(kicker)}</div><div class="ttl">{e(name)}</div><div class="sub">{e(sub)}</div></div>'
                f'<div class="tiles">{tl}</div></div>', unsafe_allow_html=True)
