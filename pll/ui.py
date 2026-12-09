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

.block-container {padding-top: 4.6rem; padding-bottom: 3rem; padding-left: 2.2rem; padding-right: 2.2rem; max-width: 1640px;}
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
.leaders {display:grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap:12px; margin: 6px 0 16px;}
.lcard {border:1px solid var(--line); border-radius:12px; background:var(--card); padding:14px 14px 12px; text-align:center;}
.lcard .rk {font-size:.7rem; font-weight:650; color:var(--acc); letter-spacing:.08em; text-transform:uppercase;}
.lcard .nm {font-size:1.02rem; font-weight:650; color:var(--ink); margin-top:2px; line-height:1.25;}
.lcard .mt {font-size:.8rem; color:var(--ink2); margin-top:1px;}
.lcard .big {font-size:2.1rem; font-weight:700; color:var(--ink); line-height:1.1; margin-top:8px; font-variant-numeric: tabular-nums;}
.lcard .unit {font-size:.78rem; color:var(--ink2); text-transform:uppercase; letter-spacing:.05em;}
.lcard .lines {display:flex; justify-content:center; gap:6px; margin-top:10px; flex-wrap:wrap;}
.lcard .ln {background:var(--surf); border-radius:8px; padding:4px 8px; min-width:54px;}
.lcard .ln .k {display:block; font-size:.68rem; color:var(--ink2);}
.lcard .ln .v {display:block; font-size:.9rem; font-weight:650; color:var(--ink); font-variant-numeric: tabular-nums;}
.lcard .ft {font-size:.76rem; color:var(--ink2); margin-top:9px; border-top:1px solid var(--line2); padding-top:7px;}
</style>
"""


# Light / dark: Streamlit doesn't expose the active theme to CSS, so a tiny script reads the app's
# background brightness and sets `st-dark` on <html>; the CSS variables above switch on it. It
# re-checks twice a second, so switching theme in Settings (or the system) updates at once.
THEME_JS = """<script>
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


def leader_cards(cards: list[dict]):
    """Centred leader cards: rank, name, matchup, big number + unit, a row of line chances, a footer.
    cards: {rank, name, meta, value, unit, lines: [(label, value)], foot}."""
    out = []
    for c in cards:
        ln = "".join(f'<div class="ln"><span class="k">{html.escape(k)}</span><span class="v">{html.escape(v)}</span></div>'
                     for k, v in c.get("lines", []))
        out.append(f'<div class="lcard"><div class="rk">{html.escape(c.get("rank", ""))}</div>'
                   f'<div class="nm">{html.escape(c["name"])}</div><div class="mt">{html.escape(c.get("meta", ""))}</div>'
                   f'<div class="big">{html.escape(c["value"])}</div><div class="unit">{html.escape(c.get("unit", ""))}</div>'
                   f'<div class="lines">{ln}</div><div class="ft">{html.escape(c.get("foot", ""))}</div></div>')
    st.markdown(f'<div class="leaders">{"".join(out)}</div>', unsafe_allow_html=True)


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
