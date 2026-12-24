"""Quant Backtest Studio -- Streamlit interface.

Run locally:   streamlit run app.py
Deployment:    see README.md
"""
from __future__ import annotations

import hashlib
import io
import json
import re
import zipfile
from dataclasses import asdict
from datetime import date, datetime
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import streamlit as st

from qbt.config import (RunConfig, DataConfig, EngineConfig, CostConfig,
                        StrategyConfig, ExogConfig, REBALANCE_RULES)
from qbt.data import (load_yfinance, load_market_data, clean_prices,
                      excel_sheet_names, load_file, MarketData)
from qbt.exog import load_exog, prepare_exog, exog_report, split_roles
from qbt.external import (load_target_weights, prepare_target_weights,
                          weights_template)
from qbt.engine import _cash_returns
from qbt.engine import (run_backtest, benchmark_result, blended_benchmark,
                        align_results, align_start, first_active_date,
                        benchmark_costs, common_start,
                        window as result_window)
from qbt.strategies import REGISTRY
from qbt import metrics as M
from qbt import compare as CMP
from qbt import charts as C
from qbt import robustness as R
from qbt import stress as STRESS
from qbt import attribution as ATTR
from qbt import lookthrough as LT
from qbt import cipm as CIPM
from qbt import analysis_sheet as ANALYSIS
from qbt import regimes as RG
from qbt import tax as TAX
from qbt import full_report as FULLREPORT
from qbt import report as REPORT
from qbt import returns_input as RS
from qbt import clustering_ui as CLUI
from qbt import sortable as SORTABLE
from qbt import presets as PRESETS
from qbt import profile_weights as PROFW
from qbt import formula as FORMULA
from qbt import excel_export as XL
from qbt import exec_summary as ES
from qbt import allocation as ALLOC
from qbt import schedule as SCHED
from qbt.brand import BRAND, css_variables
from qbt import store as STORE
from qbt import rules as RULES
from qbt import monitor as MON
from qbt import tvchart as TV
from qbt import names as N
from qbt import price_import as PI
from qbt import fx as FX
from qbt import nextrade as NR
from qbt import boc as BOC
from qbt import fund_review as FREV
from qbt import fund_review_export as FREVX

st.set_page_config(page_title="Quant Backtest Studio",
                   page_icon="\u25e7", layout="wide",
                   initial_sidebar_state="expanded")

# ----------------------------------------------------------------------
# Styling
# ----------------------------------------------------------------------
CSS = ("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

/* ---------------------------------------------------------------
   Same look as the VQC app (vqc/ui.py): National Bank palette on a
   black ground, glass cards with soft shadows, pill tabs and buttons,
   one font (Inter, with tabular digits for figures).

   Brand red #E41C23 is for controls and navigation: buttons, the
   active tab, sliders, focus. It never appears inside a chart, where
   it would read as a loss: charts use sand-gold for the subject, green
   for gains and coral for losses.
   --------------------------------------------------------------- */
:root{
  """ + css_variables() + """
  --slate:#3F3A34;
  --sans:Inter,system-ui,-apple-system,Segoe UI,sans-serif;
  --mono:Inter,system-ui,-apple-system,Segoe UI,sans-serif;
  --radius:12px;
  --card-radius:18px;
  --glass:linear-gradient(180deg, rgba(255,255,255,.045), rgba(255,255,255,.015));
  --glass-soft:linear-gradient(180deg, rgba(255,255,255,.035), rgba(255,255,255,.01));
  --glass-line:rgba(255,255,255,.07);
  --shadow:0 10px 30px -16px rgba(0,0,0,.6);
}

html, body, [class*="css"]{ font-family:var(--sans); color:var(--ink); }
.stApp{ background:
    radial-gradient(1200px 500px at 85% -10%, rgba(228,28,35,.08), transparent 60%),
    radial-gradient(900px 500px at 0% 0%, rgba(201,184,150,.06), transparent 60%),
    var(--bg); }
.block-container, .stMainBlockContainer{ padding-top:2.2rem; max-width:1500px; }

/* Numbers must align on the decimal to be scanned down a column. */
.dial .v,.dial .d,[data-testid="stDataFrame"],table,code,
.stTabs [data-baseweb="tab"],.runbar{
  font-variant-numeric:tabular-nums; font-feature-settings:"tnum" 1; }

/* ---------------- Streamlit chrome ---------------- */
[data-testid="stHeader"]{ background:transparent; }
[data-testid="stAppDeployButton"], [data-testid="stMainMenu"],
[data-testid="stDecoration"], #MainMenu, footer{ display:none !important; }
/* Heading anchors: the link icon Streamlit adds next to every title. */
[data-testid="stHeaderActionElements"], .stMarkdown h1 a, .stMarkdown h2 a,
.stMarkdown h3 a, .stMarkdown h4 a{ display:none !important; }

/* ---------------- Sidebar ---------------- */
section[data-testid="stSidebar"]{
  background:#131312; border-right:1px solid var(--rule); }
section[data-testid="stSidebar"] > div{ padding-top:.6rem; }
section[data-testid="stSidebar"] label p{
  font-size:.79rem !important; font-weight:500; color:#C4BDB1 !important; }
section[data-testid="stSidebar"] .stSlider,
section[data-testid="stSidebar"] .stSelectbox,
section[data-testid="stSidebar"] .stNumberInput,
section[data-testid="stSidebar"] .stTextArea,
section[data-testid="stSidebar"] .stRadio{ margin-bottom:-.3rem; }
section[data-testid="stSidebar"] [data-testid="stExpander"]{
  border:0; border-top:1px solid var(--rule); background:transparent;
  border-radius:0; }
section[data-testid="stSidebar"] [data-testid="stExpander"] summary,
section[data-testid="stSidebar"] [data-testid="stExpander"] summary p{
  font-family:var(--sans); font-size:.8rem; font-weight:600;
  color:#C4BDB1; padding:.5rem 0; letter-spacing:0; text-transform:none; }
section[data-testid="stSidebar"] [data-testid="stExpander"] summary:hover,
section[data-testid="stSidebar"] [data-testid="stExpander"] summary:hover p{
  color:var(--ink); }
/* One label style for every sidebar group heading. */
section[data-testid="stSidebar"] .eyebrow, .side-label{
  font-family:var(--sans); font-size:.8rem; font-weight:600; color:var(--ink);
  margin:1.1rem 0 .45rem; padding-bottom:.3rem; border-bottom:1px solid var(--rule);
  text-transform:none; letter-spacing:0; }

/* Selected tickers: neutral chips. Red is for actions, not data. */
[data-baseweb="tag"], [data-testid="stMultiSelectTagsContainer"] [data-tag]{
  background:var(--panel-2) !important; border:1px solid var(--rule) !important;
  border-radius:var(--radius) !important; color:var(--ink) !important;
  font-family:var(--mono); font-size:.74rem; }
[data-baseweb="tag"] span, [data-baseweb="tag"] svg,
[data-testid="stMultiSelectTagsContainer"] [data-tag] *{
  color:var(--ink) !important; fill:var(--muted) !important; }

/* ---------------- Masthead ---------------- */
.masthead{
  padding:0; margin:0 0 1.2rem; display:flex; justify-content:space-between;
  align-items:flex-end; flex-wrap:wrap; gap:1rem; }
.masthead h1{
  font-family:var(--sans); font-weight:700; font-size:2rem;
  letter-spacing:-.02em; color:var(--ink); margin:0; padding:0; line-height:1.15; }
/* Beside the title: a chip naming the workspace. Under it: a subtitle. */
.masthead > .sub{
  font-family:var(--sans); font-size:.8rem; font-weight:500; color:var(--ink);
  display:inline-flex; align-items:center; gap:.4rem; padding:.35rem .8rem;
  border-radius:999px; background:rgba(255,255,255,.04);
  border:1px solid var(--rule); white-space:nowrap; }
.masthead > .sub::before{ content:""; width:.5rem; height:.5rem; border-radius:999px;
  background:var(--gain); box-shadow:0 0 8px var(--gain); }
.masthead > div > .sub{
  font-family:var(--sans); font-size:.95rem; color:var(--muted); margin:.25rem 0 0; }

/* ---------------- Section headers ---------------- */
.eyebrow{
  font-family:var(--sans); font-size:1rem; font-weight:650;
  color:var(--ink); letter-spacing:-.005em;
  margin:2rem 0 .7rem; padding:0; border:0; }

/* ---------------- Dials ---------------- */
.dial{
  background:var(--glass); border:1px solid var(--glass-line);
  border-radius:var(--card-radius); padding:1rem 1.1rem; height:100%;
  backdrop-filter:blur(10px); box-shadow:var(--shadow);
  transition:transform .18s ease, box-shadow .18s ease, border-color .18s ease; }
.dial:hover{ transform:translateY(-4px); border-color:rgba(228,28,35,.45);
  box-shadow:0 18px 40px -18px rgba(228,28,35,.35); }
.dial .k{
  font-family:var(--sans); font-size:.78rem; font-weight:500;
  color:var(--muted); display:block; margin-bottom:.35rem;
  text-transform:none; letter-spacing:0; }
.dial .v{
  font-family:var(--sans); font-size:clamp(1.1rem, 1.7vw, 1.75rem); font-weight:700;
  color:var(--ink); line-height:1.1; letter-spacing:-.02em; white-space:normal; }
.dial .d{
  font-family:var(--sans); font-size:.75rem; color:var(--muted);
  margin-top:.45rem; }
.dial.pos .v{ color:var(--gain); }
.dial.neg .v{ color:var(--loss); }

/* ---------------- Notes and flags ---------------- */
.note{
  border-left:2px solid var(--rule); padding:.25rem 0 .25rem .8rem;
  color:var(--muted); font-size:.82rem; line-height:1.6; margin:.2rem 0 .4rem; }
details.note summary{ cursor:pointer; list-style:none; }
details.note summary::-webkit-details-marker{ display:none; }
details.note summary .more{
  color:var(--nb-sand-dark); margin-left:.45rem; font-weight:500;
  border-bottom:1px dotted var(--nb-sand-dark); }
details.note[open] summary .more{ display:none; }
details.note[open] summary{ margin-bottom:.2rem; }
.flag{
  background:var(--nb-red-wash); border-left:2px solid var(--nb-red);
  border-radius:0 var(--radius) var(--radius) 0; padding:.5rem .8rem; color:#F2A6A2;
  font-size:.81rem; line-height:1.55; margin:.35rem 0; }

/* ---------------- Run context strip ---------------- */
.runbar{
  display:flex; flex-wrap:wrap; gap:.2rem 1.7rem; align-items:baseline;
  background:var(--panel); border:1px solid var(--rule);
  border-left:3px solid var(--nb-red); border-radius:14px;
  background:var(--glass-soft); box-shadow:var(--shadow);
  padding:.65rem 1rem; margin:.35rem 0 .2rem; }
.runbar .item{ font-family:var(--mono); font-size:.72rem; color:var(--muted); }
.runbar .item b{ color:var(--ink); font-weight:600; }
.runbar .lead{
  font-family:var(--sans); font-size:.95rem; font-weight:700;
  color:var(--ink); letter-spacing:-.015em; margin-right:.35rem; }

/* ---------------- Tabs ---------------- */
/* A pill bar, as in VQC; it stays in view while a long tab scrolls. */
.stTabs [role="tablist"]{
  gap:.25rem; padding:.3rem; width:fit-content; max-width:100%;
  overflow-x:auto; border:1px solid var(--rule) !important; border-radius:999px;
  background:rgba(24,24,22,.92); backdrop-filter:blur(10px);
  position:sticky; top:.5rem; z-index:99; }
.stTabs [role="tab"]{
  height:2.1rem; padding:0 1.1rem; border-radius:999px; border:none !important;
  display:flex; align-items:center; white-space:nowrap;
  transition:background .15s ease; }
.stTabs [role="tab"]:hover{ background:rgba(255,255,255,.06); }
.stTabs [role="tab"] p{
  font-family:var(--sans); font-size:.85rem; font-weight:500; color:var(--muted); }
.stTabs [role="tab"][aria-selected="true"]{ background:var(--nb-red); }
.stTabs [role="tab"][aria-selected="true"] p{ color:#FFFFFF; font-weight:600; }
.stTabs .react-aria-SelectionIndicator,
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"]{ display:none; }
.stTabs [role="tabpanel"]{ padding-top:1.2rem; }
/* Tabs inside a tab do not stick. */
.stTabs [role="tabpanel"] .stTabs [role="tablist"]{ position:static; }

/* ---------------- Controls ---------------- */
.stButton>button{
  font-family:var(--sans); font-size:.82rem; font-weight:600;
  background:var(--nb-red); color:#fff;
  border:1px solid var(--nb-red); border-radius:999px; width:100%;
  padding:.55rem 1rem; transition:background .12s ease; }
.stButton>button:hover{
  background:var(--nb-red-dark); border-color:var(--nb-red-dark); color:#fff; }
.stButton>button:active{ transform:translateY(1px); }
.stDownloadButton>button{
  background:transparent; color:var(--nb-sand-dark);
  border:1px solid var(--rule); font-weight:500; border-radius:999px; }
.stDownloadButton>button:hover{
  background:var(--panel); border-color:var(--nb-sand-dark);
  color:var(--nb-sand); }

:focus-visible{ outline:2px solid var(--nb-red) !important; outline-offset:2px !important; }

/* ---------------- Inputs ---------------- */
[data-baseweb="select"] > div, .stTextInput input, .stNumberInput input,
.stTextArea textarea{
  border-radius:var(--radius) !important; border-color:var(--rule) !important;
  background:var(--panel) !important; font-size:.84rem !important; }
[data-baseweb="select"] > div:focus-within, .stTextInput input:focus,
.stTextArea textarea:focus{ border-color:var(--nb-red) !important; }
.stSlider [data-baseweb="slider"] [role="slider"]{ background:var(--nb-red) !important; }

/* ---------------- Tables ---------------- */
[data-testid="stDataFrame"]{
  border:1px solid var(--glass-line); border-radius:14px; overflow:hidden;
  font-family:var(--sans); }
[data-testid="stDataFrame"] [role="columnheader"]{
  font-family:var(--sans) !important; font-size:.72rem !important;
  color:var(--muted) !important; font-weight:600;
  background:var(--panel-2) !important; }

/* ---------------- Charts ---------------- */
.js-plotly-plot{
  border:1px solid var(--glass-line); border-radius:var(--card-radius);
  background:var(--glass-soft); box-shadow:0 10px 30px -18px rgba(0,0,0,.7);
  padding:.6rem .5rem .3rem; }

/* Bordered containers and metrics: the same cards as VQC. */
[data-testid="stVerticalBlockBorderWrapper"], div[class*="st-key-card"]{
  background:var(--glass-soft);
  border:1px solid var(--glass-line) !important; border-radius:var(--card-radius) !important;
  box-shadow:0 10px 30px -18px rgba(0,0,0,.7); }
[data-testid="stMetric"]{ background:var(--panel-2); border:1px solid var(--rule);
  border-radius:14px; padding:.7rem .9rem; }
[data-testid="stMetricLabel"] p{ color:var(--muted); font-size:.78rem; }

/* ---------------- Expanders ---------------- */
[data-testid="stExpander"]{
  border:1px solid var(--glass-line); border-radius:14px; background:var(--glass-soft); }
[data-testid="stExpander"] summary{
  font-family:var(--sans); font-size:.82rem; font-weight:600;
  color:var(--nb-sand-dark); }
[data-testid="stExpander"] summary:hover{ color:var(--ink); }

/* ---------------- Start screens ---------------- */
.route{ padding:.75rem 0; border-bottom:1px solid var(--rule-soft); }
.route:first-of-type{ padding-top:.1rem; }
.route .t{ font-size:.95rem; font-weight:600; color:var(--ink); }
.route .b{ font-size:.83rem; color:var(--muted); line-height:1.55; margin-top:.2rem; }
details.strat{ border-bottom:1px solid var(--rule-soft); padding:.5rem 0; }
details.strat summary{
  cursor:pointer; font-size:.87rem; font-weight:500; color:var(--nb-sand-dark);
  list-style:none; }
details.strat summary::-webkit-details-marker{ display:none; }
details.strat summary:hover{ color:var(--ink); }
details.strat .ds{ font-size:.81rem; color:var(--muted); line-height:1.55; margin-top:.3rem; }

/* ---------------- Rule chips (Builder) ---------------- */
.rulecard{
  background:var(--panel); border:1px solid var(--rule);
  border-left:3px solid var(--nb-red);
  border-radius:var(--radius); padding:.55rem .8rem; margin-bottom:.4rem; }
.rulecard .idx{
  font-family:var(--mono); font-size:.62rem; color:var(--faint);
  letter-spacing:.1em; text-transform:uppercase; }
.rulecard .expr{
  font-family:var(--mono); font-size:.82rem; color:var(--ink); margin-top:.15rem; }
.joiner{
  font-family:var(--mono); font-size:.66rem; letter-spacing:.14em;
  color:var(--nb-red); text-transform:uppercase; font-weight:600;
  margin:.1rem 0 .35rem .4rem; }

/* ---------------- Scrollbars ---------------- */
::-webkit-scrollbar{ width:10px; height:10px; }
::-webkit-scrollbar-track{ background:var(--bg); }
::-webkit-scrollbar-thumb{ background:#3A3833; border-radius:5px;
  border:2px solid var(--bg); }
::-webkit-scrollbar-thumb:hover{ background:#4E4B44; }

.stSpinner > div{ border-top-color:var(--nb-red) !important; }
hr{ border-color:var(--rule-soft); }

/* ---------------- Instrument card and pills (Markets > Snapshot) ----------
   After the fund header on Sparkline Analytics: ticker, name, a row of
   figures, a percentile and a small trend. Same palette, same 3px radius. */
.hero{ display:flex; justify-content:space-between; gap:1.2rem; flex-wrap:wrap;
  background:var(--glass); border:1px solid var(--glass-line);
  border-radius:var(--card-radius); box-shadow:var(--shadow);
  padding:1.1rem 1.3rem; margin:.4rem 0 .6rem; }
.hero-tkr{ font-family:var(--mono); font-size:2rem; font-weight:600;
  color:var(--ink); line-height:1.05; letter-spacing:-.01em; }
.hero-name{ font-size:.9rem; color:var(--muted); margin:.15rem 0 .8rem; }
.hero-row{ display:flex; gap:1.8rem; flex-wrap:wrap; }
.hero .kv .k{ display:block; font-family:var(--mono); font-size:.6rem;
  letter-spacing:.08em; text-transform:uppercase; color:var(--faint);
  font-weight:600; margin-bottom:.15rem; }
.hero .kv .v{ font-family:var(--mono); font-size:1.05rem; font-weight:600;
  color:var(--ink); font-variant-numeric:tabular-nums; }
.hero .kv .v.pos{ color:var(--gain); } .hero .kv .v.neg{ color:var(--loss); }
.hero .rank{ display:inline-block; margin-top:.8rem; font-size:.8rem;
  font-weight:600; color:var(--ink); border:1px solid var(--rule);
  border-radius:var(--radius); padding:.15rem .5rem; }
.hero .rank .vs{ font-weight:400; color:var(--muted); }
.hero-side{ text-align:right; align-self:flex-end; }
.hero-cap{ font-family:var(--mono); font-size:.6rem; letter-spacing:.08em;
  text-transform:uppercase; color:var(--faint); margin-top:.2rem; }
/* st.pills / st.segmented_control: the same flat, square-cornered look as
   the tabs, with red kept for the active choice only. */
[data-testid="stPills"] button, [data-testid="stButtonGroup"] button{
  border-radius:999px !important; font-family:var(--sans);
  font-size:.78rem; }
[data-testid="stPills"] button[aria-checked="true"],
[data-testid="stButtonGroup"] button[aria-checked="true"],
[data-testid="stPills"] button[kind="pillsActive"]{
  background:var(--nb-red) !important; border-color:var(--nb-red) !important;
  color:#fff !important; }

@media (prefers-reduced-motion: reduce){
  *,*::before,*::after{ animation-duration:.001ms !important;
    transition-duration:.001ms !important; } }

@media (max-width: 640px){
  .masthead h1{ font-size:1.4rem; }
  .dial .v{ font-size:1.2rem; }
  .stTabs [role="tablist"]{ gap:.1rem; }
  .stTabs [role="tab"]{ padding:0 .7rem; } }
</style>
""")
st.markdown(CSS, unsafe_allow_html=True)


# ----------------------------------------------------------------------
# Access
# ----------------------------------------------------------------------
def require_password() -> None:
    """Optional protection. Only active if a password is set in the host's
    secrets (Settings -> Secrets):

        password = "..."

    Locally, with no secret set, the app opens normally.
    """
    try:
        expected = st.secrets.get("password", "")
    except Exception:
        expected = ""
    if not expected:
        return
    if st.session_state.get("auth_ok"):
        return

    st.markdown(
        '<div class="masthead"><h1>Quant Backtest Studio</h1>'
        '<div class="sub">Restricted access</div></div>', unsafe_allow_html=True)
    with st.form("auth"):
        entry = st.text_input("Password", type="password",
                              label_visibility="collapsed",
                              placeholder="Password")
        ok = st.form_submit_button("Open")
    if ok:
        if entry == expected:
            st.session_state["auth_ok"] = True
            st.rerun()
        else:
            st.markdown('<div class="flag">Incorrect password.</div>',
                        unsafe_allow_html=True)
    st.stop()


TEAL, RUST, DIM = BRAND["gain"], BRAND["loss"], BRAND["faint"]


def _sign_color(v) -> str:
    """Colour a value by its sign. Works on the pre-formatted strings the
    tables already carry ("+3.45%", "-2.10%") as well as raw numbers, so
    formatting and colouring stay independent of each other."""
    if v is None:
        return f"color:{DIM}"
    if isinstance(v, str):
        t = v.strip()
        if t in ("", "\u2014", "n/a", "nan", "None"):
            return f"color:{DIM}"
        if t.startswith("-"):
            return f"color:{RUST}"
        if t.startswith("+") or (t[:1].isdigit() and float(
                t.replace("%", "").replace(",", "") or 0) > 0):
            return f"color:{TEAL}"
        return ""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return ""
    if f != f:
        return f"color:{DIM}"
    return f"color:{TEAL}" if f > 0 else (f"color:{RUST}" if f < 0 else f"color:{DIM}")


def heat(df, cols, pct: bool = True):
    """A value grid shaded by magnitude, the way a market screen reads.

    Colour is computed here rather than through a pandas gradient, which
    would pull in matplotlib for one visual effect and add fifty megabytes
    to a free-tier deploy. Alpha scales with the value relative to the
    largest absolute figure in the grid, so a quiet month is faintly tinted
    and a violent one is not.
    """
    if df is None or getattr(df, "empty", True):
        return df
    use = [c for c in cols if c in df.columns]
    if not use:
        return df
    vals = pd.to_numeric(df[use].stack(), errors="coerce").abs()
    scale = float(vals.quantile(0.95)) if len(vals.dropna()) else 0.0
    if not scale or scale != scale:
        scale = 1.0

    def _cell(v):
        try:
            f = float(v)
        except (TypeError, ValueError):
            return f"color:{DIM}"
        if f != f:
            return f"color:{DIM}"
        a = min(0.42, abs(f) / scale * 0.42)
        if f > 0:
            return f"background-color:rgba(79,183,154,{a:.3f}); color:{BRAND['text']}"
        if f < 0:
            return f"background-color:rgba(232,112,92,{a:.3f}); color:{BRAND['text']}"
        return f"color:{DIM}"

    styler = df.style.map(_cell, subset=use)
    fmt = "{:+.2%}" if pct else "{:+.2f}"
    return styler.format({c: (lambda v, f=fmt: "n/a" if pd.isna(v)
                              else f.format(v)) for c in use})


def signed(df, cols=None, emphasise=None):
    """Returns a Styler that colours the given columns by sign.

    Scanning a column of returns is the single most common thing done with
    these tables, and sign is what the eye is looking for. Colour carries
    it without adding a glyph or a second column.
    """
    if df is None or getattr(df, "empty", True):
        return df
    use = [c for c in (cols or df.columns) if c in df.columns]
    if not use:
        return df
    st_ = df.style.map(_sign_color, subset=use)
    if emphasise:
        keep = [c for c in emphasise if c in df.columns]
        if keep:
            st_ = st_.set_properties(subset=keep, **{"font-weight": "600"})
    return st_


def dial(label: str, value: str, sub: str = "", tone: str = ""):
    cls = f"dial {tone}".strip()
    st.markdown(
        f'<div class="{cls}"><span class="k">{label}</span>'
        f'<span class="v">{value}</span>'
        f'{f"<div class=d>{sub}</div>" if sub else ""}</div>',
        unsafe_allow_html=True)


def eyebrow(text: str):
    st.markdown(f'<div class="eyebrow">{text}</div>', unsafe_allow_html=True)


def _cfg_as_dict(cfg: RunConfig) -> Dict[str, Any]:
    """A RunConfig as plain data, for JSON storage."""
    return asdict(cfg)


def _pseudo_result(returns, equity, label):
    """Wraps a bare return stream in the structure the report expects."""
    from qbt.engine import BacktestResult
    idx = returns.index
    one = pd.DataFrame(1.0, index=idx, columns=[label])
    zero = pd.Series(0.0, index=idx)
    return BacktestResult(
        equity=equity, returns=returns, gross_returns=returns,
        weights=one, target_weights=one, turnover=zero, costs=zero,
        exposure=pd.Series(1.0, index=idx), cash_weight=zero,
        rebalance_dates=pd.DatetimeIndex([]),
        trades=pd.DataFrame(columns=["Date", "Instrument", "Shares Before",
                                     "Shares After", "Change", "Price",
                                     "Notional", "Effective Cost (bps)",
                                     "Reason"]),
        label=label)


def _fmt_period_tables(tables, main_label, bench_label=None):
    """Formats the trailing / calendar tables for display."""
    out = {}
    for key in ("trailing", "calendar"):
        t = tables[key].copy()
        if t.empty:
            out[key] = t
            continue
        for c in [main_label] + ([bench_label] if bench_label else []) + ["Excess"]:
            if c in t.columns:
                t[c] = t[c].map(lambda v: "n/a" if pd.isna(v) else f"{v*100:+.2f}%")
        out[key] = t
    return out


def note(text: str):
    """A grey explanatory note. A long one shows its first sentence and
    folds the rest behind "More", so a screen leads with its figures and
    the explanation is one click away rather than in the way."""
    head, sep, rest = text.partition(". ")
    foldable = (sep and len(text) > 170 and len(head) <= 160 and rest.strip()
                and head.count("<") == head.count(">")
                and head.count("<b>") == head.count("</b>"))
    if foldable:
        st.markdown(f'<details class="note"><summary>{head}.'
                    f'<span class="more">More</span></summary>{rest}</details>',
                    unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="note">{text}</div>', unsafe_allow_html=True)


# Tables. Streamlit left-aligns any column formatted as text, which is most
# of them here ("+1.23%"). Figures are right-aligned so they can be scanned
# down a column, and a short table is shown whole rather than inside its
# own scroll box.
_st_dataframe = st.dataframe
_FIGURE = re.compile(
    r"^\s*(n/a|[+\-\u2212]?\$?[\d,]*\.?\d+(e[+\-]?\d+)?\s*(%|x|bps|pp)?)\s*$",
    re.IGNORECASE)


def _is_figures(col: pd.Series) -> bool:
    if pd.api.types.is_bool_dtype(col):
        return False
    if pd.api.types.is_numeric_dtype(col):
        return True
    vals = [str(v) for v in col.dropna().tolist()[:300]]
    vals = [v for v in vals if v.strip() not in ("", "n/a")]
    return bool(vals) and all(_FIGURE.match(v) for v in vals)


def _dataframe(data=None, *args, **kwargs):
    frame = getattr(data, "data", data)          # a Styler wraps its frame
    if isinstance(frame, pd.DataFrame) and not frame.empty \
            and not isinstance(frame.columns, pd.MultiIndex):
        try:
            cfg = dict(kwargs.get("column_config") or {})
            for c in frame.columns:
                if str(c) not in cfg and _is_figures(frame[c]):
                    cfg[str(c)] = st.column_config.Column(alignment="right")
            kwargs["column_config"] = cfg
        except Exception:
            pass
        if kwargs.get("height") is None and len(frame) <= 40:
            kwargs["height"] = 35 * (len(frame) + 1) + 3
        # Figures arrive as text ("10.59%"), which sorts as text: hand the
        # table numbers that show the same text (qbt/sortable.py).
        try:
            data = SORTABLE.sortable(data, index_shown=not kwargs.get("hide_index"))
        except Exception:
            pass
    return _st_dataframe(data, *args, **kwargs)


st.dataframe = _dataframe


require_password()


# ----------------------------------------------------------------------
# Data loading (cached)
# ----------------------------------------------------------------------
@st.cache_data(show_spinner=False, ttl=3600)
def fetch_market(tickers: tuple, start: str, end: Optional[str],
                 adjusted: bool, want_open: bool, want_div: bool,
                 want_ohlc: bool = False) -> MarketData:
    return load_market_data(list(tickers), start, end, adjusted=adjusted,
                            want_open=want_open, want_dividends=want_div,
                            want_ohlc=want_ohlc)


@st.cache_data(show_spinner=False, ttl=3600)
def fetch_currency_guess(tickers: tuple, ask_yahoo: bool) -> dict:
    """What each instrument is quoted in: Yahoo's answer where it can be
    asked, the ticker's shape where it cannot."""
    return FX.detect_currencies(tickers, None if ask_yahoo else (lambda t: None))


@st.cache_data(show_spinner=False, ttl=3600)
def fetch_fxbook(tickers: tuple, base: str, overrides: tuple, ask_yahoo: bool,
                 start: str, end: Optional[str]) -> "FX.FxBook":
    """Currencies and daily exchange rates for a run. Years before Yahoo's
    rates begin (USD/CAD: 2003-09-17) come from the history stored in
    data/fx, where there is one."""
    book = FX.FxBook.build(list(tickers), base, dict(overrides), start, end,
                           detect=None if ask_yahoo else (lambda t: None))
    if not book.rates.empty:
        book.rates, _hist_notes = FX.extend_with_history(book.rates, book.base)
        book.notes.extend(_hist_notes)
    return book


def tv(html: str, height: int) -> None:
    """Renders a TradingView chart, plus the credit its licence requires.

    Streamlit has marked `components.v1.html` for removal in favour of
    `st.iframe`, which takes a source rather than raw markup. Rather than
    bet on either, this tries the component API and falls back to serving
    the same document through a data URL. Both render in a sandboxed
    iframe, so the embedded script cannot reach the host page either way.
    """
    rendered = False
    try:
        import streamlit.components.v1 as _components
        _components.html(html, height=height + 6, scrolling=False)
        rendered = True
    except Exception:
        rendered = False
    if not rendered:
        try:
            import base64
            src = ("data:text/html;base64,"
                   + base64.b64encode(html.encode("utf-8")).decode("ascii"))
            st.iframe(src, height=height + 6)
            rendered = True
        except Exception as exc:
            st.markdown(
                f'<div class="flag">The interactive chart could not be '
                f'rendered ({exc}). Turn off the interactive option to use '
                f'the static chart.</div>', unsafe_allow_html=True)
    if rendered:
        st.markdown(TV.attribution_html(), unsafe_allow_html=True)


@st.cache_data(show_spinner=False, ttl=3600)
def fetch_yf(tickers: tuple, start: str, end: Optional[str], field: str) -> pd.DataFrame:
    return load_yfinance(list(tickers), start, end, field)


@st.cache_data(show_spinner=False, ttl=3600)
def fetch_vix(start: str, end: Optional[str]) -> Optional[pd.Series]:
    """The CBOE VIX index, for models that condition on volatility.

    A best-effort fetch: if it fails, the caller falls back to whatever the
    person uploaded (or, absent that, the model's own no-signal default)
    rather than breaking the run over one optional series.
    """
    try:
        df = load_yfinance(["^VIX"], start, end, "Close")
        return df.iloc[:, 0].dropna() if not df.empty else None
    except Exception:
        return None


@st.cache_data(show_spinner="Loading market regime data…", ttl=6 * 3600)
def fetch_regime_market() -> Optional[pd.DataFrame]:
    """S&P 500, VIX and Treasury yields for the regime analysis. Best effort:
    None if Yahoo Finance is unreachable, and the tab says so."""
    try:
        return RG.load_market()
    except Exception:
        return None


@st.cache_data(show_spinner=False, ttl=6 * 3600)
def fetch_boc_tbill(series: str) -> Optional[pd.Series]:
    """Canadian 3-month T-bill yields from the Bank of Canada. Best effort:
    None if the Valet API is unreachable, and the sidebar says so."""
    try:
        return BOC.fetch_series(series, "1990-01-01")
    except Exception:
        return None


@st.cache_data(show_spinner=False, ttl=6 * 3600)
def regime_labels(mkt: pd.DataFrame) -> Dict[str, pd.Series]:
    return RG.build_labels(mkt)


def _section(secs, sheet):
    """The frame of a named workbook section, if it was assembled."""
    return next((sec[2] for sec in secs if sec[1] == sheet), None)


def _deferred_book(build):
    """A download callable: the workbook is only built when the button is
    clicked, on Streamlit's download thread, instead of on every rerun of
    the page. Everything it needs is bound into `build` beforehand -- the
    callable must not touch Streamlit or the page's variables, which a
    concurrent rerun may be replacing."""
    def _make():
        try:
            return build()
        except Exception as exc:                       # never a broken download
            buf = io.BytesIO()
            pd.DataFrame({"The workbook could not be built": [str(exc)]}).to_excel(
                buf, index=False)
            return buf.getvalue()
    return _make


def _next_rebalance_for(run):
    """What the latest signal would trade next, for the run on screen.

    The replay costs a second simulation, so it is done once per run and kept
    in the session. Returns (result, error text).
    """
    cached = st.session_state.get("_nextrb")
    if cached is not None and cached[0] == run["stamp"]:
        return cached[1], cached[2]
    nx, err = None, ""
    try:
        c = run["cfg"]
        nx = NR.next_rebalance(
            run["prices"], run["weights"], c.engine, c.costs, run["cash"],
            run.get("rebalance_dates"), run.get("open"), run.get("dividends"),
            run.get("volume"), run.get("fx"), reference=run["result"],
            delistable_assets=({a for a in run["prices"].columns if "^" in str(a)}
                               if c.data.source == "vqc" else None))
    except Exception as exc:
        err = str(exc)
    st.session_state["_nextrb"] = (run["stamp"], nx, err)
    return nx, err


@st.cache_data(show_spinner=False)
def parse_price_files(files: tuple) -> "PI.ImportResult":
    return PI.read_files(list(files))


@st.cache_data(show_spinner=False)
def parse_upload(content: bytes, name: str, sheet: Optional[str]) -> pd.DataFrame:
    """One wide price-like matrix (CSV, Excel or parquet) -> a dated frame."""
    buf = io.BytesIO(content)
    buf.name = name
    return load_file(buf, sheet)


@st.cache_data(show_spinner=False)
def parse_exog(content: bytes, name: str, sheet: Optional[str]) -> pd.DataFrame:
    buf = io.BytesIO(content)
    buf.name = name
    return load_exog(buf, sheet)


@st.cache_data(show_spinner=False)
def parse_weights(content: bytes, name: str, sheet: Optional[str]) -> pd.DataFrame:
    buf = io.BytesIO(content)
    buf.name = name
    return load_target_weights(buf, sheet)


@st.cache_data(show_spinner=False)
def parse_sectors(content: bytes) -> Dict[str, str]:
    """A Symbol, Sector table (VQC's sectors.csv) -> {symbol: sector}.
    Anything unreadable raises; blank sectors are skipped."""
    df = pd.read_csv(io.BytesIO(content))
    cols = {str(c).strip().lower(): c for c in df.columns}
    if "symbol" not in cols or "sector" not in cols:
        raise ValueError("a sectors file needs a Symbol and a Sector column")
    df = df[[cols["symbol"], cols["sector"]]].dropna()
    return {str(a).strip(): str(b).strip() for a, b in zip(df.iloc[:, 0], df.iloc[:, 1])
            if str(b).strip()}


@st.cache_data(show_spinner=False, max_entries=2)
def parse_vqc_bundle(content: bytes, name: str) -> Dict[str, Any]:
    """One .zip with close.csv/open.csv/dividends.csv/weights.csv (VQC's
    Backtest page "Bundle for the studio" download) -> the frames the
    VQC-export source needs. A file that isn't present comes back as None.
    An optional sectors.csv (Symbol, Sector) comes back as a dict, which the
    Attribution tab uses to group contributions by sector.

    A single multi-sheet .xlsx was tried first and dropped: writing this
    much data with pandas' to_excel() took well over a minute regardless of
    engine. A zip of plain CSVs is the same one-file-one-upload convenience
    at a fraction of the cost on both ends.
    """
    out: Dict[str, Optional[pd.DataFrame]] = {
        "close": None, "open": None, "dividends": None, "weights": None,
        "sectors": None, "lookthrough": None}
    with zipfile.ZipFile(io.BytesIO(content)) as zf:
        names = {n.lower(): n for n in zf.namelist()}
        if "sectors.csv" in names:
            try:
                out["sectors"] = parse_sectors(zf.read(names["sectors.csv"]))
            except Exception:
                out["sectors"] = None       # optional: never block a run on it
        if {"lookthrough_holdings.csv", "lookthrough_returns.csv"} <= set(names):
            try:
                out["lookthrough"] = LT.parse(zf.read(names["lookthrough_holdings.csv"]),
                                              zf.read(names["lookthrough_returns.csv"]))
            except Exception as exc:        # optional too, but say why it is missing
                out["lookthrough_error"] = str(exc)
        for key, wanted in (("close", "close.csv"), ("open", "open.csv"),
                            ("dividends", "dividends.csv"), ("weights", "weights.csv")):
            if wanted not in names:
                continue
            data = zf.read(names[wanted])
            buf = io.BytesIO(data)
            buf.name = wanted
            out[key] = (load_target_weights(buf) if key == "weights"
                       else load_file(buf))
    return out


# ----------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------
# ----------------------------------------------------------------------
# Workspace. Two tools that share a data layer: one simulates a strategy,
# the other describes a market. Keeping them apart stops the sidebar from
# holding sixty controls of which forty are irrelevant to what is on screen.
# ----------------------------------------------------------------------
# Which workspaces show is set in config/features.yaml (`enabled: false`
# hides one; its code stays). Markets and Research are hidden by default on
# this branch: see docs/DECISIONS.md.
from qbt.security_review.config import load_features as _load_features
_FEATURES = _load_features()
_ALL_WORKSPACES = [("Security review", "security_review"), ("Backtest", "backtest"),
                   ("Markets", "markets"), ("Research", "research")]
WORKSPACES = [name for name, key in _ALL_WORKSPACES if _FEATURES.get(key, True)] or ["Backtest"]
if st.session_state.get("workspace") not in WORKSPACES:
    st.session_state.pop("workspace", None)
workspace = st.sidebar.radio("Workspace", WORKSPACES, horizontal=True,
                             label_visibility="collapsed", key="workspace")

# The Security review owns its own sidebar and page.
if workspace == "Security review":
    from qbt.security_review import ui as sr_ui
    sr_ui.render()
    st.stop()

# The Research workspace (qbt/lab) owns its own sidebar and page; nothing
# below this point runs for it.
if workspace == "Research":
    from qbt.lab import ui as lab_ui
    lab_ui.render()
    st.stop()

st.sidebar.markdown('<div class="side-label">Settings</div>',
                    unsafe_allow_html=True)

# ======================================================================
# MARKETS WORKSPACE
# ======================================================================
if workspace == "Markets":
    st.sidebar.markdown('<div class="eyebrow">Watchlist</div>',
                        unsafe_allow_html=True)
    _mk_preset_names = ["Custom"] + PRESETS.names()
    mk_preset = st.sidebar.selectbox("Preset", _mk_preset_names, key="mk_preset")
    if mk_preset != st.session_state.get("_mk_applied"):
        st.session_state["_mk_applied"] = mk_preset
        if mk_preset != "Custom":
            st.session_state["mk_tickers"] = "\n".join(
                PRESETS.get(mk_preset)["tickers"])
    st.session_state.setdefault(
        "mk_tickers", "XIC.TO\nXBB.TO\nSPY\nEFA\nEEM\nGLD\nTLT\nVNQ")
    mk_txt = st.sidebar.text_area("Symbols", key="mk_tickers", height=150)
    mk_tickers = [t.strip().upper() for t in
                  mk_txt.replace(",", "\n").replace(";", "\n").split("\n")
                  if t.strip()]

    mc1, mc2 = st.sidebar.columns(2)
    mk_start = mc1.date_input("From", value=date(date.today().year - 5, 1, 1),
                              min_value=date(1970, 1, 1),
                              max_value=date.today(), key="mk_start")
    mk_end = mc2.date_input("To", value=date.today(), min_value=date(1971, 1, 1),
                            max_value=date.today(), key="mk_end")
    mk_base = st.sidebar.selectbox(
        "Reference", mk_tickers or ["n/a"], key="mk_base",
        format_func=lambda t: N.label(t) if t in (mk_tickers or []) else t,
        help="Relative strength, rolling correlation and beta are all "
             "measured against this instrument.")
    mk_win = st.sidebar.number_input(
        "Rolling window (sessions)", 20, 756, 126, 1, key="mk_win",
        help="126 sessions is about six months.")
    mk_run = st.sidebar.button("Load markets", key="mk_run")

    st.markdown(
        '<div class="masthead"><div><h1>Markets</h1>'
        '<div class="sub">Market monitor</div></div></div>', unsafe_allow_html=True)

    if mk_run and mk_tickers:
        try:
            with st.spinner("Loading prices..."):
                raw = fetch_market(tuple(mk_tickers), str(mk_start), str(mk_end),
                                   True, False, False, True)
                mk_prices, mk_quality = clean_prices(raw.close, DataConfig(
                    tickers=mk_tickers, start=str(mk_start), end=str(mk_end)))
            st.session_state["mk_data"] = {
                "prices": mk_prices, "quality": mk_quality, "market": raw,
                "base": mk_base, "window": int(mk_win),
                "stamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
            }
        except Exception as exc:
            st.error(f"Could not load: {exc}")

    mk = st.session_state.get("mk_data")
    if mk is None:
        note("Enter a watchlist on the left and load it. Everything on this "
             "screen is derived from prices, so it works for any instrument "
             "the backtester can load: no fundamentals, and nothing "
             "that silently comes back empty for half a list.")
        eyebrow("What this shows")
        _rows = [
            ("Performance", "Return over ten standard horizons, with anything "
                            "beyond a year annualized and anything the history "
                            "does not cover left blank."),
            ("Risk", "Volatility, drawdown, skew and how far each name sits "
                     "below its own high right now."),
            ("Relationships", "Relative strength against a reference, rolling "
                              "correlation and beta, and the most and least "
                              "correlated pairs."),
            ("Seasonality", "Average return by calendar month, with the number "
                            "of years behind each average shown alongside."),
        ]
        _c = st.columns(2, gap="large")
        for i, (t, b) in enumerate(_rows):
            with _c[i % 2]:
                st.markdown(f'<div class="route"><div class="t">{t}</div>'
                            f'<div class="b">{b}</div></div>',
                            unsafe_allow_html=True)
        st.stop()

    prices = mk["prices"]
    base = mk["base"] if mk["base"] in prices.columns else (
        prices.columns[0] if len(prices.columns) else None)
    win = mk["window"]
    if prices.empty or base is None:
        st.error("No usable price data for that watchlist.")
        st.stop()

    st.markdown(
        f'<div class="runbar"><span class="lead">{len(prices.columns)} '
        f'instruments</span>'
        f'<span class="item">{prices.index[0].date()} &rarr; '
        f'{prices.index[-1].date()}</span>'
        f'<span class="item">reference <b>{base}</b></span>'
        f'<span class="item">rolling {win} sessions</span>'
        f'<span class="item">loaded {mk["stamp"]}</span></div>',
        unsafe_allow_html=True)

    mtabs = st.tabs(["Snapshot", "Screener", "Groups", "Chart", "Performance",
                     "Risk", "Relationships", "Seasonality", "Data"])

    # ---------------- Snapshot / Screener / Groups ------------------------
    # (qbt/snapshot_ui.py, qbt/groups_ui.py)
    from qbt import snapshot_ui as SNUI
    from qbt import groups_ui as GRUI

    def _group_loader(tk: tuple):
        raw_g = fetch_market(tuple(tk), str(mk_start), str(mk_end),
                             True, False, False, False)
        px_g, _q = clean_prices(raw_g.close, DataConfig(
            tickers=list(tk), start=str(mk_start), end=str(mk_end)))
        return px_g, [t for t in tk if t not in px_g.columns]

    with mtabs[0]:
        SNUI.render_snapshot(prices, base, N.label)
    with mtabs[1]:
        SNUI.render_screener(prices, N.label)
    with mtabs[2]:
        GRUI.render_groups(_group_loader, N.label)
    mtabs = mtabs[3:]

    # ---------------- Chart ----------------
    with mtabs[0]:
        mkt = mk.get("market")
        pick_one = st.selectbox("Instrument", list(prices.columns), key="mk_one",
                                format_func=N.label)
        cc1, cc2 = st.columns([1, 3])
        style = cc1.radio("Style", ["Candles", "Line"], horizontal=True,
                          key="mk_style")
        show_vol = cc2.checkbox("Show volume", value=True, key="mk_vol")

        have_ohlc = (mkt is not None and mkt.high is not None
                     and mkt.low is not None and mkt.open is not None
                     and pick_one in (mkt.high.columns if mkt.high is not None else []))
        if style == "Candles" and have_ohlc:
            frame = pd.DataFrame({
                "Open": mkt.open[pick_one], "High": mkt.high[pick_one],
                "Low": mkt.low[pick_one], "Close": prices[pick_one],
            }).dropna()
            vol = (mkt.volume[pick_one] if (show_vol and mkt.volume is not None
                                            and pick_one in mkt.volume.columns)
                   else None)
            tv(TV.candles(frame, vol, N.label(pick_one), height=480), 480)
        else:
            if style == "Candles":
                st.markdown('<div class="flag">High and low prices were not '
                            'available for this instrument, so it is drawn as '
                            'a line.</div>', unsafe_allow_html=True)
            tv(TV.line({pick_one: prices[pick_one].dropna()}, N.label(pick_one),
                       height=440), 440)

        eyebrow("Compare")
        cmp_pick = st.multiselect("Instruments", list(prices.columns),
                                  default=list(prices.columns)[:3],
                                  key="mk_cmp", format_func=N.label)
        if cmp_pick:
            # Rebase on the period every selection shares. Anchoring each
            # line to its own first value puts them at 100 on different
            # dates, and the comparison then measures nothing: an
            # instrument that listed later appears to start level with one
            # that had already been running for years.
            rebased = align_results({c: prices[c].dropna() for c in cmp_pick})
            if rebased.empty:
                st.markdown('<div class="flag">These instruments share no '
                            'overlapping history, so they cannot be compared '
                            'on one chart.</div>', unsafe_allow_html=True)
            else:
                tv(TV.line({N.label(c): rebased[c] for c in rebased.columns},
                           f"Rebased to 100 at {rebased.index[0].date()}",
                           height=420), 420)
                if len(rebased) < len(prices):
                    note(f"Common period only: {rebased.index[0].date()} "
                         f"onward, which is as far back as every selected "
                         f"instrument has data.")

    # ---------------- Performance ----------------
    with mtabs[1]:
        eyebrow("Return by horizon")
        grid = MON.performance_grid(prices)
        hcols = [c for c in grid.columns if c != "Instrument"]
        disp_grid = grid.copy()
        disp_grid["Instrument"] = disp_grid["Instrument"].map(N.label)
        st.dataframe(heat(disp_grid, hcols), use_container_width=True,
                     hide_index=True, height=min(620, 60 + 36 * len(grid)))
        note("Horizons beyond one year are annualized; shorter ones are "
             "cumulative. A blank means the history does not reach that far "
             "back: the window is omitted rather than measured over a "
             "shorter span under a longer label.")

        eyebrow("Rebased to 100")
        pick = st.multiselect("Instruments", list(prices.columns),
                              default=list(prices.columns)[:6], key="mk_norm",
                              format_func=N.label)
        if pick:
            reb = align_results({c: prices[c].dropna() for c in pick})
            if reb.empty:
                st.markdown('<div class="flag">These instruments share no '
                            'overlapping history.</div>',
                            unsafe_allow_html=True)
            else:
                st.plotly_chart(
                    C.equity_curve(reb.rename(columns=N.label_map(reb.columns)), True,
                                   f"Rebased to 100 at {reb.index[0].date()}"),
                    use_container_width=True, config={"displaylogo": False})

        eyebrow("Risk against return")
        rr = MON.risk_return_points(prices)
        if not rr.empty:
            plot = rr.copy()
            plot["Volatility"] *= 100; plot["Return"] *= 100
            st.plotly_chart(
                C.scatter_points(plot, "Volatility", "Return", "Instrument",
                                 "Annualized, over the loaded period"),
                use_container_width=True, config={"displaylogo": False})

    # ---------------- Risk ----------------
    with mtabs[2]:
        eyebrow("Risk profile")
        rg = MON.risk_grid(prices, window=win)
        disp = rg.copy()
        if "Instrument" in disp:
            disp["Instrument"] = disp["Instrument"].map(N.label)
        for c in ("Volatility", "Vol (recent)", "Max Drawdown",
                  "Current Drawdown", "% Positive Days"):
            if c in disp:
                disp[c] = disp[c].map(
                    lambda v: "n/a" if pd.isna(v) else f"{v*100:+.2f}%")
        for c in ("Sharpe", "Sortino", "Skew", "Excess Kurtosis"):
            if c in disp:
                disp[c] = disp[c].map(
                    lambda v: "n/a" if pd.isna(v) else f"{v:.2f}")
        st.dataframe(signed(disp, ["Volatility", "Vol (recent)", "Max Drawdown",
                                   "Current Drawdown", "Sharpe", "Sortino"]),
                     use_container_width=True, hide_index=True)

        eyebrow("Distance from the high")
        dd = MON.drawdown_summary(prices)
        if not dd.empty:
            st.plotly_chart(
                C.bar_series(dd["Instrument"].map(N.label),
                             (dd["Current Drawdown"]*100).tolist(),
                             "Current drawdown", "%"),
                use_container_width=True, config={"displaylogo": False})
            d2 = dd.copy()
            d2["Instrument"] = d2["Instrument"].map(N.label)
            for c in ("Current Drawdown", "Max Drawdown"):
                d2[c] = d2[c].map(lambda v: f"{v*100:+.2f}%")
            st.dataframe(signed(d2, ["Current Drawdown", "Max Drawdown"]),
                         use_container_width=True, hide_index=True)

        eyebrow("Underwater")
        upick = st.multiselect("Instruments ", list(prices.columns),
                               default=list(prices.columns)[:4], key="mk_uw",
                               format_func=N.label)
        if upick:
            st.plotly_chart(
                C.underwater({N.label(c): prices[c].dropna() for c in upick}),
                use_container_width=True, config={"displaylogo": False})

    # ---------------- Relationships ----------------
    with mtabs[3]:
        base_label = N.label(base)
        eyebrow(f"Relative to {base_label}")
        rel = MON.relative_strength(prices, base)
        rel = rel.drop(columns=[base], errors="ignore")
        if not rel.empty:
            st.plotly_chart(
                C.equity_curve(rel.rename(columns=N.label_map(rel.columns)), False,
                               f"Ratio to {base_label}, rebased to 100"),
                use_container_width=True, config={"displaylogo": False})
            note("A rising line is outperformance against the reference, "
                 "which is a different question from whether the instrument "
                 "itself rose.")

        eyebrow("Correlation")
        _mcf = st.radio(
            "Correlation of", ["Daily returns", "Weekly returns", "Monthly returns"],
            index=2, horizontal=True, key="mkcorrfreq",
            help="Daily correlations are biased toward zero when a security "
                 "trades thinly (stale prices show as 0% days) or on a "
                 "different clock (Canada or Asia against the US). "
                 "Compounding to weekly or monthly returns lets the delayed "
                 "moves catch up.").split()[0]
        # Each instrument on its own calendar, so a holiday on one exchange
        # never erases a day's return on another.
        _mret = RS.returns_from_prices(prices, _mcf)
        _mret.columns = list(prices.columns)
        _mcorr = _mret.corr(min_periods=12)
        _mn = int(_mret.dropna().shape[0])
        st.plotly_chart(
            C.correlation_matrix(
                _mcorr, f"Correlation of {_mcf.lower()} returns"
                        f"{f', {_mn:,} shared observations' if _mn else ''}"),
            use_container_width=True, config={"displaylogo": False})
        if _mn < 36:
            note(f"Only {_mn} {_mcf.lower()} observations are shared by every "
                 f"instrument, so these correlations are imprecise. Widen the "
                 f"date range or use a finer frequency.")
        else:
            note("Each pair uses every date both instruments have data. A "
                 "blank cell has fewer than 12 shared observations. Rolling "
                 "correlation and beta below stay on daily returns.")
        pairs = MON.correlation_pairs(prices, 8, returns=_mret)

        def _label_pair(p: str) -> str:
            a, _, b = p.partition(" / ")
            return f"{N.label(a)}  /  {N.label(b)}" if b else p

        pc1, pc2 = st.columns(2)
        with pc1:
            st.markdown("**Most correlated**")
            if not pairs["highest"].empty:
                h = pairs["highest"].copy()
                h["Pair"] = h["Pair"].map(_label_pair)
                h["Correlation"] = h["Correlation"].map(lambda v: f"{v:.3f}")
                st.dataframe(h, use_container_width=True, hide_index=True)
        with pc2:
            st.markdown("**Least correlated**")
            if not pairs["lowest"].empty:
                l = pairs["lowest"].copy()
                l["Pair"] = l["Pair"].map(_label_pair)
                l["Correlation"] = l["Correlation"].map(lambda v: f"{v:.3f}")
                st.dataframe(signed(l, ["Correlation"]),
                             use_container_width=True, hide_index=True)

        eyebrow(f"Rolling correlation with {base_label}")
        rc = MON.rolling_correlation(prices, base, win)
        if not rc.empty:
            st.plotly_chart(C.multi_line(rc.rename(columns=N.label_map(rc.columns)),
                                         f"{win}-session correlation", ref=0.0),
                            use_container_width=True,
                            config={"displaylogo": False})
        eyebrow(f"Rolling beta to {base_label}")
        rb = MON.rolling_beta(prices, base, win)
        if not rb.empty:
            st.plotly_chart(C.multi_line(rb.rename(columns=N.label_map(rb.columns)),
                                         f"{win}-session beta", ref=1.0),
                            use_container_width=True,
                            config={"displaylogo": False})

    # ---------------- Seasonality ----------------
    with mtabs[4]:
        eyebrow("Average return by calendar month")
        se = MON.seasonality(prices)
        if not se.empty:
            se_disp = (se * 100).round(2).reset_index().rename(columns={"index": "Instrument"})
            se_disp["Instrument"] = se_disp["Instrument"].map(N.label)
            st.dataframe(heat(se_disp, list(se.columns), pct=False),
                         use_container_width=True, hide_index=True)
            counts = MON.seasonality_counts(prices)
            st.dataframe(pd.DataFrame({
                "Instrument": [N.label(t) for t in counts.index],
                "Years of data": counts.values}),
                use_container_width=True, hide_index=True)
        st.markdown(
            '<div class="flag">Twenty years of history gives twenty '
            'observations per month, and a single crash lands in one of '
            'them. This describes what happened; it does not forecast. The '
            'years-of-data column is there because a two-year average is a '
            'coincidence, not a pattern.</div>', unsafe_allow_html=True)

    # ---------------- Data ----------------
    with mtabs[5]:
        eyebrow("Coverage")
        cov = mk["quality"].per_asset.copy()
        if "Instrument" in cov:
            cov["Instrument"] = cov["Instrument"].map(N.label)
        st.dataframe(cov, use_container_width=True, hide_index=True)
        for wmsg in mk["quality"].warnings[:20]:
            st.markdown(f'<div class="flag">{wmsg}</div>',
                        unsafe_allow_html=True)
        eyebrow("Download")
        d1, d2, d3 = st.columns(3)
        d1.download_button("Prices (CSV)", prices.to_csv().encode("utf-8"),
                           "watchlist_prices.csv", "text/csv", key="mkp")
        d2.download_button("Performance grid (CSV)",
                           MON.performance_grid(prices).to_csv(index=False)
                           .encode("utf-8"), "performance.csv", "text/csv",
                           key="mkg")
        d3.download_button("Risk grid (CSV)",
                           MON.risk_grid(prices, window=win).to_csv(index=False)
                           .encode("utf-8"), "risk.csv", "text/csv", key="mkr")
    st.stop()


with st.sidebar.expander("Presets", expanded=False):
    _saved = STORE.list_presets()
    if _saved:
        _names = [r["name"] for r in _saved]
        _pick = st.selectbox("Saved presets", _names, key="preset_pick")
        _meta = next((r for r in _saved if r["name"] == _pick), {})
        st.markdown(
            f'<div class="note">{_meta.get("strategy","")} \u00b7 saved '
            f'{_meta.get("saved","")}'
            + (f'<br>{_meta.get("note")}' if _meta.get("note") else "")
            + "</div>", unsafe_allow_html=True)
        pc1, pc2 = st.columns(2)
        if pc1.button("Load", key="preset_load"):
            _payload = STORE.load(_pick)
            if _payload:
                try:
                    st.session_state["loaded_cfg"] = RunConfig.from_dict(
                        _payload.get("config", {}))
                    st.session_state["loaded_rules"] = _payload.get("rules", [])
                    st.success(f"Loaded \u201c{_pick}\u201d.")
                except Exception as exc:
                    st.error(f"Could not load: {exc}")
        if pc2.button("Delete", key="preset_del"):
            ok, msg = STORE.delete(_pick)
            (st.success if ok else st.error)(msg)
            st.rerun()
    else:
        st.markdown('<div class="note">No presets saved yet. Run a backtest, '
                    'then save it from the Export tab.</div>',
                    unsafe_allow_html=True)

    if STORE.is_ephemeral():
        st.markdown(
            '<div class="flag">This host rebuilds its disk on every deploy, '
            'so saved presets do not survive a redeploy or a reboot. Export '
            'the file below and keep it in the repository.</div>',
            unsafe_allow_html=True)

    st.download_button("Export all presets", STORE.export_all(),
                       "qbt_presets.json", "application/json",
                       key="preset_export")
    _up = st.file_uploader("Restore from file", type=["json"], key="preset_import")
    if _up is not None and st.button("Restore", key="preset_restore"):
        ok, msg = STORE.import_all(_up.getvalue().decode("utf-8"))
        (st.success if ok else st.error)(msg)
        st.rerun()

with st.sidebar.expander("Import a configuration file", expanded=False):
    up_cfg = st.file_uploader("YAML file", type=["yaml", "yml"], key="cfgup")
    if up_cfg is not None and st.button("Apply configuration"):
        try:
            st.session_state["loaded_cfg"] = RunConfig.from_yaml(
                up_cfg.read().decode("utf-8"))
            st.success("Configuration loaded.")
        except Exception as exc:
            st.error(f"Could not read the file: {exc}")

loaded: Optional[RunConfig] = st.session_state.get("loaded_cfg")
d0 = loaded.data if loaded else DataConfig()
e0 = loaded.engine if loaded else EngineConfig()
c0 = loaded.costs if loaded else CostConfig()
s0 = loaded.strategy if loaded else StrategyConfig()
x0 = loaded.exog if loaded else ExogConfig()

# --- Data ---
st.sidebar.markdown('<div class="eyebrow">Data</div>', unsafe_allow_html=True)
SOURCES = ["Yahoo Finance", "File (CSV / Excel)", "VQC export", "Return stream"]
_RS_CUR_OFF = "Off (each in its own currency)"
_RS_BASES = ["CAD", "USD", "EUR", "GBP", "CHF", "JPY", "AUD"]
_src_idx = {"yfinance": 0, "upload": 1, "vqc": 2, "returns": 3}.get(d0.source, 0)
source = st.sidebar.radio("Source", SOURCES, index=_src_idx,
                          label_visibility="collapsed",
                          help="\u201cReturn stream\u201d skips prices and signals "
                               "entirely: upload periodic returns and get the "
                               "statistics on that track record.")

# ======================================================================
# Return stream mode: no prices, no signals, no simulation.
# ======================================================================
if source == "Return stream":
    st.sidebar.markdown('<div class="eyebrow">Return stream</div>',
                        unsafe_allow_html=True)
    rs_from = st.sidebar.radio(
        "Returns from", ["Upload a file", "Yahoo Finance"], key="rsfrom",
        horizontal=True,
        help="A file of periodic returns you already have, or prices "
             "downloaded from Yahoo Finance and turned into total returns "
             "(dividends reinvested).")

    rfile = None
    rsheet = None
    scale = "auto"
    day_first = None
    yf_tickers: List[str] = []
    yf_freq = "Daily"
    rs_base_ccy = ""
    if rs_from == "Upload a file":
        rfile = st.sidebar.file_uploader("Returns file",
                                         type=["csv", "xlsx", "xls", "txt"], key="rsup")
        if rfile is not None and rfile.name.lower().endswith((".xlsx", ".xls")):
            try:
                names = RS.sheet_names(rfile.getvalue())
            except Exception:
                names = []
            if len(names) > 1:
                rsheet = st.sidebar.selectbox(
                    "Sheet", names, key="rssheet",
                    help="The first sheet with a readable date column and "
                         "numbers is used automatically if you don't pick one.")

        scale_label = st.sidebar.selectbox(
            "Value scale", ["Detect automatically", "Decimals (0.0213)",
                            "Percentages (2.13)"],
            help="Only override if the automatic reading is wrong.")
        scale = {"Detect automatically": "auto", "Decimals (0.0213)": "decimal",
                 "Percentages (2.13)": "percentage"}[scale_label]

        order_label = st.sidebar.selectbox(
            "Date order in file", ["Auto-detect", "Day first (31/12/2024)",
                                   "Month first (12/31/2024)"], key="rsorder",
            help="Only matters for dates like 05/06/2020 where day and month "
                 "could both be valid. Auto-detect picks the reading that gives "
                 "the more regular spacing; if the dates below look shifted by "
                 "a month, switch this.")
        day_first = {"Auto-detect": None, "Day first (31/12/2024)": True,
                     "Month first (12/31/2024)": False}[order_label]
    else:
        rs_preset = st.sidebar.selectbox(
            "Preset universe", ["Custom", PRESETS.ALL_PRESETS] + PRESETS.names(),
            key="rs_preset",
            help="Fills the tickers below with a ready-made set. They stay "
                 "editable. The Results tab compares up to 10 at a time; the "
                 "Diversification tab takes them all. “All presets” "
                 "takes every ticker any preset names, once each.")
        if rs_preset != st.session_state.get("_rs_preset_applied"):
            st.session_state["_rs_preset_applied"] = rs_preset
            if rs_preset == PRESETS.ALL_PRESETS:
                st.session_state["rsyft"] = ", ".join(PRESETS.all_tickers())
                # Canadian and US listings side by side: compare them in one
                # currency unless one was already chosen.
                if st.session_state.get("rs_base", _RS_CUR_OFF) == _RS_CUR_OFF:
                    st.session_state["rs_base"] = "CAD"
            elif rs_preset != "Custom":
                st.session_state["rsyft"] = ", ".join(PRESETS.get(rs_preset)["tickers"])
        if rs_preset == PRESETS.ALL_PRESETS:
            st.sidebar.markdown(
                f'<div class="note">{len(PRESETS.all_tickers())} tickers from '
                f'{len(PRESETS.names())} presets, each once.</div>',
                unsafe_allow_html=True)
        elif rs_preset != "Custom":
            st.sidebar.markdown(
                f'<div class="note">{PRESETS.get(rs_preset).get("note", "")}</div>',
                unsafe_allow_html=True)
        st.session_state.setdefault("rsyft", "SPY, QQQ, TLT, GLD")
        yf_text = st.sidebar.text_input(
            "Tickers", key="rsyft",
            help="Comma-separated Yahoo Finance symbols: .TO for Toronto "
                 "listings (XIU.TO), ^ for indices (^GSPC). Up to 10 can be "
                 "analysed side by side.")
        yf_tickers = list(dict.fromkeys(
            t.strip().upper() for t in yf_text.replace(";", ",").split(",")
            if t.strip()))
        yf_freq = st.sidebar.selectbox(
            "Return frequency", ["Daily", "Weekly", "Monthly"], key="rsyffreq",
            help="Daily returns give the most detail for short stress "
                 "episodes; monthly returns are the convention for comparing "
                 "managers and funds.")
        st.session_state.setdefault("rs_base", _RS_CUR_OFF)
        _rs_base_pick = st.sidebar.selectbox(
            "Base currency", [_RS_CUR_OFF] + _RS_BASES, key="rs_base",
            help="The investor's currency. Each security quoted in another "
                 "currency (SPY for a Canadian investor) is converted into it "
                 "at each day's exchange rate, so its return includes the "
                 "currency move, as the investor lives it. Off keeps every "
                 "return in the currency the security is quoted in.")
        rs_base_ccy = "" if _rs_base_pick == _RS_CUR_OFF else _rs_base_pick
        if not rs_base_ccy and len(yf_tickers) > 1:
            _rs_mixed = sorted({FX.parse_currency(FX.guess_currency(t))[0]
                                for t in yf_tickers})
            if len(_rs_mixed) > 1:
                st.sidebar.markdown(
                    f'<div class="flag">These look to be quoted in different '
                    f'currencies ({", ".join(_rs_mixed)}). Their returns are '
                    f'compared each in its own currency. Pick a base currency '
                    f'above for a like-for-like comparison.</div>',
                    unsafe_allow_html=True)

    rs_capital = st.sidebar.number_input("Base value ($)", 1_000, 1_000_000_000,
                                         100_000, 10_000, key="rscap")

    st.markdown(
        '<div class="masthead"><h1>Quant Backtest Studio</h1>'
        '<div class="sub">Return streams</div></div>',
        unsafe_allow_html=True)

    if rs_from == "Upload a file":
        if rfile is None:
            note("Upload a file of periodic returns: one date column, then one "
                 "column per series. Daily, weekly, monthly or quarterly: the "
                 "frequency is inferred from the dates and drives the "
                 "annualization. Values may be decimals (0.0213) or percentages "
                 "(2.13).<br><br>Long format (date, name, return) is also "
                 "recognized. Or switch the sidebar to Yahoo Finance to analyse "
                 "listed securities directly. This mode analyses the track "
                 "record itself: there is no portfolio to simulate, so "
                 "positions, frictions and parameter tests do not apply.")
            st.download_button("Monthly CSV template", RS.template("monthly"),
                               "returns_template.csv", "text/csv")
            st.stop()
        try:
            rs_raw, rs_meta = RS.load_return_stream(rfile.getvalue(), rfile.name,
                                                    rsheet, day_first)
            rets, rrep = RS.prepare_returns(rs_raw, scale, rs_meta)
        except RS.ReturnStreamError as exc:
            st.error(str(exc))
            st.stop()
        except Exception as exc:
            st.error(f"The file could not be read: {exc}")
            st.stop()
        rs_source = rfile.name
    else:
        if not yf_tickers:
            note("Enter one or more Yahoo Finance tickers in the sidebar.")
            st.stop()
        try:
            with st.spinner("Downloading prices from Yahoo Finance…"):
                yf_px = fetch_yf(tuple(yf_tickers), "1970-01-01", None, "Close")
        except Exception as exc:
            st.error(f"Yahoo Finance download failed: {exc}")
            st.stop()
        yf_missing = [t for t in yf_tickers
                      if t not in yf_px.columns or yf_px[t].dropna().empty]
        yf_px = yf_px[[t for t in yf_tickers if t not in yf_missing]]
        if yf_px.empty:
            st.error("No data came back for any of these tickers. Check the "
                     "symbols (.TO suffix for Canada, ^ for indices).")
            st.stop()
        _rs_fx_notes: List[str] = []
        if rs_base_ccy:
            try:
                with st.spinner("Loading exchange rates..."):
                    _rs_fx = fetch_fxbook(tuple(yf_px.columns), rs_base_ccy, (), True,
                                          "1970-01-01", None)
                _first = {c: yf_px[c].first_valid_index() for c in yf_px.columns}
                yf_px = _rs_fx.convert_frame(yf_px)
            except Exception as exc:
                st.error(f"Exchange rates could not be loaded: {exc}")
                st.stop()
            _foreign = [c for c in yf_px.columns if _rs_fx.currency_of(c) != rs_base_ccy
                        or _rs_fx.scale.get(str(c).upper(), 1.0) != 1.0]
            if _foreign:
                _by = {}
                for c in _foreign:
                    _by.setdefault(_rs_fx.currency_of(c), []).append(str(c))
                _rs_fx_notes.append(
                    f"Converted to {rs_base_ccy} at each day's exchange rate: "
                    + "; ".join(f"{', '.join(v)} (quoted in {k})" for k, v in _by.items())
                    + ". Their returns include the currency move.")
                _late: Dict[str, List[str]] = {}
                for c in _foreign:
                    _f = yf_px[c].first_valid_index()
                    if _f is not None and _f > _first[c] + pd.Timedelta(days=10):
                        _late.setdefault(str(_f.date()), []).append(str(c))
                for _d, _names in _late.items():
                    _rs_fx_notes.append(
                        f"The exchange rate starts {_d}, later than the price history "
                        f"of {len(_names)} securit{'ies' if len(_names) != 1 else 'y'}, "
                        f"so in {rs_base_ccy} they begin then: {', '.join(_names)}.")
            else:
                _rs_fx_notes.append(f"Every security is already quoted in {rs_base_ccy}: "
                                    f"nothing to convert.")
            if any(v == "guessed from ticker" for k, v in _rs_fx.source.items()
                   if k in {str(c).upper() for c in yf_px.columns}):
                _rs_fx_notes.append("Some currencies were guessed from the ticker suffix "
                                    "because Yahoo did not say.")
            _rs_fx_notes += list(_rs_fx.notes)
            yf_px = yf_px.dropna(how="all")
        try:
            rets, rrep = RS.prepare_returns(
                RS.returns_from_prices(yf_px, yf_freq), "decimal", {})
        except RS.ReturnStreamError as exc:
            st.error(str(exc))
            st.stop()
        if yf_missing:
            rrep.warnings.insert(0, "No data for " + ", ".join(yf_missing)
                                 + ": left out.")
        if yf_freq != "Daily":
            rrep.warnings.append(
                f"The latest {yf_freq.lower()[:-2]} is still in progress, so "
                f"its return is to date only.")
        rrep.warnings.extend(_rs_fx_notes)
        rs_source = "Yahoo Finance: " + ", ".join(yf_px.columns) + (
            f" (in {rs_base_ccy})" if rs_base_ccy else "")

    cols = list(rets.columns)
    ppy = rrep.periods_per_year

    # Risk-free rate for Sharpe, Sortino and alpha. Zero credits a portfolio
    # with the cash yield as though it were skill: over a long history that
    # puts most of a T-bill's return into a low-beta portfolio's alpha.
    _RF_OPTS = (["US 3-month T-bill (historical)", "Canada 3-month T-bill (Bank of Canada)",
                 "Fixed annual rate", "None (0%)"]
                + [f"Column: {c}" for c in cols])
    rf_choice = st.sidebar.selectbox(
        "Risk-free rate", _RF_OPTS, key="rs_rf",
        help="What Sharpe, Sortino and alpha are measured in excess of. The "
             "T-bill option uses the historical US 3-month Treasury bill "
             "yield (Yahoo Finance ^IRX), each period earning the yield known "
             "at its start. A column of your file (a Canadian T-bill series, "
             "say) is read as per-period returns, like the other columns.")
    rs_rf: M.RiskFree = 0.0
    rf_label = "0% (none)"
    if rf_choice.startswith("US 3-month"):
        _mkt_rf = fetch_regime_market()
        if _mkt_rf is not None and "^IRX" in _mkt_rf and _mkt_rf["^IRX"].notna().any():
            rs_rf = M.rf_from_yield(_mkt_rf["^IRX"], rets.index)
            rf_label = "US 3-month T-bill (^IRX), historical"
            _irx0 = _mkt_rf["^IRX"].dropna().index[0]
            if rets.index[0] < _irx0 - pd.Timedelta(days=40):
                st.sidebar.markdown(
                    f'<div class="flag">T-bill history starts {_irx0.date()}: '
                    f'earlier periods use 0%.</div>', unsafe_allow_html=True)
        else:
            st.sidebar.markdown('<div class="flag">T-bill yields could not be '
                                'downloaded: 0% is used.</div>',
                                unsafe_allow_html=True)
    elif rf_choice.startswith("Canada 3-month"):
        _boc = fetch_boc_tbill(BOC.TBILL_DAILY)
        if _boc is None or _boc.empty:
            _boc = fetch_boc_tbill(BOC.TBILL_MONTHLY)
        if _boc is not None and not _boc.empty:
            rs_rf = M.rf_from_yield(_boc, rets.index)
            rf_label = "Canada 3-month T-bill (Bank of Canada), historical"
        else:
            st.sidebar.markdown('<div class="flag">Bank of Canada yields could not '
                                'be downloaded: 0% is used. A T-bill column in '
                                'your file works too.</div>', unsafe_allow_html=True)
    elif rf_choice == "Fixed annual rate":
        _rate = st.sidebar.number_input("Annual risk-free rate (%)", -5.0, 25.0,
                                        2.0, 0.25, key="rs_rf_rate") / 100.0
        rs_rf, rf_label = _rate, f"{_rate * 100:.2f}% a year"
    elif rf_choice.startswith("Column: "):
        _rc = rf_choice[len("Column: "):]
        rs_rf, rf_label = rets[_rc], f"column \u201c{_rc}\u201d of the file"

    # ------------------------------------------------------------------
    # What to analyse, and over which dates.
    # ------------------------------------------------------------------
    c1, c2 = st.columns([2.2, 1])
    _default = cols[:10] if rs_from == "Yahoo Finance" else cols[:1]
    sel = c1.multiselect(
        "Series analysed", cols, default=_default, max_selections=10,
        key=f"rssel_{'|'.join(cols)}",
        help="Up to 10 series, shown side by side. Detailed charts are drawn "
             "for one of them at a time.")
    bench_opts = ["None"] + [c for c in cols if c not in sel]
    bench_col = c2.selectbox("Compare against", bench_opts, key="rsbench")
    bench_col = None if bench_col == "None" else bench_col
    if not sel:
        note("Pick at least one series to analyse.")
        st.stop()

    d_min, d_max = rets.index.min().date(), rets.index.max().date()
    d1, d2, d3 = st.columns([1, 1, 1.2])
    _dk = f"{d_min}_{d_max}"
    start_d = d1.date_input("From", value=d_min, min_value=d_min,
                            max_value=d_max, key=f"rsd0_{_dk}")
    end_d = d2.date_input("To", value=d_max, min_value=d_min,
                          max_value=d_max, key=f"rsd1_{_dk}")
    with d3:
        st.write("")
        common = st.toggle(
            "Common period only", value=False, key="rscommon",
            help="Off: each series is measured over its own history inside "
                 "the dates above. On: every series, and the benchmark, is "
                 "cut to the dates they all share, for a like-for-like "
                 "comparison.")
    if start_d >= end_d:
        st.error("The start date must be before the end date.")
        st.stop()

    try:
        rs_win = RS.analysis_windows(rets, sel, bench_col, start_d, end_d, common)
    except RS.ReturnStreamError as exc:
        st.error(str(exc))
        st.stop()

    series: Dict[str, pd.Series] = rs_win["series"]
    names = list(series)
    r_bench = rs_win["bench"]
    if r_bench is None:
        bench_col = None
    eqs = {n: RS.equity_from_returns(r, rs_capital) for n, r in series.items()}
    eq_bench = RS.equity_from_returns(r_bench, rs_capital) if bench_col else None
    stats_all = {n: M.summary(r, eqs[n], r_bench, None, None, rs_rf, ppy)
                 for n, r in series.items()}
    bstats = (M.summary(r_bench, eq_bench, None, None, None, rs_rf, ppy)
              if bench_col else {})
    rs_start, rs_end = rs_win["start"], rs_win["end"]
    rs_n = max(len(r) for r in series.values())
    everyone = dict(series)
    if bench_col:
        everyone[bench_col] = r_bench

    a, b, c, d = st.columns(4)
    with a:
        dial("Frequency", rrep.frequency.capitalize(), f"{ppy} periods/year")
    with b:
        dial("Observations", f"{rs_n:,}",
             f"{len(names)} series" if len(names) > 1 else "")
    with c:
        dial("Period", str(rs_start.date()), f"to {rs_end.date()}")
    with d:
        if rs_from == "Yahoo Finance":
            dial("Source", "Yahoo Finance",
                 f"total return in {rs_base_ccy}, dividends reinvested" if rs_base_ccy
                 else "total return, dividends reinvested")
        else:
            dial("Scale read", rrep.scale.capitalize())
    if rs_from == "Upload a file":
        note(f"Dates read from “{rrep.date_column}”, "
             f"{rrep.date_convention}. If the period above looks shifted by a "
             f"month from what you expect, set “Date order in file” "
             f"in the sidebar.")
    for w in rrep.warnings + rs_win["notes"]:
        st.markdown(f'<div class="flag">{w}</div>', unsafe_allow_html=True)

    _rb = [f'<span class="lead">{", ".join(map(str, names[:4]))}'
           f'{f" +{len(names) - 4}" if len(names) > 4 else ""}</span>',
           f'<span class="item">{rs_start.date()} &rarr; {rs_end.date()}</span>',
           f'<span class="item">{rs_n:,} {rrep.frequency} periods</span>']
    if bench_col:
        _rb.append(f'<span class="item">vs <b>{bench_col}</b></span>')
    if len(names) == 1:
        _rc = stats_all[names[0]].get("CAGR", float("nan"))
        if _rc == _rc:
            _rb.append(f'<span class="item">CAGR <b>{M.format_metric("CAGR", _rc)}</b></span>')
    st.markdown(f'<div class="runbar">{"".join(_rb)}</div>', unsafe_allow_html=True)

    # The series the single-series charts, robustness tests and exports use.
    if len(names) > 1:
        focus = st.selectbox(
            "Detailed charts for", names, key="rsfocus",
            help="Heatmap, distribution, rolling Sharpe, drawdown episodes, "
                 "robustness tests and the tearsheet cover one series at a time.")
    else:
        focus = names[0]
    r_main, eq_main, stats = series[focus], eqs[focus], stats_all[focus]
    main_col = focus

    def _pct(v):
        return "n/a" if pd.isna(v) else f"{v * 100:+.2f}%"

    rs_tabs = st.tabs(["Results", "Stress tests", "Market regimes",
                       "Robustness", "Export", "Fund review", "Diversification"])

    # ==================================================================
    # Results
    # ==================================================================
    with rs_tabs[0]:
        if len(names) == 1:
            keys = ["CAGR", "Volatility", "Sharpe", "Max Drawdown", "Calmar", "Sortino"]
            kcols = st.columns(len(keys))
            for col, k in zip(kcols, keys):
                with col:
                    v = stats.get(k, np.nan)
                    tone = ""
                    if k in ("CAGR", "Sharpe", "Calmar", "Sortino"):
                        tone = "pos" if (v == v and v > 0) else "neg"
                    elif k == "Max Drawdown":
                        tone = "neg"
                    sub = ""
                    if bstats:
                        bv = bstats.get(k, np.nan)
                        if bv == bv:
                            sub = f"bench. {M.format_metric(k, bv)}"
                    dial(k, M.format_metric(k, v), sub, tone)
        else:
            eyebrow("Side by side")
            keys = ["CAGR", "Volatility", "Sharpe", "Sortino", "Max Drawdown", "Calmar"]
            _cmp = pd.DataFrame({
                "Series": names + ([bench_col] if bench_col else []),
                "From": [str(series[n].index[0].date()) for n in names]
                        + ([str(r_bench.index[0].date())] if bench_col else []),
                **{k: [M.format_metric(k, stats_all[n].get(k, np.nan)) for n in names]
                      + ([M.format_metric(k, bstats.get(k, np.nan))] if bench_col else [])
                   for k in keys}})
            st.dataframe(_cmp, use_container_width=True, hide_index=True)

        st.write("")
        curves = {n: eqs[n] for n in names}
        if bench_col:
            curves[bench_col] = eq_bench
        logs = st.toggle("Log scale", value=True, key="rslog")
        # Each curve starts at 100 on its own first date. With "Common
        # period only" on, they all start together.
        st.plotly_chart(C.equity_curve(pd.DataFrame(curves) / rs_capital * 100.0,
                                       logs),
                        use_container_width=True, config={"displaylogo": False})
        st.plotly_chart(C.underwater(curves), use_container_width=True,
                        config={"displaylogo": False})

        if len(everyone) > 1:
            eyebrow("Correlation")
            # Only frequencies at or coarser than the data's own can be offered.
            _cf_opts = [f for f, p in (("Daily", 252), ("Weekly", 52), ("Monthly", 12))
                        if p <= ppy and (ppy > 12 or f == "Monthly")]
            if len(_cf_opts) > 1:
                _cf = st.radio(
                    "Correlation of", [f"{f} returns" for f in _cf_opts],
                    index=len(_cf_opts) - 1, horizontal=True, key="rscorrfreq",
                    help="Daily correlations are biased toward zero when a "
                         "security trades thinly (stale prices show as 0% "
                         "days) or on a different clock (Canada or Asia "
                         "against the US). Compounding to weekly or monthly "
                         "returns lets the delayed moves catch up.")
                _cf = _cf.split()[0]
            else:
                _cf = _cf_opts[0] if _cf_opts else "Monthly"
            _corr_src = pd.DataFrame(everyone).dropna()
            if _cf != _cf_opts[0]:
                _corr_src = RS.compound_to(_corr_src, _cf)
            if len(_corr_src) >= 12:
                st.plotly_chart(
                    C.correlation_matrix(
                        _corr_src.corr(),
                        f"Correlation of {_cf.lower()} returns, "
                        f"{len(_corr_src):,} observations "
                        f"({_corr_src.index[0].date()} to {_corr_src.index[-1].date()})"),
                    use_container_width=True, config={"displaylogo": False})
                note("Measured only over the dates every series has data. "
                     "Fewer observations make each correlation less "
                     "precise: with 36 monthly returns, a correlation of 0.5 "
                     "could plausibly be anywhere from about 0.2 to 0.7.")
            else:
                note(f"Only {len(_corr_src)} shared {_cf.lower()} observations: "
                     f"too few to measure correlation. Try a finer frequency "
                     f"or a longer date range.")

        eyebrow("Trailing periods")
        _tr_cols, _tr_ann = {}, {}
        for n, eq in list(eqs.items()) + ([(bench_col, eq_bench)] if bench_col else []):
            t = M.trailing_returns(eq, ppy)
            if not t.empty:
                _tr_cols[n] = t.set_index("Period")["Return"]
                _tr_ann.update(t.set_index("Period")["Annualized"].to_dict())
        if _tr_cols:
            _order = [p for p, _ in M.TRAILING_PERIODS]
            trt = pd.DataFrame(_tr_cols)
            trt = trt.reindex([p for p in _order if p in trt.index])
            if bench_col and len(names) == 1:
                trt["Excess"] = trt[names[0]] - trt[bench_col]
            trt.insert(0, "Annualized", [_tr_ann.get(p, "") for p in trt.index])
            trt = trt.reset_index().rename(columns={"index": "Period"})
            _rc = [c for c in trt.columns if c not in ("Period", "Annualized")]
            st.dataframe(signed(trt.assign(**{c: trt[c].map(_pct) for c in _rc}), _rc),
                         use_container_width=True, hide_index=True)
            note("Periods longer than one year are annualized; shorter ones "
                 "are cumulative. A blank means that series' history does not "
                 "cover the whole window.")

        eyebrow("Calendar years")
        _cy = {}
        for n, r in everyone.items():
            t = M.calendar_years(r)
            if not t.empty:
                _cy[n] = t.set_index("Year")["Return"]
        if _cy:
            cyt = pd.DataFrame(_cy).sort_index()
            if bench_col and len(names) == 1:
                cyt["Excess"] = cyt[names[0]] - cyt[bench_col]
            _rc = list(cyt.columns)
            cyd = cyt.reset_index().rename(columns={"index": "Year"})
            cyd["Year"] = cyd["Year"].astype(str)
            st.dataframe(signed(cyd.assign(**{c: cyd[c].map(_pct) for c in _rc}), _rc),
                         use_container_width=True, hide_index=True)
            note("The first and last years are partial when a series starts "
                 "or ends mid-year.")
            _bars = {n: (cyt[n] * 100).tolist() for n in everyone if n in cyt.columns}
            if len(_bars) == 1:
                st.plotly_chart(C.bar_series([str(y) for y in cyt.index],
                                             list(_bars.values())[0],
                                             "Return by calendar year", "%"),
                                use_container_width=True, config={"displaylogo": False})
            else:
                st.plotly_chart(C.bar_compare([str(y) for y in cyt.index], _bars,
                                              "Return by calendar year", "%"),
                                use_container_width=True, config={"displaylogo": False})

        eyebrow(f"Detail · {focus}" if len(names) > 1 else "Detail")
        left, right = st.columns([1.15, 1])
        with left:
            st.plotly_chart(C.monthly_heatmap(r_main, ppy=ppy),
                            use_container_width=True,
                            config={"displaylogo": False})
        with right:
            st.plotly_chart(C.return_distribution(r_main, ppy=ppy),
                            use_container_width=True,
                            config={"displaylogo": False})
            win = min(ppy, max(6, len(r_main) // 6))
            _u = M.freq_words(ppy)[2]
            st.plotly_chart(
                C.rolling_metric(M.rolling_sharpe(r_main, win, ppy, rs_rf),
                                 "Rolling Sharpe", ref=0.0,
                                 title=f"Rolling Sharpe over {win} {_u}"),
                use_container_width=True, config={"displaylogo": False})

        eyebrow("Full statistics")
        order = list(stats.keys())
        tbl = pd.DataFrame({"Metric": order})
        for n in names:
            tbl[n] = [M.format_metric(k, stats_all[n].get(k, np.nan)) for k in order]
        if bstats:
            tbl[bench_col] = [M.format_metric(k, bstats.get(k, np.nan)) for k in order]
        st.dataframe(tbl, use_container_width=True, hide_index=True)
        if bench_col:
            note(f"Beta, alpha, tracking error and information ratio are "
                 f"measured against “{bench_col}”.")

        eyebrow(f"Main drawdown episodes · {focus}")
        dd = M.drawdown_table(eq_main, 6, ppy)
        if not dd.empty:
            dd["Drawdown"] = dd["Drawdown"].map(lambda v: f"{v*100:.2f}%")
            dd["Recovery"] = dd["Recovery"].astype(str)
        st.dataframe(signed(dd, ["Drawdown"]), use_container_width=True,
                     hide_index=True)

        eyebrow(f"Period returns · {focus}")
        pr = M.monthly_returns(r_main, ppy)
        if not pr.empty:
            st.dataframe(signed((pr * 100).round(2)), use_container_width=True)

    # ==================================================================
    # Stress tests
    # ==================================================================
    with rs_tabs[1]:
        note(f"What each series' own realized returns did inside "
             f"{len(STRESS.DEFAULT_PERIODS)} named historical episodes, from "
             f"1987 to the 2025 tariff tantrum: crashes, bear markets, "
             f"liquidity events, rate shocks, geopolitical events and trade "
             f"policy shocks. For a track record this is often the most "
             f"direct question of all: what did it actually do in 2008, in "
             f"2020, in 2022?")
        _rs_cats = ["All"] + STRESS.CATEGORIES
        _rs_cat = st.selectbox("Category", _rs_cats, key="rs_stress_cat")
        _rs_periods = (STRESS.DEFAULT_PERIODS if _rs_cat == "All"
                       else [p for p in STRESS.DEFAULT_PERIODS if p.category == _rs_cat])
        with st.expander("Add custom periods", expanded=False):
            st.markdown('<div class="note">One per line: '
                        '<code>Name, YYYY-MM-DD, YYYY-MM-DD[, Category]</code>.'
                        '</div>', unsafe_allow_html=True)
            _rs_custom_txt = st.text_area("Custom periods", key="rs_stress_custom",
                                          height=70, label_visibility="collapsed")
            _rs_periods = _rs_periods + STRESS.from_text(_rs_custom_txt)
        _rs_periods = sorted(_rs_periods, key=lambda p: p.start)

        _ev = {n: STRESS.evaluate_periods(r, _rs_periods, r_bench)
               for n, r in series.items()}
        _ev = {n: e for n, e in _ev.items() if not e.empty}
        if bench_col:
            _evb = STRESS.evaluate_periods(r_bench, _rs_periods)
        if not _ev:
            note("No return data to evaluate.")
        else:
            _first = next(iter(_ev.values()))
            mat = _first[["Period", "Category", "Start", "End"]].copy()
            for n, e in _ev.items():
                mat[n] = e["Return"].values
            if bench_col and not _evb.empty:
                mat[bench_col] = _evb["Return"].values
            _vals = [c for c in mat.columns if c not in ("Period", "Category", "Start", "End")]
            mat = mat[mat[_vals].notna().any(axis=1)]
            if mat.empty:
                st.markdown('<div class="flag">None of these periods fall inside '
                            'the dates analysed.</div>', unsafe_allow_html=True)
            else:
                # Headline per series.
                _sum_rows = []
                for n, e in _ev.items():
                    s_ = STRESS.summary_stats(e)
                    if not s_.get("n_covered"):
                        continue
                    row = {"Series": n,
                           "Periods covered": f"{s_['n_covered']} / {s_['n_total']}",
                           "Positive in": s_.get("n_positive", 0),
                           "Median return": s_.get("median_return", np.nan),
                           "Worst period": s_.get("worst_period") or "n/a",
                           "Worst return": s_.get("worst_return", np.nan),
                           "Deepest drawdown": s_.get("worst_drawdown", np.nan)}
                    if "n_vs_benchmark" in s_:
                        row["Beat benchmark in"] = (f"{s_['n_beat_benchmark']} / "
                                                    f"{s_['n_vs_benchmark']}")
                    _sum_rows.append(row)
                if _sum_rows:
                    sdf = pd.DataFrame(_sum_rows)
                    _pc = ["Median return", "Worst return", "Deepest drawdown"]
                    st.dataframe(signed(sdf.assign(**{c: sdf[c].map(_pct) for c in _pc}), _pc),
                                 use_container_width=True, hide_index=True)

                eyebrow("Return in each period")
                _chart = {n: (mat[n] * 100).tolist() for n in _vals}
                st.plotly_chart(
                    C.bar_compare(mat["Period"], _chart, "Return during each period", "%")
                    if len(_chart) > 1 else
                    C.bar_series(mat["Period"], list(_chart.values())[0],
                                 "Return during each period", "%"),
                    use_container_width=True, config={"displaylogo": False})
                disp = mat.copy()
                disp["Start"] = disp["Start"].dt.date
                disp["End"] = disp["End"].dt.date
                st.dataframe(signed(disp.assign(**{c: disp[c].map(_pct) for c in _vals}), _vals),
                             use_container_width=True, hide_index=True)
                _partial = sorted({p for n, e in _ev.items()
                                   for p in e.loc[e["Coverage"] == "Partial", "Period"]})
                if _partial:
                    st.markdown(
                        f'<div class="flag">Only partly inside a series’ '
                        f'dates, so measured over the days available: '
                        f'{", ".join(_partial)}.</div>', unsafe_allow_html=True)
                if not bench_col and len(names) == 1:
                    note("No benchmark is selected, so these figures show this "
                         "series alone. A benchmark shows whether a decline "
                         "here was worse or better than the market's own "
                         "decline over the same window.")

                with st.expander(f"Full detail · {focus}", expanded=False):
                    ev_f = _ev.get(focus)
                    if ev_f is not None:
                        fd = ev_f[ev_f["Coverage"] != "No data"].copy()
                        fd["Start"] = fd["Start"].dt.date
                        fd["End"] = fd["End"].dt.date
                        _fc = ["Return", "Max Drawdown", "Best Day", "Worst Day",
                               "Benchmark Return", "Excess vs Benchmark"]
                        st.dataframe(signed(fd.assign(**{c: fd[c].map(_pct) for c in _fc}), _fc),
                                     use_container_width=True, hide_index=True)
                        _shown = set(fd["Period"])
                        for p in _rs_periods:
                            if p.note and p.name in _shown:
                                note(f"<b>{p.name}</b>: {p.note}")

                st.download_button(
                    "Download stress test results (CSV)",
                    mat.to_csv(index=False).encode("utf-8"),
                    "stress_periods.csv", "text/csv", key="rsdlstress")

        eyebrow("Around dated events")
        from qbt.lab import ui as lab_ui
        lab_ui.event_panel(series, r_bench, periods=_rs_periods, key="rs_ev")

    # ==================================================================
    # Market regimes
    # ==================================================================
    with rs_tabs[2]:
        note("Stress tests look at a handful of dramatic episodes. This looks "
             "at every period in the sample, grouped by the state of the "
             "world at the time: rising or falling rates, recession or "
             "expansion, calm or panicked markets. Each return is assigned "
             "the regime that prevailed over most of the period it covers.")
        mkt = fetch_regime_market()
        if mkt is None:
            st.markdown('<div class="flag">The market data behind the regimes '
                        '(S&P 500, VIX, Treasury yields from Yahoo Finance) '
                        'could not be downloaded. Try again in a moment.</div>',
                        unsafe_allow_html=True)
        else:
            labels = regime_labels(mkt)
            _dims = [k for k in RG.DIMENSIONS if k in labels]
            _choices = ["Overview"] + [RG.DIMENSIONS[k].title for k in _dims]
            _pick = st.selectbox("Regime", _choices, key="rs_regime_dim")

            if _pick == "Overview":
                rows = []
                for k in _dims:
                    dim = RG.DIMENSIONS[k]
                    t = RG.regime_table(everyone, labels[k], dim.order, ppy, rf=rs_rf)
                    t = t[t["Periods"] > 0]
                    for _, r_ in t.iterrows():
                        rows.append({"Dimension": dim.title, "Regime": r_["Regime"],
                                     "Series": r_["Series"], "v": r_["Ann. return"]})
                if rows:
                    ov = (pd.DataFrame(rows)
                          .pivot_table(index=["Dimension", "Regime"], columns="Series",
                                       values="v", sort=False)
                          .reindex(columns=list(everyone)))
                    _ord = [(RG.DIMENSIONS[k].title, lab) for k in _dims
                            for lab in RG.DIMENSIONS[k].order]
                    ov = ov.reindex([i for i in _ord if i in ov.index]).reset_index()
                    _vc = list(everyone)
                    st.dataframe(heat(ov, _vc), use_container_width=True,
                                 hide_index=True, height=min(760, 38 + 35 * len(ov)))
                    note("Annualized return of each series while each regime "
                         "prevailed. Pick a regime above for volatility, "
                         "Sharpe, hit rate and how much time each state "
                         "covers. A regime that covers only a few periods "
                         "gives a noisy figure.")
            else:
                k = _dims[_choices.index(_pick) - 1]
                dim = RG.DIMENSIONS[k]
                note(dim.description)
                lab = labels[k].loc[rs_start:rs_end]
                if lab.empty:
                    st.markdown('<div class="flag">No regime data covers the '
                                'dates analysed.</div>', unsafe_allow_html=True)
                else:
                    spx = mkt["^GSPC"].dropna().loc[rs_start:rs_end].rename("S&P 500")
                    wk = lab.resample("W-FRI").last().dropna()
                    st.plotly_chart(
                        C.regime_timeline(spx, RG.segments(wk), dim.order,
                                          f"S&P 500 through each regime"),
                        use_container_width=True, config={"displaylogo": False})
                    rt = RG.regime_table(everyone, labels[k], dim.order, ppy,
                                         r_bench if bench_col else None, rs_rf)
                    rt = rt[rt["Periods"] > 0]
                    if rt.empty:
                        note("No returns fall inside these regimes.")
                    else:
                        _ann = rt.set_index(["Series", "Regime"])["Ann. return"] * 100
                        _bars = {n: [_ann.get((n, g), np.nan) for g in dim.order]
                                 for n in everyone}
                        st.plotly_chart(
                            C.bar_compare(dim.order, _bars,
                                          "Annualized return in each regime", "%")
                            if len(_bars) > 1 else
                            C.bar_series(dim.order, list(_bars.values())[0],
                                         "Annualized return in each regime", "%"),
                            use_container_width=True, config={"displaylogo": False})
                        disp = rt.copy()
                        _pc = [c for c in ["Ann. return", "Ann. volatility", "Worst period",
                                           "Benchmark ann. return", "Excess ann. return"]
                               if c in disp.columns]
                        for c_ in _pc:
                            disp[c_] = disp[c_].map(_pct)
                        disp["% of time"] = disp["% of time"].map(
                            lambda v: "n/a" if pd.isna(v) else f"{v*100:.0f}%")
                        disp["Hit rate"] = disp["Hit rate"].map(
                            lambda v: "n/a" if pd.isna(v) else f"{v*100:.0f}%")
                        disp["Sharpe"] = disp["Sharpe"].map(
                            lambda v: "n/a" if pd.isna(v) else f"{v:.2f}")
                        st.dataframe(signed(disp, [c for c in _pc if c != "Ann. volatility"]),
                                     use_container_width=True, hide_index=True)
                        note("% of time is the share of each series' own "
                             "periods spent in that regime. Hit rate is the "
                             "share of periods with a positive return. Sharpe "
                             f"is in excess of the risk-free rate ({rf_label})."
                             + (" Excess compares against the benchmark over "
                                "the same periods." if bench_col else ""))
            note("Regime inputs: S&P 500, VIX, 3-month T-bill and 10-year "
                 "Treasury yields from Yahoo Finance; recessions from the NBER "
                 "business-cycle chronology.")

    # ==================================================================
    # Robustness
    # ==================================================================
    with rs_tabs[3]:
        note(f"A track record is one sample. These tests ask how much of "
             f"“{focus}” survives being cut up or reshuffled. "
             f"Parameter and cost tests do not apply: there is no model here "
             f"to re-run, only the realized stream.")
        eyebrow("Stability over sub-periods")
        nf = st.slider("Number of folds", 3, 10, 5, key="rsfold")
        wf = R.fold_stats(r_main, nf, ppy, rs_rf)
        if not wf.empty:
            disp = wf.copy()
            for cc in ("CAGR", "Volatility", "Max Drawdown"):
                disp[cc] = disp[cc].map(lambda v: f"{v*100:.2f}%")
            disp["Sharpe"] = disp["Sharpe"].map(lambda v: f"{v:.2f}")
            st.dataframe(signed(disp, ["CAGR", "Sharpe", "Max Drawdown"]),
                         use_container_width=True, hide_index=True)
            st.plotly_chart(C.bar_series(wf["Fold"], wf["Sharpe"], "Sharpe by fold"),
                            use_container_width=True, config={"displaylogo": False})

        eyebrow("Sampling uncertainty")
        s1, s2 = st.columns(2)
        nsim = s1.slider("Simulations", 100, 2000, 500, 100, key="rsmc")
        blk = s2.slider("Block size (periods)", 2, max(3, min(63, len(r_main) // 8)),
                        min(21, max(3, len(r_main) // 20)), 1, key="rsblk")
        _mc_key = f"rsmc_res_{focus}_{rs_start.date()}_{rs_end.date()}_{rf_label}"
        if st.button("Run Monte Carlo simulation", key="rsmcbtn"):
            st.session_state[_mc_key] = dict(R.monte_carlo(r_main, nsim, blk, ppy,
                                                           rf=rs_rf),
                                             n=nsim, block=blk)
        if _mc_key in st.session_state:
            mc = st.session_state[_mc_key]
            if not mc["paths"].empty:
                st.plotly_chart(C.monte_carlo_fan(mc["paths"], eq_main),
                                use_container_width=True, config={"displaylogo": False})
                m1, m2, m3 = st.columns(3)
                with m1:
                    dial("Simulated median CAGR", f"{mc['median_cagr']*100:.2f}%")
                with m2:
                    dial("Probability of loss", f"{mc['prob_loss']*100:.1f}%")
                with m3:
                    dial("Probability of a drawdown > 20%", f"{mc['prob_dd_20']*100:.1f}%")
                sdf = mc["stats"].copy()
                for cc in ("CAGR", "Max Drawdown"):
                    sdf[cc] = sdf[cc].map(lambda v: f"{v*100:.2f}%")
                sdf["Sharpe"] = sdf["Sharpe"].map(lambda v: f"{v:.2f}")
                st.dataframe(signed(sdf, ["CAGR", "Max Drawdown", "Sharpe"]),
                             use_container_width=True, hide_index=True)
            else:
                note("Not enough observations to resample meaningfully.")

    # ==================================================================
    # Export
    # ==================================================================
    with rs_tabs[4]:
        note(f"The tearsheet and the Excel report cover “{focus}”"
             f"{f' against {bench_col}' if bench_col else ''}. The CSV files "
             f"cover every series analysed.")
        rs_cfg = RunConfig(label=str(main_col),
                           engine=EngineConfig(initial_capital=float(rs_capital),
                                               periods_per_year=ppy))
        pseudo = _pseudo_result(r_main, eq_main, str(main_col))
        pseudo_b = _pseudo_result(r_bench, eq_bench, str(bench_col)) if bench_col else None
        ts = REPORT.render_tearsheet(pseudo, pseudo_b, stats, bstats, rs_cfg,
                                     simple=True)
        st.download_button("Download tearsheet report (HTML)", ts.encode("utf-8"),
                           f"tearsheet_{main_col}.html", "text/html", key="rsts")

        out = pd.DataFrame(everyone)
        out.index.name = "Date"
        vals = pd.DataFrame({f"{n} value": RS.equity_from_returns(r, rs_capital)
                             for n, r in everyone.items()})
        out = out.join(vals)
        rs_pick = st.multiselect(
            "Modules in the Excel report", XL.RETURNS_MODULES,
            default=XL.RETURNS_MODULES, key="rs_xl_modules",
            help="Choose what the Full report (Excel) carries. The About sheet "
                 "(settings and an index of every table) always comes, and lists "
                 "whatever was left out.")
        rs_xl_div = st.checkbox(
            "Add the Diversification sheet", value=False, key="rs_xl_div",
            help="Clusters, effective number of bets, redundant pairs and the "
                 "correlation matrices, with the settings chosen on the "
                 "Diversification tab.")
        rs_comments = ""
        if "Executive summary" in rs_pick:
            rs_comments = st.text_area(
                "Comments for the CIO (optional)", key="rs_cio_comments", height=90,
                placeholder="Your read of the track record, the recommendation, "
                            "open questions... One paragraph per line.")
        e1, e2, e3 = st.columns(3)
        e1.download_button("Series (CSV)", out.to_csv().encode("utf-8"),
                           "return_streams.csv", "text/csv", key="rscsv")
        stat_df = pd.DataFrame({"Metric": list(stats.keys())})
        for n in names:
            stat_df[n] = [stats_all[n].get(k, np.nan) for k in stats]
        if bstats:
            stat_df[bench_col] = [bstats.get(k, np.nan) for k in stats]
        e2.download_button("Statistics (CSV)", stat_df.to_csv(index=False).encode("utf-8"),
                           "statistics.csv", "text/csv", key="rsstat")
        def _rs_workbook_modules():
            """The other tabs' tables, as computed with the settings chosen
            there (stress category and custom periods, fold count)."""
            g = globals()
            secs: List[Any] = []
            miss: List[Any] = []

            # Results, for every series analysed
            secs.append(("Results", "Statistics, All Series", stat_df, False))
            _trt, _cyt = g.get("trt"), g.get("cyt")
            if _trt is not None:
                secs.append(("Results", "Trailing, All Series", _trt, False))
            if _cyt is not None:
                secs.append(("Results", "Calendar, All Series", _cyt, True))
            _cs = g.get("_corr_src")
            if len(everyone) > 1 and _cs is not None and len(_cs) >= 12:
                secs.append(("Results", "Correlation", _cs.corr(), True))

            # Stress tests: the side-by-side matrix, then each series in full
            _evs = g.get("_ev") or {}
            if _evs:
                secs.append(("Stress tests", "Stress Returns, All Series",
                             g.get("mat"), False))
                for n, e in _evs.items():
                    pre = "" if len(_evs) == 1 else f"{n} "
                    secs += XL.stress_sections(e, prefix=pre)
                _eb = g.get("_evb")
                if bench_col and _eb is not None:
                    secs.append(("Stress tests", f"{bench_col} Stress Periods",
                                 _eb, False))

            # Market regimes: every dimension, not only the one on screen
            _lab = g.get("labels")
            if _lab:
                secs += XL.regime_sections(everyone, _lab, ppy,
                                           r_bench if bench_col else None, rf=rs_rf)
            else:
                miss.append(("Market regimes", "Regime tables",
                             "The regime market data could not be downloaded."))

            # Robustness
            secs += XL.robustness_sections(
                walk_forward=g.get("wf"),
                monte_carlo=st.session_state.get(g.get("_mc_key")))
            if st.session_state.get(g.get("_mc_key")) is None:
                miss.append(("Robustness", "Monte Carlo",
                             "Not run for this series and date range "
                             "(Robustness tab, Run Monte Carlo simulation)."))
            miss += [("Data", "Holdings, trades, tax, attribution",
                      "A return stream carries no positions to analyse.")]
            return secs, miss

        try:
            try:
                _rs_secs, _rs_miss = _rs_workbook_modules()
            except Exception as exc:
                _rs_secs, _rs_miss = [], [("All", "Additional modules",
                                           f"Could not be assembled: {exc}")]
            _rs_include = list(rs_pick)
            if rs_xl_div:
                _rs_include.append("Diversification")
                try:
                    _rs_secs += CLUI.export_sections(
                        rets, "rsdiv", bench=rets[bench_col] if bench_col else None,
                        bench_label=bench_col, start=start_d, end=end_d,
                        default=(cols if rs_from == "Yahoo Finance" else sel))
                except Exception as exc:
                    _rs_miss.append(("Diversification", "Clusters",
                                     f"Could not be assembled: {exc}"))
            _rs_summary = None
            if "Executive summary" in rs_pick:
                _lbl, _bl = str(main_col), (str(bench_col) if bench_col else None)
                _per = M.period_table(eq_main, r_main, eq_bench, r_bench, ppy,
                                      _lbl, _bl or "Benchmark")
                _curve = pd.DataFrame({_lbl: eq_main / eq_main.iloc[0] * rs_capital})
                if _bl:
                    _b = eq_bench.reindex(eq_main.index).ffill()
                    _curve[_bl] = _b / _b.dropna().iloc[0] * rs_capital
                _curve = _curve.resample("ME").last()
                _mc = st.session_state.get(globals().get("_mc_key"))
                _rs_summary = {
                    "title": _lbl,
                    "subtitle": " · ".join(x for x in [
                        f"{rs_start.date()} to {rs_end.date()}",
                        f"vs {_bl}" if _bl else "", f"{M.freq_words(ppy)[0].lower()} returns",
                        f"generated {datetime.now():%Y-%m-%d}"] if x),
                    "label": _lbl, "bench_label": _bl, "stats": stats,
                    "bench_stats": bstats or {}, "trailing": _per["trailing"],
                    "calendar": _per["calendar"],
                    "drawdowns": M.drawdown_table(eq_main, 5, ppy), "curve": _curve,
                    "capital_label": f"${rs_capital:,.0f}",
                    "stress": (globals().get("_ev") or {}).get(focus),
                    "regimes": _section(_rs_secs, "Market Regimes"),
                    "walk_forward": globals().get("wf"),
                    "monte_carlo": _mc if isinstance(_mc, dict) else None,
                    "years": len(r_main) / ppy, "comments": rs_comments,
                    "assumptions": {
                        "Source": str(rs_source), "Frequency": M.freq_words(ppy)[0],
                        "Values read as": str(rrep.scale),
                        "Period": f"{rs_start.date()} to {rs_end.date()}",
                        "Starting value": f"${rs_capital:,.0f}",
                        "Benchmark": _bl or "none",
                        "Returns": "as supplied: net of whatever costs and fees "
                                   "the source already deducted",
                        "Risk-free rate": rf_label + " (Sharpe, Sortino, alpha)",
                        "Performance standard": "CIPM: population SD, geometric annualisation, "
                                                "geometric excess; alpha withheld below R² 0.70",
                    },
                    "footer": f"{_lbl} · {datetime.now():%Y-%m-%d}",
                }
            _rpos = (r_main, eq_main, stats, r_bench, eq_bench, bstats or None,
                     ppy, str(main_col), str(bench_col or "Benchmark"))
            try:
                _ran = ANALYSIS.build_analysis(
                    r_main, r_bench, rs_rf, ppy, title=str(main_col),
                    subtitle=f"{rs_start.date()} to {rs_end.date()}"
                             + (f" · vs {bench_col}" if bench_col else ""),
                    footer=f"{main_col} · {datetime.now():%Y-%m-%d}",
                    rf_label=rf_label, returns_only=True, label=str(main_col),
                    bench_label=str(bench_col) if bench_col else None)
            except Exception as exc:
                _ran = None
                _rs_miss.append(("Results", "Performance analysis sheet",
                                 f"Could not be assembled: {exc}"))
            _rkw = dict(analysis=_ran, all_series=pd.DataFrame(everyone),
                        report_notes={"Scale read": rrep.scale,
                                      "Risk-free rate": rf_label,
                                      "Source": rs_source,
                                      "Period": f"{rs_start.date()} to {rs_end.date()}"},
                        sections=_rs_secs, omitted=_rs_miss, include=_rs_include,
                        summary=_rs_summary)
            rbook = _deferred_book(lambda _p=_rpos, _k=_rkw: XL.workbook_from_returns(*_p, **_k))
            e3.download_button("Full report (Excel)", rbook,
                               f"return_stream_{main_col}.xlsx",
                               "application/vnd.openxmlformats-officedocument."
                               "spreadsheetml.sheet", key="rsxl", on_click="ignore")
        except Exception as exc:
            st.markdown(f'<div class="flag">Excel export unavailable: {exc}</div>',
                        unsafe_allow_html=True)
        note("The workbook is built when you click. It opens on a two-page "
             "executive summary for the CIO, then an About sheet indexing "
             "every table, then a few sheets grouped by module -- small tables "
             "stacked, daily series side by side: statistics, trailing periods, "
             "calendar years, drawdown episodes, monthly returns and the full "
             "series; the "
             "same tables across every series analysed, with their "
             "correlation; stress test periods; returns in every market "
             "regime; sub-period stability and Monte Carlo when run; plus a "
             "Notes sheet recording the source, frequency and scale that "
             "were read.")

    # ==================================================================
    # Fund review: the beta-matched replica test (qbt/fund_review.py)
    # ==================================================================
    with rs_tabs[5]:
        eyebrow("Fund review")
        note("Does a fund or security earn its place? It is compared with a "
             "<b>beta-matched replica</b>: beta x a market factor + (1 - beta) "
             "x the risk-free series, rebalanced monthly. If the product cannot "
             "beat that mix after fees, the replica gives the same exposure for "
             "a few basis points. The review also covers stress episodes, crash "
             "behaviour, a portfolio funding test, fees and taxes, and ends with "
             "a verdict from three explicit checks. Every column of the file is "
             "available here, whatever the selection above.")
        if rf_label.startswith("0%"):
            st.markdown('<div class="flag">The risk-free rate is 0%: alpha will '
                        'include the cash yield. Pick a T-bill series in the '
                        'sidebar (the Bank of Canada option for CAD products).</div>',
                        unsafe_allow_html=True)

        _fr_up = st.file_uploader("Load a review config (YAML, optional)",
                                  type=["yaml", "yml"], key="fr_yaml")
        _frc: Optional[FREV.FundReviewConfig] = None
        # A newly loaded config gets fresh widget keys, so its values replace
        # whatever the widgets held before instead of being ignored.
        _fk = "_" + hashlib.md5(_fr_up.getvalue()).hexdigest()[:8] if _fr_up is not None else ""
        if _fr_up is not None:
            try:
                _frc = FREV.config_from_yaml(_fr_up.getvalue().decode("utf-8"))
                for _c in [_frc.product, _frc.factor] + list(_frc.base_portfolio):
                    if _c not in cols:
                        st.markdown(f'<div class="flag">Config column “{_c}” is '
                                    f'not in this file.</div>', unsafe_allow_html=True)
            except Exception as exc:
                st.error(f"Config not read: {exc}")
                _frc = None

        def _ix(options, value, fallback=0):
            return options.index(value) if value in options else fallback

        f1, f2, f3 = st.columns(3)
        fr_prod = f1.selectbox("Product", cols, key=f"fr_prod{_fk}",
                               index=_ix(cols, _frc.product if _frc else main_col))
        _fac_opts = [c for c in cols if c != fr_prod]
        if not _fac_opts:
            note("The file needs at least a second column (the market factor).")
            st.stop()
        fr_fac = f2.selectbox(
            "Market factor", _fac_opts, key=f"fr_fac{_fk}",
            index=_ix(_fac_opts, _frc.factor if _frc else bench_col),
            help="The index the product's equity risk comes from, in the same "
                 "currency as the product: S&P 500 (CAD) for a US equity fund "
                 "held in CAD, S&P/TSX for Canadian equity, and so on.")
        _bond_opts = ["None"] + [c for c in cols if c not in (fr_prod, fr_fac)]
        fr_bond = f3.selectbox("Bond factor (optional)", _bond_opts, key=f"fr_bond{_fk}",
                               index=_ix(_bond_opts, _frc.bond if _frc else None))
        f4, f5, f6 = st.columns(3)
        fr_label = f4.text_input("Display name", key=f"fr_label_{fr_prod}{_fk}",
                                 value=(_frc.label if _frc and _frc.label else fr_prod))
        fr_split = f5.text_input(
            "Split date (optional)", value=(_frc.split_date or "") if _frc else "",
            key=f"fr_split{_fk}", placeholder="YYYY-MM-DD",
            help="Alpha is also measured before and after this date: a "
                 "manager change, a mandate change, or the start of a big "
                 "asset ramp.")
        fr_mer = f6.number_input("Product MER (%)", 0.0, 5.0,
                                 float((_frc.mer or 0.0) * 100) if _frc else 0.0, 0.01,
                                 key=f"fr_mer{_fk}", help="0 leaves fees out of the report.")

        with st.expander("Portfolio funding test", expanded=bool(_frc and _frc.base_portfolio)):
            note("A base portfolio, then the same portfolio plus a slice of the "
                 "product paid for by each sleeve in turn, and beta-"
                 "proportionally (beta x the slice from the equity sleeves, the "
                 "rest from the bond sleeves). Leave the table empty to skip.")
            _rows = []
            if _frc:
                for k, w in _frc.base_portfolio.items():
                    grp = ("Equity" if k in _frc.equity_sleeves else
                           "Bonds" if k in _frc.bond_sleeves else "Other")
                    _rows.append({"Sleeve": k, "Weight (%)": w * 100, "Group": grp})
            _fr_tab = st.data_editor(
                pd.DataFrame(_rows, columns=["Sleeve", "Weight (%)", "Group"]),
                num_rows="dynamic", key=f"fr_base{_fk}",
                column_config={
                    "Sleeve": st.column_config.SelectboxColumn(options=[c for c in cols if c != fr_prod]),
                    "Weight (%)": st.column_config.NumberColumn(min_value=0.0, max_value=100.0, step=1.0),
                    "Group": st.column_config.SelectboxColumn(options=["Equity", "Bonds", "Other"])})
            g1, g2 = st.columns(2)
            fr_amt = g1.number_input("Slice added (%)", 1.0, 50.0,
                                     float(_frc.funding_amount * 100) if _frc else 10.0, 1.0,
                                     key=f"fr_amt{_fk}") / 100.0
            _rb = ["M", "Q", "S", "A"]
            fr_reb = g2.selectbox("Rebalance", _rb, key=f"fr_reb{_fk}",
                                  index=_ix(_rb, _frc.rebalance if _frc else "Q", 1),
                                  format_func=lambda k: REBALANCE_RULES[k])

        with st.expander("Distributions and tax (optional)"):
            note("One year of distributions per unit from the fund's MRFP, for "
                 "an illustrative non-registered tax comparison with the "
                 "replica. Leave NAV at 0 to skip. Default rates: Quebec top "
                 "bracket.")
            _d = _frc.distribution if _frc else FREV.Distribution()
            _t = _frc.tax if _frc else FREV.TaxSettings()
            h1, h2, h3, h4, h5 = st.columns(5)
            fr_nav = h1.number_input("NAV per unit", 0.0, 10_000.0, float(_d.nav), 0.01, key=f"fr_nav{_fk}")
            fr_inc = h2.number_input("Income", 0.0, 1_000.0, float(_d.income), 0.01, key=f"fr_inc{_fk}")
            fr_div = h3.number_input("Dividends", 0.0, 1_000.0, float(_d.dividends), 0.01, key=f"fr_div{_fk}")
            fr_cg = h4.number_input("Capital gains", 0.0, 1_000.0, float(_d.capital_gains), 0.01, key=f"fr_cg{_fk}")
            fr_roc = h5.number_input("Return of capital", 0.0, 1_000.0, float(_d.return_of_capital), 0.01,
                                     key=f"fr_roc{_fk}")
            k1, k2, k3, k4 = st.columns(4)
            fr_src = k1.text_input("Source", _d.source, key=f"fr_dsrc{_fk}", placeholder="MRFP FY2025, Series F")
            fr_ti = k2.number_input("Income tax rate (%)", 0.0, 60.0, _t.income_rate * 100, 0.01, key=f"fr_ti{_fk}")
            fr_tc = k3.number_input("Capital gains rate (%)", 0.0, 60.0, _t.capital_gains_rate * 100, 0.01,
                                    key=f"fr_tc{_fk}")
            fr_td = k4.number_input("Eligible dividend rate (%)", 0.0, 60.0, _t.eligible_dividend_rate * 100,
                                    0.01, key=f"fr_td{_fk}")

        with st.expander("Extra stress windows and thresholds"):
            _ex = "\n".join(f"{e['name']}, {e['start']}, {e['end']}"
                            for e in (_frc.extra_periods if _frc else []))
            fr_extra = st.text_area("One window per line: name, start, end", _ex, key=f"fr_extra{_fk}",
                                    placeholder="Tariff rebound, 2025-04-09, 2025-06-30")
            t1, t2, t3, t4 = st.columns(4)
            _dc = _frc or FREV.FundReviewConfig(product="", factor="")
            fr_t = t1.number_input("Alpha t-stat required", 0.0, 5.0, _dc.alpha_t_required, 0.1, key=f"fr_t{_fk}")
            fr_cr = t2.number_input("Crash tolerance (x beta)", 0.5, 5.0, _dc.crash_ratio_tolerance, 0.05,
                                    key=f"fr_cr{_fk}")
            fr_sh = t3.number_input("Min. Sharpe gain", -1.0, 1.0, _dc.min_sharpe_gain, 0.01, key=f"fr_sh{_fk}")
            fr_rc = t4.number_input("Replica cost (%)", 0.0, 2.0, _dc.replica_cost * 100, 0.01, key=f"fr_rc{_fk}")

        def _fr_config() -> FREV.FundReviewConfig:
            tab = _fr_tab.dropna(subset=["Sleeve"]) if len(_fr_tab) else _fr_tab
            base = {str(r["Sleeve"]): float(r["Weight (%)"] or 0) / 100 for _, r in tab.iterrows()
                    if r["Sleeve"]}
            extra = []
            for line in fr_extra.splitlines():
                parts = [x.strip() for x in line.split(",")]
                if len(parts) >= 3 and parts[0]:
                    extra.append({"name": parts[0], "start": parts[1], "end": parts[2]})
            return FREV.FundReviewConfig(
                product=fr_prod, factor=fr_fac, label=fr_label.strip(),
                bond=None if fr_bond == "None" else fr_bond,
                split_date=fr_split.strip() or None,
                base_portfolio=base,
                equity_sleeves=[str(r["Sleeve"]) for _, r in tab.iterrows() if r["Group"] == "Equity"],
                bond_sleeves=[str(r["Sleeve"]) for _, r in tab.iterrows() if r["Group"] == "Bonds"],
                funding_amount=fr_amt, rebalance=fr_reb,
                mer=fr_mer / 100 if fr_mer else None, replica_cost=fr_rc / 100,
                distribution=FREV.Distribution(fr_nav, fr_inc, fr_div, fr_cg, fr_roc, fr_src),
                tax=FREV.TaxSettings(fr_ti / 100, fr_tc / 100, fr_td / 100),
                extra_periods=extra, alpha_t_required=fr_t,
                crash_ratio_tolerance=fr_cr, min_sharpe_gain=fr_sh)

        if st.button("Run fund review", type="primary", key="fr_run"):
            try:
                _cfg = _fr_config()
                with st.spinner("Running the review…"):
                    _rv = FREV.run_review(rets, rs_rf, _cfg, ppy)
                    _im = FREVX.charts(_rv)
                    st.session_state["fr_out"] = {
                        "review": _rv, "images": _im, "source": rs_source,
                        "pdf": FREVX.render_pdf(_rv, _im), "pptx": FREVX.render_pptx(_rv, _im),
                        "xlsx": FREVX.render_excel(_rv), "yaml": FREV.config_to_yaml(_cfg)}
            except Exception as exc:
                st.error(f"Fund review failed: {exc}")
                st.session_state.pop("fr_out", None)

        _fo = st.session_state.get("fr_out")
        if _fo and _fo["source"] == rs_source:
            _rv, _im = _fo["review"], _fo["images"]
            _v = _rv.verdict
            st.markdown(f'<div class="runbar"><span class="lead">Verdict: {_v["verdict"]}</span>'
                        f'<span class="item">{_v["summary"]}</span></div>', unsafe_allow_html=True)
            st.dataframe(pd.DataFrame([(c["check"], c["status"].upper(), c["detail"])
                                       for c in _v["checks"]], columns=["Check", "Result", "Detail"]),
                         hide_index=True, use_container_width=True)
            for _p in FREVX.key_points(_rv):
                st.markdown(f"- {_p}")
            for _n in _rv.notes:
                st.markdown(f'<div class="flag">{_n}</div>', unsafe_allow_html=True)
            x1, x2, x3, x4 = st.columns(4)
            _fn = re.sub(r"[^A-Za-z0-9]+", "_", _rv.config.name).strip("_") or "fund"
            x1.download_button("Report (PDF)", _fo["pdf"], f"fund_review_{_fn}.pdf",
                               "application/pdf", key="fr_dl_pdf")
            x2.download_button("Deck (PowerPoint)", _fo["pptx"], f"fund_review_{_fn}.pptx",
                               "application/vnd.openxmlformats-officedocument.presentationml.presentation",
                               key="fr_dl_pptx")
            x3.download_button("Tables (Excel)", _fo["xlsx"], f"fund_review_{_fn}.xlsx",
                               "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                               key="fr_dl_xlsx")
            x4.download_button("Config (YAML)", _fo["yaml"].encode("utf-8"), f"fund_review_{_fn}.yaml",
                               "text/yaml", key="fr_dl_yaml")
            eyebrow("Headline statistics")
            st.dataframe(FREVX.headline_table(_rv), use_container_width=True)
            st.image(_im["growth"], use_container_width=True)
            st.image(_im["relative"], use_container_width=True)
            eyebrow("Is there alpha?")
            st.dataframe(FREVX.regression_table(_rv), hide_index=True, use_container_width=True)
            eyebrow("Stress and recovery episodes")
            st.dataframe(FREVX.stress_table(_rv), hide_index=True, use_container_width=True)
            for _k in ("calendar", "drawdowns", "payoff", "rolling"):
                if _k in _im:
                    st.image(_im[_k], use_container_width=True)
            _ft = FREVX.funding_table(_rv)
            if _ft is not None:
                eyebrow("Portfolio funding test")
                st.dataframe(_ft, use_container_width=True)
                st.image(_im["funding"], use_container_width=True)

    # ==================================================================
    # Diversification: which streams are distinct bets (qbt/clustering.py)
    # ==================================================================
    with rs_tabs[6]:
        CLUI.render(rets, "rsdiv", bench=rets[bench_col] if bench_col else None,
                    bench_label=bench_col, start=start_d, end=end_d,
                    default=(cols if rs_from == "Yahoo Finance" else sel),
                    source_note="Dates follow the From and To above.")
    st.stop()


_KEEP_TYPED = "(keep the weights typed below)"


def _eq_mix_pct(sel_key: str) -> Dict[str, float]:
    """The equity sleeve mix inputs of one profile picker, in percent
    (the firm default from config/profiles.yaml until changed)."""
    pc = PROFW.config()
    if pc is None:
        return {}
    return {k: float(st.session_state.get(f"{sel_key}_eqmix_{k}", pc.equity_mix.get(k, 0.0) * 100))
            for k in pc.equity_blocks()}


def _reset_eq_mix(sel_key: str, target_key: str, universe: bool) -> None:
    pc = PROFW.config()
    for k in (pc.equity_blocks() if pc else {}):
        st.session_state.pop(f"{sel_key}_eqmix_{k}", None)
    _apply_profile(sel_key, target_key, universe)


def _apply_profile(sel_key: str, target_key: str, universe: bool) -> None:
    """Runs before the page is redrawn: fills the weights box from the
    chosen profile (with this picker's equity sleeve mix) and, for the
    model, adds its tickers to the symbols."""
    try:
        opts = PROFW.profiles(PROFW.mix_from_percent(_eq_mix_pct(sel_key)))
    except ValueError:
        opts = PROFW.profiles()
    prof = opts.get(st.session_state.get(sel_key))
    if prof is None:
        return
    st.session_state[target_key] = PROFW.weights_spec(prof)
    if universe:
        st.session_state["tickers_box"] = PROFW.merge_tickers(
            st.session_state.get("tickers_box", ""), list(prof.weights))
        st.session_state["_universe_all"] = True


def _profile_picker(sel_key: str, target_key: str, universe: bool, label: str) -> None:
    """A list of the Security review's investor profiles (config/profiles.yaml
    and saved custom ones); choosing one fills the weights below."""
    opts = PROFW.profiles()
    if not opts:
        return
    st.sidebar.selectbox(
        label, [_KEEP_TYPED] + list(opts), key=sel_key,
        on_change=_apply_profile, args=(sel_key, target_key, universe),
        help="The same profiles as the Security review (config/profiles.yaml, plus "
             "profiles saved there). The weights below are filled in and stay "
             "editable" + ("; the profile's tickers are added to the symbols and the "
                           "investable universe." if universe else "."))
    pc = PROFW.config()
    pct = _eq_mix_pct(sel_key)
    mix = PROFW.mix_from_percent(pct)
    changed = bool(mix) and not (
        set(mix) == set(pc.equity_mix)
        and all(abs(mix[k] - pc.equity_mix[k]) < 1e-9 for k in mix))
    with st.sidebar.expander("Equity sleeve mix" + (" (changed)" if changed else ""),
                             expanded=changed):
        st.caption("How a preset profile's equity share is split. Firm default: "
                   + pc.describe_equity_mix() + ". Changing it refills the weights of "
                   "the profile chosen above (saved custom profiles are not affected).")
        for k, blk in pc.equity_blocks().items():
            st.number_input(f"{blk.label} ({blk.ticker}), %", 0.0, 100.0,
                            pc.equity_mix.get(k, 0.0) * 100, 5.0, key=f"{sel_key}_eqmix_{k}",
                            on_change=_apply_profile, args=(sel_key, target_key, universe))
        tot = sum(pct.values())
        if tot <= 0:
            st.warning("The equity mix adds to 0%: the firm default is used.")
        elif abs(tot - 100) > 1e-6:
            st.warning(f"The equity mix adds to {tot:.1f}%, not 100%: each share is scaled "
                       f"by 100 / {tot:.1f}.")
        st.button("Reset to firm default", key=f"{sel_key}_eqmix_reset", disabled=not changed,
                  on_click=_reset_eq_mix, args=(sel_key, target_key, universe))
    try:
        opts = PROFW.profiles(mix)
    except ValueError:
        pass
    prof = opts.get(st.session_state.get(sel_key))
    if prof is not None:
        st.sidebar.markdown(
            '<div class="note">' + PROFW.weights_words(prof)
            + f'. The Security review rebalances profiles {prof.rebalance}: set Rebalance '
            + ('(Execution, below) ' if universe else '(Benchmark rebalance) ')
            + 'to match. The Backtest uses each ETF\'s own history, with no proxy splicing: '
              'start after the youngest holding\'s first price (VFV.TO late 2012, XEF.TO '
              '2013, XEC.TO 2013 if EM is in the mix) for a fully invested portfolio.</div>', unsafe_allow_html=True)


price_import: Optional["PI.ImportResult"] = None
prices_raw: Optional[pd.DataFrame] = None
vqc_open_raw: Optional[pd.DataFrame] = None
vqc_div_raw: Optional[pd.DataFrame] = None
vqc_bundle_weights: Optional[pd.DataFrame] = None
vqc_sectors: Dict[str, str] = {}
vqc_look: Optional["LT.LookThrough"] = None
bundle_locked = False
yahoo_bench_ticker: str = ""
upload_error = None

if source == "Yahoo Finance":
    preset_names = ["Custom"] + PRESETS.names()
    preset = st.sidebar.selectbox(
        "Preset universe", preset_names,
        help="Loads a ready-made set of symbols. Everything stays editable "
             "afterwards, and the benchmark and cash proxy are filled in to "
             "match.")
    if preset != st.session_state.get("_preset_applied"):
        st.session_state["_preset_applied"] = preset
        if preset != "Custom":
            info = PRESETS.get(preset)
            st.session_state["tickers_box"] = "\n".join(info["tickers"])
            st.session_state["_preset_bench"] = info.get("benchmark")
            st.session_state["_preset_cash"] = info.get("cash")
    if preset != "Custom":
        st.sidebar.markdown(
            f'<div class="note">{PRESETS.get(preset).get("note","")}</div>',
            unsafe_allow_html=True)

    st.session_state.setdefault("tickers_box", "\n".join(d0.tickers))
    tickers_txt = st.sidebar.text_area(
        "Symbols (one per line or comma-separated)",
        key="tickers_box", height=110,
        help="Add .TO for Toronto, .V for TSX-V, no suffix for U.S. tickers.")
    tickers = [t.strip().upper() for t in
               tickers_txt.replace(",", "\n").replace(";", "\n").split("\n") if t.strip()]
    col1, col2 = st.sidebar.columns(2)
    start = col1.date_input("Start", value=pd.to_datetime(d0.start).date(),
                            min_value=date(1970, 1, 1), max_value=date.today())
    end = col2.date_input("End", value=date.today(),
                          min_value=date(1971, 1, 1), max_value=date.today())
elif source == "VQC export":
    st.sidebar.markdown(
        '<div class="note">From VQC’s Backtest page, under “Export '
        'market data to a standalone studio instance”: download the '
        '“Bundle for the studio (.zip)” and upload just that one '
        'file below. It carries prices, opens, dividends and weights '
        'together — weights land automatically under Signal too, no '
        'separate upload needed unless you want a different file there. '
        'The four individual CSVs (or a wide parquet matrix such as '
        '<code>vqc.storage</code>’s <code>close_daily.parquet</code>) '
        'still work under “Or upload individual files” '
        'below.</div>',
        unsafe_allow_html=True)
    sheet = None
    tickers = []
    start, end = None, None
    bundle_up = st.sidebar.file_uploader(
        "Bundle file (.zip, optional — fills everything below)",
        type=["zip"], key="vqc_bundle",
        help="The “Bundle for the studio” download from VQC's "
             "Backtest page: one zip with close/open/dividends/weights "
             "CSVs inside. Upload just this instead of the four files below.")
    if bundle_up is not None:
        try:
            parts = parse_vqc_bundle(bundle_up.getvalue(), bundle_up.name)
            if parts["close"] is None:
                st.sidebar.error("Bundle file: no close.csv found inside.")
            elif parts["weights"] is None:
                st.sidebar.error(
                    "Bundle file: no weights.csv found inside -- a bundle "
                    "needs weights to drive a run. Use “Or upload "
                    "individual files” below instead.")
            else:
                prices_raw = parts["close"]
                tickers = [str(c) for c in prices_raw.columns]
                vqc_open_raw = parts["open"]
                vqc_div_raw = parts["dividends"]
                vqc_bundle_weights = parts["weights"]
                vqc_sectors = dict(parts["sectors"] or {})
                vqc_look = parts["lookthrough"]
                if parts.get("lookthrough_error"):
                    st.sidebar.warning(f"Fund look-through ignored: {parts['lookthrough_error']}")
                bundle_locked = True
                st.sidebar.markdown(
                    '<div class="note">From the bundle: '
                    f'{prices_raw.shape[1]} instruments'
                    + (', open prices' if parts["open"] is not None else '')
                    + (', dividends' if parts["dividends"] is not None else '')
                    + (', sectors' if vqc_sectors else '')
                    + (f', look-through of {", ".join(vqc_look.funds)}' if vqc_look else '')
                    + ', weights. Everything below is driven by the bundle '
                      '-- only Slippage and Initial capital stay '
                      'adjustable.</div>', unsafe_allow_html=True)
        except Exception as exc:
            upload_error = str(exc)

    with st.sidebar.expander(
            "Or upload individual files", expanded=bundle_up is None):
        vqc_prices_up = st.file_uploader(
            "Prices (price return, required)", type=["csv", "xlsx", "xls", "parquet"], key="vqc_prices")
        vqc_open_up = st.file_uploader(
            "Open prices (optional)", type=["csv", "xlsx", "xls", "parquet"], key="vqc_open")
        vqc_div_up = st.file_uploader(
            "Dividends per share (optional)", type=["csv", "xlsx", "xls", "parquet"], key="vqc_div")
        vqc_sec_up = st.file_uploader(
            "Sectors (optional)", type=["csv"], key="vqc_sectors",
            help="Symbol, Sector. Lets the Attribution tab group the "
                 "contributions by sector. The bundle carries this itself.")
        if vqc_sec_up is not None:
            try:
                vqc_sectors = parse_sectors(vqc_sec_up.getvalue())
            except Exception as exc:
                st.error(f"Sectors: {exc}")
        if vqc_prices_up is not None:
            try:
                vqc_prices_raw = parse_upload(vqc_prices_up.getvalue(), vqc_prices_up.name, None)
                tickers = [str(c) for c in vqc_prices_raw.columns]
                prices_raw = vqc_prices_raw
            except Exception as exc:
                upload_error = str(exc)
            if vqc_open_up is not None:
                try:
                    vqc_open_raw = parse_upload(vqc_open_up.getvalue(), vqc_open_up.name, None)
                except Exception as exc:
                    st.error(f"Open prices: {exc}")
            if vqc_div_up is not None:
                try:
                    vqc_div_raw = parse_upload(vqc_div_up.getvalue(), vqc_div_up.name, None)
                except Exception as exc:
                    st.error(f"Dividends: {exc}")
    st.sidebar.markdown('<div class="eyebrow">Benchmark (Yahoo Finance)</div>',
                        unsafe_allow_html=True)
    yahoo_bench_ticker = st.sidebar.text_input(
        "Pull a benchmark ticker from Yahoo Finance (optional)",
        value=st.session_state.get("_yahoo_bench_ticker", ""),
        help="VQC's export doesn't include an index/ETF benchmark -- e.g. "
             "XIC.TO. It becomes the comparison benchmark below and is "
             "fetched as total return (dividends reinvested) when the run "
             "starts. Leave blank to pick a ticker already in the price "
             "file, a blend, or no benchmark.")
    st.session_state["_yahoo_bench_ticker"] = yahoo_bench_ticker
else:
    ups = st.sidebar.file_uploader(
        "Price files", type=["csv", "xlsx", "xls", "xlsm", "txt"],
        accept_multiple_files=True, key="price_files",
        help="Close is required; open, high, low, volume, dividends and an "
             "adjusted close are used when present, exactly as if they came "
             "from Yahoo Finance. One file in long format (Date, Ticker, "
             "Open, High, Low, Close, Volume, Dividends) is simplest. Also "
             "read: one file or sheet per instrument (named after it), one "
             "file or sheet per field (open.csv, a sheet called Dividends), "
             "and Yahoo's own CSV export. Every sheet of a workbook is read.")
    tickers = []
    start, end = None, None
    if ups:
        price_import = parse_price_files(tuple((f.name, f.getvalue()) for f in ups))
        tickers = price_import.instruments
        if not tickers:
            upload_error = "no prices were found. " + " ".join(price_import.warnings[:3])
        else:
            _found = [PI.FIELD_LABELS[f] for f in PI.FIELDS if price_import.has(f)]
            st.sidebar.markdown(
                f'<div class="note">{len(tickers)} instrument(s) from '
                f'{len(price_import.sources)} source(s): '
                f'{", ".join(_found)}.</div>', unsafe_allow_html=True)
            with st.sidebar.expander("What was read", expanded=False):
                st.dataframe(price_import.summary(), hide_index=True,
                             use_container_width=True)
                for _w in price_import.warnings[:10]:
                    st.markdown(f'<div class="flag">{_w}</div>',
                                unsafe_allow_html=True)
    else:
        st.sidebar.markdown(
            '<div class="note">A date column, then prices. Long format '
            '(Date, Ticker, Open, High, Low, Close, Volume, Dividends) is '
            'recommended; wide files with one column per instrument work '
            'too.</div>', unsafe_allow_html=True)
        st.sidebar.download_button(
            "Template (CSV)", PI.template_csv().encode("utf-8"),
            "price_template.csv", "text/csv", key="price_tpl")

univ_options = tickers or []
if bundle_locked:
    sel_universe = univ_options
    st.sidebar.markdown(
        f'<div class="note">Investable universe: all {len(univ_options)} '
        'instruments from the bundle.</div>', unsafe_allow_html=True)
else:
    sel_universe = st.sidebar.multiselect(
        "Investable universe", univ_options,
        default=(univ_options if st.session_state.get("_universe_all") else
                 [t for t in (d0.tickers if source == "Yahoo Finance" else univ_options)
                  if t in univ_options] or univ_options))

BLEND = "Blend of several"
BENCH_STRAT = "Another strategy"
# A VQC export carries no index or ETF: the ticker typed under "Benchmark
# (Yahoo Finance)" is downloaded at run time, so it is offered here, and
# selected, even though it is not in the imported prices.
_yahoo_bench = (yahoo_bench_ticker.strip().upper()
                if source == "VQC export" and yahoo_bench_ticker else "")
_extra_bench = [_yahoo_bench] if _yahoo_bench and _yahoo_bench not in univ_options else []
bench_choices = ["None"] + univ_options + _extra_bench + [BLEND, BENCH_STRAT]
_pb = st.session_state.get("_preset_bench")
bench_default = _yahoo_bench or (_pb if _pb in univ_options else (
    d0.benchmark if d0.benchmark in univ_options else None))
benchmark = st.sidebar.selectbox(
    "Comparison benchmark", bench_choices,
    index=bench_choices.index(bench_default) if bench_default else 0)

bench_blend: Dict[str, float] = {}
bench_blend_rule = "A"
if benchmark == BLEND:
    _profile_picker("bench_profile", "benchspec", universe=False,
                    label="Load an investor profile as the benchmark")
    st.session_state.setdefault("benchspec", "XIC.TO:60, XBB.TO:40")
    bench_spec = st.sidebar.text_area(
        "Benchmark weights",
        height=68, key="benchspec",
        help="TICKER:WEIGHT, comma or line separated. Percentages or "
             "fractions both work. Instruments outside the investable "
             "universe are downloaded alongside it.")
    bench_blend = ALLOC.parse_fixed(
        bench_spec, univ_options + [t.strip().upper() for t in
                                    bench_spec.replace(":", " ").replace(",", " ")
                                    .replace(";", " ").split()
                                    if any(ch.isalpha() for ch in t)])
    bench_blend_rule = st.sidebar.selectbox(
        "Benchmark rebalance", list(REBALANCE_RULES.keys()),
        index=list(REBALANCE_RULES.keys()).index("A"),
        format_func=lambda k: REBALANCE_RULES[k],
        help="How often the blend returns to its target weights. An "
             "unrebalanced 60/40 drifts toward equities over a long window, "
             "which quietly changes the bar being measured against.")
    if bench_blend:
        _tot = sum(abs(v) for v in bench_blend.values()) or 1.0
        st.sidebar.markdown(
            '<div class="note">' + ", ".join(
                f"{k} {abs(v)/_tot*100:.0f}%" for k, v in bench_blend.items())
            + "</div>", unsafe_allow_html=True)
    else:
        st.sidebar.markdown('<div class="flag">No valid weight parsed. Use '
                            'TICKER:WEIGHT.</div>', unsafe_allow_html=True)
    benchmark = BLEND if bench_blend else None
else:
    benchmark = None if benchmark == "None" else benchmark

# A strategy as the benchmark: it is run like any other comparison strategy
# (set under "Compare strategies" further down), so there is no ticker, no
# dividend convention and no benchmark-only frictions to choose here.
bench_is_strategy = benchmark == BENCH_STRAT
if bench_is_strategy:
    benchmark = None
    st.sidebar.markdown(
        '<div class="note">The benchmark is a strategy, chosen under '
        '<b>Compare strategies</b> below. It trades the same universe '
        'with the same frictions as yours.</div>', unsafe_allow_html=True)

BENCH_MODES = ["Total return (adjusted close)",
               "Price return + dividends reinvested at rebalance",
               "Price return only"]
bench_mode = BENCH_MODES[0]
if benchmark:
    bench_mode = st.sidebar.selectbox(
        "Benchmark convention", BENCH_MODES,
        help="Set independently of the strategy. A benchmark measured on "
             "price return only is not the index anyone actually tracks and "
             "understates the bar by roughly its dividend yield each year. "
             "Adjusted close reinvests continuously; the middle option lets "
             "dividends sit in cash until the rebalance, which is closer to "
             "how a real account behaves.")

_BENCH_FRIC = {"Commission": "commission",
               "Slippage and market impact": "slippage",
               "Management fee": "fee"}
bench_fric: List[str] = []
if benchmark:
    bench_fric = [_BENCH_FRIC[k] for k in st.sidebar.multiselect(
        "Charge the benchmark these frictions", list(_BENCH_FRIC),
        help="Off by default: an index is a measuring stick that pays "
             "nothing. Pick any to charge the benchmark the same rates as "
             "the strategy (set under Frictions), for a like-for-like "
             "comparison against something you could actually buy and "
             "hold. They apply to its purchase on the shared start date, "
             "and to every later trade: reinvesting dividends, rebalancing "
             "a blend back to target, or selling units to pay the fee. "
             "Slippage includes the per-instrument multipliers and the "
             "market-impact model. A benchmark that is itself a fund "
             "already carries its own expense ratio in its price, so adding "
             "the fee on top counts it twice.")]

if source == "Yahoo Finance":
    price_mode = st.sidebar.selectbox(
        "Price convention",
        ["Total return (dividends reinvested)", "Price return + cash dividends"],
        index=1 if (not d0.adjusted) else 0,
        help="Total return folds dividends into the price series, so they "
             "compound inside the position from the instant they are paid. "
             "The second option keeps prices ex-dividend and credits each "
             "payment as cash on its ex-date, where it sits until the next "
             "rebalance. Same cash in, different timing.")
    adjusted = price_mode.startswith("Total")
    use_divs = not adjusted
    file_convention = None
elif source == "VQC export":
    # VQC's own convention, documented in build_market() below: prices are
    # price-return (split-adjusted, not dividend-adjusted) with dividends
    # supplied separately and credited on the ex-date. The generic
    # File-upload fallback below (adjusted=True) is wrong here -- it was
    # silently turning off dividend crediting for every VQC-export run
    # regardless of whether a dividends file/bundle was actually uploaded.
    adjusted, use_divs = False, True
    file_convention = None
else:
    _conv_keys = list(PI.CONVENTIONS)
    _conv = st.sidebar.selectbox(
        "Prices in the file are", _conv_keys,
        format_func=lambda k: PI.CONVENTIONS[k], key="file_convention",
        help="Total return: the close already includes dividends, so any "
             "dividends in the file are ignored (and an adjusted close, if "
             "supplied, becomes the price). Price return: the close excludes "
             "them and the engine credits each dividend as cash on its "
             "ex-date. Detect: price return when the file has dividends, "
             "total return otherwise. Getting this wrong counts dividends "
             "twice or not at all.")
    file_convention = (PI.resolve_convention(price_import, _conv)
                       if price_import is not None else "total")
    adjusted = file_convention == "total"
    use_divs = not adjusted
    if price_import is not None:
        st.sidebar.markdown(
            f'<div class="note">Read as {PI.CONVENTIONS[file_convention].lower()}.'
            f'</div>', unsafe_allow_html=True)

# The cash proxy need not be part of the investable universe -- it usually
# should not be, or the strategy could buy it as a position. Preset cash
# tickers are therefore offered here even when absent from the universe,
# and downloaded alongside it.
_pc = st.session_state.get("_preset_cash")
cash_choices = ["Fixed rate"] + univ_options
if _pc and _pc not in cash_choices:
    cash_choices.append(_pc)
_cash_idx = cash_choices.index(_pc) if _pc in cash_choices else 0
cash_proxy = st.sidebar.selectbox("Cash remuneration", cash_choices,
                                  index=_cash_idx,
                                  help="A cash-equivalent ETF (e.g. PSA.TO) gives a "
                                       "realistic opportunity cost for staying out "
                                       "of the market.")
cash_proxy = None if cash_proxy == "Fixed rate" else cash_proxy

# --- Currency ---
# Every price below is read as being in one currency unless a base currency
# is chosen here. Then each instrument is converted from the currency it is
# quoted in, at that day's exchange rate, before any signal is computed.
st.sidebar.markdown('<div class="eyebrow">Currency</div>', unsafe_allow_html=True)
_CUR_OFF = "Off (all prices in one currency)"
_BASES = ["CAD", "USD", "EUR", "GBP", "CHF", "JPY", "AUD"]
_b0 = (d0.base_currency or "").upper()
if _b0 and _b0 not in _BASES:
    _BASES.append(_b0)
_base_pick = st.sidebar.selectbox(
    "Base currency", [_CUR_OFF] + _BASES,
    index=([_CUR_OFF] + _BASES).index(_b0) if _b0 else 0,
    key="base_currency_pick",
    help="The currency the account is measured in. Instruments quoted in "
         "another currency (SPY for a Canadian investor) are converted into "
         "it at each day's exchange rate, so their return includes the "
         "currency move. The account keeps a cash balance in each currency "
         "it trades, and pays the conversion spread only on money that "
         "actually changes currency. Off treats every price as already in "
         "one currency, as before.")
base_currency = "" if _base_pick == _CUR_OFF else _base_pick

_fx_universe = list(dict.fromkeys(
    [str(t).strip().upper() for t in (
        list(sel_universe)
        + ([benchmark] if isinstance(benchmark, str) and benchmark != BLEND else [])
        + list(bench_blend.keys())
        + ([cash_proxy] if cash_proxy else []))]))
fx_overrides: Dict[str, str] = {}
fx_preview: Optional["FX.FxBook"] = None
if base_currency and _fx_universe:
    _ask_yahoo = source == "Yahoo Finance"
    _loaded_ccy = {str(k).upper(): v for k, v in (d0.currencies or {}).items()}
    _ccy_text = st.sidebar.text_area(
        "Currency of an instrument (optional)",
        value=st.session_state.get("ccy_override_text", "\n".join(
            f"{k}: {v}" for k, v in _loaded_ccy.items() if k in _fx_universe)),
        key="ccy_override_text", height=70, placeholder="VOD.L: GBp\nSAP.DE: EUR",
        help="One per line, TICKER: CODE. Only needed where the detected "
             "currency below is wrong, or for instruments from a file. Use "
             "GBp for pence (London quotes in pence; the prices are divided "
             "by 100). This is the currency the instrument is QUOTED in, "
             "not the currency of what it holds: XUU.TO holds US stocks but "
             "is quoted in CAD, so it is not converted.")
    for _line in _ccy_text.replace(",", "\n").split("\n"):
        if ":" in _line:
            _k, _, _v = _line.partition(":")
            if _k.strip() and _v.strip():
                fx_overrides[_k.strip().upper()] = _v.strip()
    try:
        _det = fetch_currency_guess(tuple(_fx_universe), _ask_yahoo)
        fx_preview = FX.FxBook.resolve(_fx_universe, base_currency, fx_overrides, _det)
        st.sidebar.dataframe(fx_preview.summary(_fx_universe), hide_index=True,
                             use_container_width=True)
        if any(v == "guessed from ticker" for v in fx_preview.source.values()):
            st.sidebar.markdown(
                '<div class="flag">Some currencies are guessed from the ticker '
                'suffix. Check them, and correct any that are wrong above.</div>',
                unsafe_allow_html=True)
        if not fx_preview.foreign_currencies(_fx_universe):
            st.sidebar.markdown(
                f'<div class="note">Every instrument is already quoted in '
                f'{base_currency}: nothing to convert.</div>',
                unsafe_allow_html=True)
    except Exception as _exc:
        st.sidebar.markdown(f'<div class="flag">Currencies could not be '
                            f'resolved: {_exc}</div>', unsafe_allow_html=True)
elif not base_currency and len(sel_universe) > 1:
    _mixed = sorted({FX.parse_currency(FX.guess_currency(t))[0] for t in sel_universe})
    if len(_mixed) > 1:
        st.sidebar.markdown(
            f'<div class="flag">These instruments look to be quoted in '
            f'different currencies ({", ".join(_mixed)}). With the base '
            f'currency off their prices are added up as if they were one. '
            f'Pick a base currency above to convert them.</div>',
            unsafe_allow_html=True)

# --- Exogenous series ---
st.sidebar.markdown('<div class="eyebrow">Exogenous series</div>', unsafe_allow_html=True)
exog_files = st.sidebar.file_uploader(
    "Economic, fundamental, or signal data",
    type=["csv", "xlsx", "xls", "txt", "parquet"], accept_multiple_files=True, key="exogup",
    help="One column per series for macro data; one column per symbol for a "
         "cross-sectional factor. The first sheet of Excel workbooks is used.")

exog_raw: Optional[pd.DataFrame] = None
exog_lag = int(x0.publication_lag_days)
if exog_files:
    frames = []
    for f in exog_files:
        try:
            fr = parse_exog(f.getvalue(), f.name, None)
            fr.columns = [f"{c}" if c not in
                          [x for fr2 in frames for x in fr2.columns]
                          else f"{c} ({f.name})" for c in fr.columns]
            frames.append(fr)
        except Exception as exc:
            st.sidebar.error(f"{f.name}: {exc}")
    if frames:
        exog_raw = pd.concat(frames, axis=1).sort_index()
        exog_raw = exog_raw.loc[:, ~exog_raw.columns.duplicated(keep="first")]
        exog_lag = st.sidebar.slider(
            "Publication lag (calendar days)", 0, 120, exog_lag, 1,
            help="Delay between a data point's reference date and its release. "
                 "A monthly series typically needs 20 to 45 days; an in-house "
                 "price or ratio, 0 or 1. This lag is what keeps the backtest "
                 "from using a data point before it was published.")
        st.sidebar.markdown(
            f'<div class="note">{exog_raw.shape[1]} series loaded, '
            f'from {exog_raw.index.min().date()} to {exog_raw.index.max().date()}.</div>',
            unsafe_allow_html=True)

exog_columns = list(exog_raw.columns) if exog_raw is not None else []

# --- Signal origin ---
st.sidebar.markdown('<div class="eyebrow">Signal</div>', unsafe_allow_html=True)

weights_raw: Optional[pd.DataFrame] = None
w_normalize = s0.weights_normalize
w_calendar = s0.weights_calendar
w_source = ""

if bundle_locked:
    mode = "external_weights"
    weights_raw = vqc_bundle_weights
    w_source = "VQC bundle"
    w_normalize = "None"
    w_calendar = "File dates"
    st.sidebar.markdown(
        '<div class="note">Using weights.csv from the bundle, on its own '
        'dates, respected as-is (no row scaling). To use a different '
        'signal, upload a file directly under VQC export\u2019s '
        '\u201cOr upload individual files\u201d instead of a '
        'bundle.</div>', unsafe_allow_html=True)
    strategy = None
    strat_key = "external_weights"
    params = {}
else:
    mode_labels = ["Built-in model", "Imported target weights"]
    mode_label = st.sidebar.radio(
        "Signal origin", mode_labels,
        index=1 if s0.mode == "external_weights" else 0,
        label_visibility="collapsed",
        help="\u201cImported target weights\u201d replaces the signal generator "
             "with an allocation file: the engine applies drift, frictions, and "
             "the execution lag exactly as it would for a built-in model.")
    mode = "external_weights" if mode_label == mode_labels[1] else "builtin"

    if mode == "external_weights":
        wf = st.sidebar.file_uploader(
            "Target weights file (leave empty to use the bundle's Weights sheet, "
            "if one was uploaded under VQC export)"
            if vqc_bundle_weights is not None else "Target weights file",
            type=["csv", "xlsx", "xls", "txt", "parquet"], key="wup")
        if wf is not None:
            w_source = wf.name
            wsheet = None
            if wf.name.lower().endswith((".xlsx", ".xls")):
                names = excel_sheet_names(io.BytesIO(wf.getvalue()))
                if len(names) > 1:
                    wsheet = st.sidebar.selectbox("Sheet", names, key="wsheet")
            try:
                weights_raw = parse_weights(wf.getvalue(), wf.name, wsheet)
            except Exception as exc:
                st.sidebar.error(f"Could not read the file: {exc}")
        elif vqc_bundle_weights is not None:
            weights_raw = vqc_bundle_weights
            w_source = "VQC bundle"
            st.sidebar.markdown(
                '<div class="note">Using weights.csv from the bundle '
                'uploaded under VQC export. Upload a file above to use a '
                'different one instead.</div>', unsafe_allow_html=True)
        else:
            st.sidebar.markdown(
                '<div class="note">A date column, then one column per symbol '
                'holding the target weight. Long format (date, symbol, weight) '
                'is also recognized. Fractions or percentages, either works.</div>',
                unsafe_allow_html=True)
            st.sidebar.download_button(
                "CSV template", weights_template(sel_universe or ["XIC.TO", "ZEB.TO"]),
                "target_weights_template.csv", "text/csv")

        w_normalize = st.sidebar.selectbox(
            "Row handling", ["None", "Scale to 100%"],
            index=0 if w_normalize == "None" else 1,
            help="\u201cNone\u201d respects the file: a row at 80% leaves 20% in "
                 "cash. \u201cScale to 100%\u201d rescales the weights.")
        w_calendar = st.sidebar.selectbox(
            "Rebalance calendar", ["File dates", "Engine calendar"],
            index=0 if w_calendar == "File dates" else 1,
            help="\u201cFile dates\u201d only trades on the supplied dates. "
                 "\u201cEngine calendar\u201d additionally resets the portfolio "
                 "to the last known weights at every engine checkpoint, "
                 "correcting drift.")
        st.sidebar.markdown(
            '<div class="flag">The dates in this file are treated as '
            '<b>signal</b> dates and shifted forward by \u201cExecution lag '
            '(days)\u201d in Execution below (default 1). If your file\u2019s '
            'dates are already the firm trade date \u2014 e.g. VQC\u2019s '
            'export, where the date column is already the Nth trading day '
            'after the signal \u2014 set Execution lag to <b>0</b> there, or '
            'every trade will land one extra session late.</div>',
            unsafe_allow_html=True)
        strategy = None
        strat_key = "external_weights"
        params = {}

# --- Strategy ---
strat_keys = sorted(REGISTRY.keys(), key=lambda k: REGISTRY[k].label)
if mode == "builtin":
    strat_key = st.sidebar.selectbox(
        "Model", strat_keys,
        index=strat_keys.index(s0.name) if s0.name in strat_keys else 0,
        format_func=lambda k: REGISTRY[k].label, label_visibility="collapsed")
    strategy = REGISTRY[strat_key]
    st.sidebar.markdown(f'<div class="note">{strategy.description}</div>',
                        unsafe_allow_html=True)

    # Models that read a named volatility series (currently just this one)
    # get it fetched automatically, so nothing has to be uploaded by hand
    # for the default case. An uploaded column of the same purpose still
    # takes priority if the person picks it from the dropdown -- the fetch
    # only fills the slot, it never overwrites a real upload of the same
    # name, and a failed fetch degrades to "nothing auto-added" rather than
    # blocking the run.
    if strat_key == "vix_adaptive_momentum":
        _vix_name = "VIX (auto)"
        if _vix_name not in exog_columns:
            _vix = fetch_vix(str(start), str(end))
            if _vix is not None and not _vix.empty:
                _vix_frame = _vix.to_frame(_vix_name)
                exog_raw = (pd.concat([exog_raw, _vix_frame], axis=1)
                           if exog_raw is not None else _vix_frame)
                exog_columns = list(exog_raw.columns)
                st.sidebar.markdown(
                    f'<div class="note">VIX fetched automatically '
                    f'({_vix.index.min().date()} to {_vix.index.max().date()}). '
                    f'Select an uploaded column above instead to use a '
                    f'different volatility series.</div>',
                    unsafe_allow_html=True)
            else:
                st.sidebar.markdown(
                    '<div class="flag">Could not fetch VIX automatically. '
                    'Upload a volatility series above, or the model falls '
                    'back to its default (calm) regime throughout.</div>',
                    unsafe_allow_html=True)

    if strategy.needs_exog and not exog_columns:
        st.sidebar.markdown(
            '<div class="flag">This model reads exogenous series. Upload a '
            'file above, or it will have no signal.</div>',
            unsafe_allow_html=True)
    if strategy.needs_cash:
        # Say out loud what the hurdle resolves to. "Compare against cash"
        # is only meaningful if it is obvious which cash.
        # Frictions render later in the script, so read the stored widget
        # value rather than the not-yet-assigned local.
        _rate = float(st.session_state.get("cashrate_pct",
                                           c0.cash_rate_pa * 100)) / 100.0
        if cash_proxy:
            _src = f"the {cash_proxy} return over the same window"
        elif _rate != 0.0:
            _src = f"a fixed cash rate of {_rate*100:.2f}% per year"
        else:
            _src = None
        if _src:
            st.sidebar.markdown(
                f'<div class="note">Excess-return tests in this model measure '
                f'against {_src}.</div>', unsafe_allow_html=True)
        else:
            st.sidebar.markdown(
                '<div class="flag">No cash proxy and a cash rate of zero, so '
                'an excess-return test is the same as comparing against zero. '
                'Pick a proxy (BIL, PSA.TO) or set a cash rate under '
                'Frictions.</div>', unsafe_allow_html=True)
    st.sidebar.write("")

# --- Portfolio construction -------------------------------------------
# Sleeves sit above the model: the model still picks holdings, the sleeve
# decides how much of the portfolio it gets to pick for.
construction = "Single strategy"
core_exclusive = True
class_map: Dict[str, str] = {}
class_budgets: Dict[str, float] = {}
core_spec, core_budget = "", 0.5

if mode == "builtin":
    construction = st.sidebar.selectbox(
        "Portfolio construction", ["Single strategy", "By asset class",
                                   "Core + strategy", "Blend of strategies"],
        help="\u201cBy asset class\u201d gives each class a fixed budget and "
             "runs the model inside each one, so it picks the best bonds "
             "among bonds. \u201cCore + strategy\u201d holds a fixed sleeve "
             "permanently and runs the model on the rest. \u201cBlend of "
             "strategies\u201d splits the book between several models, each "
             "with its own budget and parameters.")

    if construction == "By asset class":
        with st.sidebar.expander("Asset classes", expanded=True):
            _preset_name = st.session_state.get("_preset_applied", "")
            _default_cls = PRESETS.classes_for(_preset_name, sel_universe)
            _opts = ALLOC.DEFAULT_CLASSES + ["Unclassified"]
            st.markdown('<div class="note">Assign each instrument, then set '
                        'a budget per class.</div>', unsafe_allow_html=True)
            for t in sel_universe:
                d = _default_cls.get(t, "Unclassified")
                class_map[t] = st.selectbox(
                    t, _opts, index=_opts.index(d) if d in _opts else len(_opts) - 1,
                    key=f"cls_{t}")

            _used = sorted({c for c in class_map.values() if c != "Unclassified"})
            if _used:
                st.markdown('<div class="eyebrow" style="margin:.7rem 0 .3rem;">'
                            'Budgets</div>', unsafe_allow_html=True)
                _even = round(100.0 / len(_used))
                for c in _used:
                    class_budgets[c] = st.number_input(
                        f"{c} (%)", 0.0, 100.0, float(_even), 5.0,
                        key=f"bud_{c}") / 100.0
                _tot = sum(class_budgets.values())
                _msg = (f'<div class="flag">Budgets total {_tot*100:.0f}%. '
                        f'The remainder stays in cash.</div>' if _tot < 0.999
                        else f'<div class="note">Budgets total {_tot*100:.0f}%.</div>')
                st.markdown(_msg, unsafe_allow_html=True)
            else:
                st.markdown('<div class="flag">Assign at least one instrument '
                            'to a class.</div>', unsafe_allow_html=True)

    elif construction == "Core + strategy":
        with st.sidebar.expander("Core sleeve", expanded=True):
            core_budget = st.slider("Core share (%)", 0, 100, 50, 5,
                                    key="corebud") / 100.0
            core_spec = st.text_area(
                "Core holdings", value=st.session_state.get(
                    "corespec", ", ".join(f"{t}:{round(100/max(len(sel_universe[:2]),1))}"
                                          for t in sel_universe[:2])),
                height=70, key="corespec",
                help="One per line or comma separated, as TICKER:WEIGHT. "
                     "Percentages or fractions both work; only the ratios "
                     "matter, since the sleeve is scaled to its share.")
            core_exclusive = st.checkbox(
                "Keep core holdings out of the strategy universe",
                value=True, key="coreexcl",
                help="On, the model never picks a name the core already "
                     "holds, so the core position is exactly the core share. "
                     "Off, the model may add to it, and the combined weight "
                     "can exceed the core share.")
            _parsed = ALLOC.parse_fixed(core_spec, sel_universe)
            if _parsed:
                _t = sum(abs(v) for v in _parsed.values()) or 1.0
                st.markdown(
                    '<div class="note">Core: ' + ", ".join(
                        f"{k} {abs(v)/_t*core_budget*100:.1f}%"
                        for k, v in _parsed.items())
                    + f' \u00b7 strategy gets {(1-core_budget)*100:.0f}%.</div>',
                    unsafe_allow_html=True)
            else:
                st.markdown('<div class="flag">No valid holding parsed. Use '
                            'TICKER:WEIGHT.</div>', unsafe_allow_html=True)

def strategy_inputs(strat_obj, prefix: str) -> Dict[str, Any]:
    """One input per parameter of a model, in the current container, keyed
    `<prefix>_<param>`. Returns the values as a parameter dict."""
    out: Dict[str, Any] = {}
    for sp in strat_obj.params:
        wkey = f"{prefix}_{sp.key}"
        if sp.kind == "int":
            out[sp.key] = st.number_input(
                sp.label, int(sp.min), int(sp.max), int(sp.default),
                int(sp.step), help=sp.help or None, key=wkey)
        elif sp.kind == "float":
            out[sp.key] = st.number_input(
                sp.label, float(sp.min), float(sp.max),
                float(sp.default), float(sp.step),
                help=sp.help or None, key=wkey)
        elif sp.kind == "bool":
            out[sp.key] = st.checkbox(
                sp.label, bool(sp.default), help=sp.help or None, key=wkey)
        elif sp.kind == "series":
            opts = exog_columns or ["No series imported"]
            pick = st.selectbox(sp.label, opts, key=wkey)
            out[sp.key] = "" if pick == "No series imported" else pick
        elif sp.kind == "formula":
            out[sp.key] = st.text_area(
                sp.label, str(sp.default or ""), height=70,
                help=sp.help or None, key=wkey)
        elif sp.kind == "choice" and sp.choices:
            opts = list(sp.choices)
            out[sp.key] = st.selectbox(
                sp.label, opts,
                index=opts.index(sp.default) if sp.default in opts else 0,
                help=sp.help or None, key=wkey)
        else:
            out[sp.key] = st.text_input(
                sp.label, str(sp.default or ""), help=sp.help or None, key=wkey)
    return out


blend_sleeves: List[Dict[str, Any]] = []
if mode == "builtin" and construction == "Blend of strategies":
    with st.sidebar.expander("Strategy blend", expanded=True):
        st.markdown('<div class="note">Each sleeve runs its own model over '
                    'the whole universe with its own budget. Whatever a '
                    'model leaves in cash stays inside its own sleeve.</div>',
                    unsafe_allow_html=True)
        n_sleeves = st.number_input("How many strategies", 2, 4, 2, 1,
                                    key="nblend")
        _pool = sorted(REGISTRY.keys(), key=lambda k: REGISTRY[k].label)
        _even = round(100.0 / int(n_sleeves))
        for i in range(int(n_sleeves)):
            st.markdown(
                f'<div class="eyebrow" style="margin:.8rem 0 .25rem;">'
                f'Sleeve {i+1}</div>', unsafe_allow_html=True)
            key_i = st.selectbox(
                "Model", _pool,
                index=min(i, len(_pool) - 1) if i else _pool.index(strat_key),
                format_func=lambda k: REGISTRY[k].label, key=f"bl_model_{i}")
            bud_i = st.number_input("Budget (%)", 0.0, 100.0, float(_even), 5.0,
                                    key=f"bl_bud_{i}") / 100.0
            strat_i = REGISTRY[key_i]
            with st.expander(f"{strat_i.label} parameters", expanded=False):
                params_i = strategy_inputs(strat_i, f"bl_{i}_{key_i}")
            if strat_i.needs_exog and not exog_columns:
                st.markdown('<div class="flag">This model reads exogenous '
                            'series; none is loaded, so it will hold '
                            'nothing.</div>', unsafe_allow_html=True)
            blend_sleeves.append({"key": key_i, "budget": bud_i,
                                  "params": params_i,
                                  "label": strat_i.label})
        _tot = sum(b["budget"] for b in blend_sleeves)
        _msg = (f'<div class="flag">Budgets total {_tot*100:.0f}%. The '
                f'remainder stays in cash.</div>' if _tot < 0.999
                else f'<div class="note">Budgets total {_tot*100:.0f}%.</div>')
        st.markdown(_msg, unsafe_allow_html=True)

if mode == "builtin" and strat_key == "fixed_weights":
    _profile_picker("fw_profile", "p_fixed_weights_weights", universe=True,
                    label="Load an investor profile")

params: Dict[str, Any] = {}
for p in (strategy.params if mode == "builtin" else []):
    key = f"p_{strat_key}_{p.key}"
    default = s0.params.get(p.key, p.default) if s0.name == strat_key else p.default
    if p.kind == "int":
        # A number box, not a slider. Lookbacks are typed from memory --
        # 252, 126, 63 -- and dragging to land on an exact value is
        # needlessly fiddly for the one parameter people change most.
        params[p.key] = st.sidebar.number_input(
            p.label, int(p.min), int(p.max), int(default), int(p.step),
            help=p.help or None, key=key)
    elif p.kind == "float":
        params[p.key] = st.sidebar.number_input(
            p.label, float(p.min), float(p.max), float(default),
            float(p.step), help=p.help or None, key=key)
    elif p.kind == "bool":
        params[p.key] = st.sidebar.checkbox(p.label, bool(default),
                                            help=p.help or None, key=key)
    elif p.kind == "series":
        opts = exog_columns or ["No series imported"]
        idx = opts.index(default) if default in opts else 0
        choice = st.sidebar.selectbox(p.label, opts, index=idx,
                                      help=p.help or None, key=key)
        params[p.key] = "" if choice == "No series imported" else choice
    elif p.kind == "formula":
        params[p.key] = st.sidebar.text_area(
            p.label, str(default or ""), height=80,
            help=(p.help or "") + " Edit and test in the Builder tab.",
            key=key)
    elif p.kind == "choice" and p.choices:
        opts = list(p.choices)
        idx = opts.index(default) if default in opts else 0
        params[p.key] = st.sidebar.selectbox(p.label, opts, index=idx,
                                             help=p.help or None, key=key)
    else:
        # No value argument: the box may have been filled from a profile
        # through the session state (see _profile_picker).
        st.session_state.setdefault(key, str(default or ""))
        params[p.key] = st.sidebar.text_input(p.label, help=p.help or None, key=key)

# --- Execution and frictions ---
# Folded by default: these hold steady across runs, while the universe and
# the signal are what actually get changed between one backtest and the next.
is_vqc = source == "VQC export"
has_open_data = ((source == "Yahoo Finance")
                 or (is_vqc and vqc_open_raw is not None)
                 or (price_import is not None and price_import.has("open")))
if bundle_locked:
    # A VQC bundle drives the run: its own dates, no lag, VQC's defaults.
    # Only the initial capital and the slippage stay adjustable.
    rebalance, day_rule, day_of_month, weekday, nth, anchor_month = (
        "M", "last", 15, 4, 1, 12)
    lag = 0
    exec_at_open = has_open_data
    trim_warm = True
    max_lev = 1.0
    whole_shares = True
    cash_sweep, cash_buffer, cash_sweep_thr = "none", 0.01, 0.0
    comm = 5.0
    impact_model, impact_bps10, impact_coef = "flat", 0.0, 1.0
    slip_overrides: Dict[str, float] = {}
    cash_rate = 0.0
    mgmt_fee = 0.0
    fee_pays_frictions = True
    fx_spread = float(c0.fx_spread_bps)
    fx_cash_policy = e0.fx_cash
    fx_cash_rate = float(c0.foreign_cash_rate_pa)
    with st.sidebar.expander("Execution & frictions", expanded=False):
        st.markdown(
            '<div class="note">Bundle-driven: rebalance dates, execution '
            'lag (0), execution price ('
            + ('open' if has_open_data else
               'close -- no open prices in the bundle')
            + '), whole shares, commission (5bps, VQC\u2019s own default), '
              'market impact (flat), cash rate (0) and management fee (0) '
              'all come from the bundle or match VQC\u2019s own defaults. '
              'Initial capital, slippage and cash reinvestment between '
              'rebalances are adjustable here.</div>',
            unsafe_allow_html=True)
        capital = st.number_input("Initial capital ($)", 1_000, 1_000_000_000,
                                  int(e0.initial_capital), 10_000)
        slip = st.number_input(
            "Slippage, flat component (bps)", 0.0, 500.0,
            5.0, 5.0, key="slip_bps_bundle",
            help="Charged on every trade regardless of size. Defaults to "
                 "5bps, VQC's own default -- set to 0 to match a VQC run "
                 "you deliberately made frictionless.")
        _SWEEP_B = {"none": "Only at rebalances", "W": "Weekly", "M": "Monthly",
                    "Q": "Quarterly"}
        cash_sweep = st.selectbox(
            "Reinvest cash between rebalances", list(_SWEEP_B),
            key="cash_sweep_bundle", format_func=lambda k: _SWEEP_B[k],
            help="Dividends and the cash left over by whole-share rounding wait "
                 "for the next rebalance by default, which is what VQC's own "
                 "backtest does. With a schedule, cash above the buffer is put "
                 "back to work at each period end in between, at the same "
                 "execution price as a rebalance: whole shares, buys only, "
                 "toward the weights the bundle last targeted, filling the "
                 "positions furthest below target first and never lifting one "
                 "above it. Commission and slippage apply.")
        if cash_sweep != "none":
            _b1, _b2 = st.columns(2)
            cash_buffer = _b1.number_input(
                "Cash buffer (%)", 0.0, 50.0, 1.0, 0.25, key="cash_buffer_bundle",
                help="Cash left uninvested after each reinvestment.") / 100.0
            cash_sweep_thr = _b2.number_input(
                "Or when cash exceeds (%)", 0.0, 100.0, 0.0, 0.5,
                key="cash_thr_bundle",
                help="Also reinvest, on the next session, whenever cash closes "
                     "above this share of the portfolio. 0 turns the trigger "
                     "off. Must be above the buffer.") / 100.0
else:
    with st.sidebar.expander("Execution", expanded=False):
        rb_keys = list(REBALANCE_RULES.keys())
        rebalance = st.selectbox(
            "Rebalance", rb_keys, index=rb_keys.index(e0.rebalance),
            format_func=lambda k: REBALANCE_RULES[k])

        # Trading day. The default reproduces the period-end calendar, so
        # leaving this alone changes nothing.
        day_rule, day_of_month, weekday, nth = "last", 15, 4, 1
        anchor_month = int(getattr(e0, "anchor_month", 12))
        if rebalance != "D":
            _RULE_LABELS = {
                "last": "Last trading day", "first": "First trading day",
                "day": "A day of the month", "nth_weekday": "Nth weekday",
                "last_weekday": "Last weekday",
            }
            _keys = list(_RULE_LABELS)
            day_rule = st.selectbox(
                "Trading day", _keys,
                index=_keys.index(getattr(e0, "day_rule", "last")),
                format_func=lambda k: _RULE_LABELS[k],
                help="Which day inside the period the trade happens. A strategy "
                     "that only works on month-end has been tested on one day "
                     "out of twenty, not on a month.")
            if day_rule == "day":
                day_of_month = st.slider("Day of month", 1, 31,
                                         int(getattr(e0, "day_of_month", 15)),
                                         help="Clamped to the month's length, then "
                                              "moved to the nearest session inside "
                                              "the same month.")
            elif day_rule in ("nth_weekday", "last_weekday"):
                weekday = SCHED.WEEKDAYS.index(st.selectbox(
                    "Weekday", SCHED.WEEKDAYS,
                    index=int(getattr(e0, "weekday", 4))))
                if day_rule == "nth_weekday":
                    nth = st.selectbox("Which one", [1, 2, 3, 4],
                                       index=int(getattr(e0, "nth", 1)) - 1,
                                       format_func=lambda n: ["1st","2nd","3rd","4th"][n-1])
            if rebalance == "A":
                anchor_month = SCHED.MONTHS.index(st.selectbox(
                    "Month", SCHED.MONTHS, index=anchor_month - 1,
                    help="Rebalance every year in this month.")) + 1
            elif rebalance == "Q":
                _q = {12: "Mar / Jun / Sep / Dec", 1: "Jan / Apr / Jul / Oct",
                      2: "Feb / May / Aug / Nov"}
                _qk = list(_q)
                anchor_month = st.selectbox(
                    "Quarter months", _qk,
                    index=_qk.index(anchor_month) if anchor_month in _qk else 0,
                    format_func=lambda k: _q[k],
                    help="Calendar quarters, or the same cadence started a month "
                         "or two later.")
            elif rebalance == "S":
                _s = {12: "Jun / Dec", 1: "Jan / Jul", 2: "Feb / Aug", 3: "Mar / Sep",
                      4: "Apr / Oct", 5: "May / Nov"}
                _sk = list(_s)
                _a = anchor_month if anchor_month in _sk else (
                    anchor_month - 6 if anchor_month - 6 in _sk else 12)
                anchor_month = st.selectbox(
                    "Months", _sk, index=_sk.index(_a), format_func=lambda k: _s[k],
                    help="Rebalance twice a year, six months apart: June and "
                         "December by default.")
            _preview = SCHED.RebalanceSpec(
                frequency=rebalance, day_rule=day_rule, day_of_month=day_of_month,
                weekday=weekday, nth=nth, anchor_month=anchor_month)
            st.markdown(f'<div class="note">{_preview.label()}</div>',
                        unsafe_allow_html=True)
        if is_vqc:
            st.markdown(
                '<div class="note">Defaults below (lag 0, open execution, whole '
                'shares, 5bps commission/slippage) match what VQC\u2019s own '
                'Backtest page uses, so a run here lines up with VQC\u2019s '
                'inline result for the same weights. Change any of them to '
                'test different assumptions.</div>', unsafe_allow_html=True)
        lag = st.slider("Execution lag (days)", 0, 5,
                        0 if is_vqc else int(e0.execution_lag),
                        key=f"exec_lag_{source}",
                        help="1 = signal at the close, executed the next session. "
                             "0 assumes execution at the price that produced the signal. "
                             "VQC-export weights already carry a firm trade date, so this "
                             "defaults to 0 for that source.")
        exec_price = st.selectbox(
            "Execution price", ["Close", "Open (marked at the close)"],
            index=1 if (is_vqc or e0.execute_at_open) else 0,
            key=f"exec_price_{source}",
            help="Trading at the open splits the day in two: the overnight move is "
                 "earned on the old weights, the intraday move on the new ones. It is "
                 "the more realistic assumption for an order placed after a "
                 "prior-close signal. Needs opening prices: Yahoo Finance, an "
                 "Open column in an imported file, or the Open prices "
                 "under VQC export.")
        exec_at_open = exec_price.startswith("Open")
        if exec_at_open and not has_open_data:
            st.markdown('<div class="flag">No opening prices for this source: '
                        'execution falls back to the close.</div>',
                        unsafe_allow_html=True)
        trim_warm = st.checkbox(
            "Trim the warm-up period", value=bool(e0.trim_warmup),
            help="Indicators are blind until they have enough history. Those early "
                 "sessions sit in cash and still earn the cash rate, which lifts the "
                 "reported return and dilutes volatility. Trimming starts the record "
                 "on the first day capital is actually at risk, for the strategy and "
                 "the benchmark alike.")
        capital = st.number_input("Initial capital ($)", 1_000, 1_000_000_000,
                                  int(e0.initial_capital), 10_000)
        max_lev = st.slider("Max leverage", 0.5, 2.0, float(e0.max_leverage), 0.1)
        whole_shares = st.checkbox(
            "Trade whole units only", key=f"whole_shares_{source}",
            value=True if is_vqc else bool(getattr(e0, "whole_shares", False)),
            help="Rounds every order down to a whole share. Realistic for a "
                 "small account, where indivisibility leaves idle cash and the "
                 "book cannot sit exactly on its targets. Leave off to allow "
                 "fractional units, which most brokers now support. VQC's own "
                 "backtest always trades whole shares, so this defaults on for "
                 "that source.")

        _SWEEP = {"none": "Only at rebalances", "W": "Weekly", "M": "Monthly",
                  "Q": "Quarterly"}
        cash_sweep = st.selectbox(
            "Reinvest cash between rebalances", list(_SWEEP),
            index=list(_SWEEP).index(getattr(e0, "cash_sweep", "none") or "none"),
            format_func=lambda k: _SWEEP[k],
            help="Dividends and other cash wait for the next rebalance by "
                 "default. With a schedule, cash above the buffer is put back to "
                 "work at each period end in between: buys only, toward the "
                 "weights the last rebalance targeted, filling the positions "
                 "furthest below target first and never lifting one above it. "
                 "No new signal is read between rebalances.")
        sw1, sw2 = st.columns(2)
        cash_buffer = sw1.number_input(
            "Cash buffer (%)", 0.0, 50.0,
            float(getattr(e0, "cash_buffer", 0.01)) * 100, 0.25,
            help="Cash left uninvested after each reinvestment, e.g. to meet "
                 "the management fee without selling.") / 100.0
        cash_sweep_thr = sw2.number_input(
            "Or when cash exceeds (%)", 0.0, 100.0,
            float(getattr(e0, "cash_sweep_threshold", 0.0)) * 100, 0.5,
            help="Also reinvest, on the next session, whenever cash closes above "
                 "this share of the portfolio. 0 turns the trigger off. Must be "
                 "above the buffer.") / 100.0

# --- Comparison strategies ---
# Each runs over the same universe, calendar, execution rules and frictions
# as the strategy above, so a gap between two of them is the model's alone.
cmp_specs: List[Dict[str, Any]] = []
cmp_bench_idx = 0
with st.sidebar.expander(
        "Compare strategies",
        expanded=bool(bench_is_strategy or st.session_state.get("ncmp", 0))):
    st.markdown('<div class="note">Add up to three more models to set '
                'against this one on the Compare tab, or pick one as the '
                'benchmark above. Same universe, rebalancing, execution and '
                'frictions; every strategy is measured from the latest '
                'date any of them first holds a position.</div>',
                unsafe_allow_html=True)
    n_cmp = st.number_input("Extra strategies", 0, 3, 1 if bench_is_strategy else 0,
                            1, key="ncmp")
    _cmp_pool = sorted(REGISTRY.keys(), key=lambda k: REGISTRY[k].label)
    # Suggested models: not the main one, and none that need imported data
    # that is not there, since those would simply hold cash.
    _cmp_default = [k for k in _cmp_pool if k != strat_key
                    and (exog_columns or not REGISTRY[k].needs_exog)] or _cmp_pool
    for i in range(int(n_cmp)):
        st.markdown(f'<div class="eyebrow" style="margin:.8rem 0 .25rem;">'
                    f'Strategy {chr(66 + i)}</div>', unsafe_allow_html=True)
        key_c = st.selectbox(
            "Model", _cmp_pool,
            index=_cmp_pool.index(_cmp_default[i % len(_cmp_default)]),
            format_func=lambda k: REGISTRY[k].label, key=f"cmp_model_{i}")
        strat_c = REGISTRY[key_c]
        with st.expander(f"{strat_c.label} parameters", expanded=False):
            params_c = strategy_inputs(strat_c, f"cmp_{i}_{key_c}")
        if strat_c.needs_exog and not exog_columns:
            st.markdown('<div class="flag">This model reads exogenous series; '
                        'none is loaded, so it will hold nothing.</div>',
                        unsafe_allow_html=True)
        cmp_specs.append({"key": key_c, "params": params_c,
                          "label": strat_c.label})
    if bench_is_strategy:
        if cmp_specs:
            _cmp_names = CMP.unique_labels([], [s["label"] for s in cmp_specs])
            cmp_bench_idx = st.selectbox(
                "Use as the benchmark", range(len(cmp_specs)),
                format_func=lambda j: _cmp_names[j], key="cmp_bench_pick")
        else:
            st.markdown('<div class="flag">Add at least one strategy to use '
                        'as the benchmark.</div>', unsafe_allow_html=True)

if not bundle_locked:
    with st.sidebar.expander("Frictions", expanded=False):
        comm = st.number_input("Commission (bps)", 0.0, 200.0,
                               5.0 if is_vqc else float(c0.commission_bps), 1.0,
                               key=("comm_vqc" if is_vqc else None),
                               help="A flat broker fee. Never scaled by trade "
                                    "size or by the market-impact model below -- "
                                    "commission is a fee schedule, not a "
                                    "liquidity cost.")
        slip = st.number_input(
            "Slippage, half-spread (bps)", 0.0, 500.0,
            5.0 if is_vqc else float(c0.slippage_bps), 5.0,
            key=("slip_bps_vqc" if is_vqc else "slip_bps"),
            help="Half the bid-ask spread, charged on every trade regardless of "
                 "size. For a liquid ETF this is typically 1-5 bps; use the "
                 "per-instrument multiplier below for thinner names. Market "
                 "impact, if selected, is added on top.")

        _IMPACT_OPTS = ["None",
                        "Square-root law, scaled by volatility (recommended)",
                        "Square-root, fixed cost at 10% of volume"]
        _imp0 = {"flat": 0, "sqrt_vol": 1, "sqrt": 2}.get(
            getattr(c0, "impact_model", "flat"), 0)
        impact_label = st.selectbox(
            "Market impact", _IMPACT_OPTS, index=_imp0,
            help="Real slippage grows with how large an order is relative to "
                 "the instrument's liquidity. The square-root law is the "
                 "best-established empirical result on this (Almgren et al. "
                 "2005; Toth et al. 2011; Bouchaud et al. 2018): impact = Y "
                 "\u00d7 daily volatility \u00d7 \u221a(order \u00f7 average "
                 "daily volume). Scaling by volatility makes the same order cost "
                 "more in a turbulent market than a calm one. The fixed variant "
                 "charges a set cost at 10% of volume regardless of volatility.")
        impact_model = {0: "flat", 1: "sqrt_vol", 2: "sqrt"}[_IMPACT_OPTS.index(impact_label)]
        impact_bps10 = float(getattr(c0, "impact_bps_at_10pct_adv", 25.0))
        impact_coef = float(getattr(c0, "impact_coef", 1.0))
        if impact_model == "sqrt":
            impact_bps10 = st.number_input(
                "Impact at 10% of average daily volume (bps)", 0.0, 500.0,
                impact_bps10, 5.0,
                help="The extra cost, on top of the spread, for an order "
                     "equal to a tenth of the instrument's trailing 20-day "
                     "average volume. Doubling the order size roughly multiplies "
                     "this component by \u221a2, not by 2.")
        elif impact_model == "sqrt_vol":
            impact_coef = st.number_input(
                "Impact coefficient Y", 0.0, 5.0, impact_coef, 0.1,
                help="The constant in the square-root law. Empirical estimates "
                     "across equity markets sit between about 0.5 and 1; 1 is "
                     "the conservative end. At Y = 1, an order of 10% of daily "
                     "volume in a name moving 1% a day costs about 32 bps on top "
                     "of the spread.")
        if impact_model != "flat" and source != "Yahoo Finance" and not (
                price_import is not None and price_import.has("volume")):
            st.markdown(
                '<div class="flag">Market impact needs volume data: Yahoo '
                'Finance, or a Volume column in an imported file. Without it, '
                'every instrument pays the slippage above alone.</div>',
                unsafe_allow_html=True)

        _override_text = st.text_area(
            "Per-instrument slippage multiplier (optional)",
            value="\n".join(f"{k}: {v:g}" for k, v in
                            (getattr(c0, "slippage_overrides", {}) or {}).items()),
            height=70, placeholder="HCAL.TO: 2.5\nWXM.TO: 1.8",
            help="One per line, TICKER: multiplier. Multiplies the flat "
                 "slippage rate above for that instrument only (2.5 means "
                 "2.5\u00d7 the flat rate). For a name with no volume data, or "
                 "one known to be thinner or deeper than its volume alone "
                 "suggests. Leave blank to use the flat rate everywhere.")
        slip_overrides: Dict[str, float] = {}
        for line in _override_text.replace(",", "\n").split("\n"):
            if ":" not in line:
                continue
            k, _, v = line.partition(":")
            try:
                slip_overrides[k.strip().upper()] = float(v.strip())
            except ValueError:
                continue

        cash_rate = st.number_input("Cash rate (annual %)", 0.0, 15.0,
                                    float(c0.cash_rate_pa * 100), 0.25,
                                    key="cashrate_pct") / 100.0
        mgmt_fee = st.number_input(
            "Management fee (annual %)", 0.0, 10.0,
            float(getattr(c0, "management_fee_pa", 0.0) * 100), 0.05,
            key="mgmtfee_pct",
            help="Accrued daily on the marked value and deducted at each "
                 "month-end, which is how a fee is actually billed. A fully "
                 "invested book has no idle cash to pay from, so the deduction "
                 "sells holdings pro rata, exactly as a fund liquidates units "
                 "to meet its own fee.") / 100.0
        fx_spread = float(c0.fx_spread_bps)
        fx_cash_policy = e0.fx_cash
        fx_cash_rate = float(c0.foreign_cash_rate_pa)
        if base_currency:
            st.markdown('<div class="eyebrow" style="margin:.8rem 0 .25rem;">'
                        'Currency conversion</div>', unsafe_allow_html=True)
            fx_spread = st.number_input(
                "Exchange spread (bps, each way)", 0.0, 300.0, fx_spread, 5.0,
                key="fx_spread_bps",
                help="What it costs to move money between currencies, charged "
                     "on the amount actually converted. Roughly: 1-5 bps at an "
                     "institutional desk or Interactive Brokers, 5-15 bps for "
                     "Norbert's gambit, 100-200 bps at a bank-owned broker "
                     "converting automatically. 25 is a middle-of-the-road "
                     "default; set the one you really pay.")
            fx_cash_policy = st.radio(
                "Foreign-currency cash", ["net", "hold"],
                index=0 if fx_cash_policy == "net" else 1, horizontal=True,
                format_func=lambda k: {"net": "Convert at each trade",
                                       "hold": "Hold until needed"}[k],
                key="fx_cash_policy",
                help="Convert at each trade: at every rebalance the balance in "
                     "each foreign currency is settled, buys against sells "
                     "first, and only the remainder crosses currencies (selling "
                     "one US ETF to buy another costs no conversion). Hold until "
                     "needed: sale proceeds and dividends stay in their own "
                     "currency, earn its interest, move with its exchange rate, "
                     "and fund the next purchase there; money is converted only "
                     "to cover a shortfall. That is how a USD account behaves, "
                     "and it carries currency exposure while the cash sits.")
            fx_cash_rate = st.number_input(
                "Interest on foreign-currency cash (annual %)", 0.0, 15.0,
                fx_cash_rate * 100, 0.25, key="fx_cash_rate",
                help="Paid on every foreign-currency balance. Many brokers "
                     "pay little or nothing on USD cash.") / 100.0
        fee_pays_frictions = st.checkbox(
            "Fee liquidation pays the same commission and slippage",
            value=bool(getattr(c0, "apply_frictions_to_fee_liquidation", True)),
            help="An involuntary sale to raise cash for the fee is not free "
                 "just because it was involuntary. On, it pays the same costs "
                 "as any other trade and appears in the trade log tagged "
                 "\u201cFee liquidation\u201d; off reproduces the earlier, "
                 "simpler behaviour.")

st.sidebar.markdown("")

run_clicked = st.sidebar.button("Run backtest")

# ----------------------------------------------------------------------
# Configuration assembly
# ----------------------------------------------------------------------
_suffix = {"By asset class": " by class", "Core + strategy": " + core",
           "Blend of strategies": " blend"}.get(construction, "")
_blend_label = (" + ".join(b["label"] for b in blend_sleeves)
                if (mode == "builtin" and construction == "Blend of strategies"
                    and blend_sleeves) else None)
run_label = (_blend_label if _blend_label else
             ((strategy.label + _suffix) if mode == "builtin"
             else (f"Imported weights: {w_source}" if w_source
                   else "Imported weights")))

cfg = RunConfig(
    label=run_label,
    data=DataConfig(
        source=("yfinance" if source == "Yahoo Finance"
               else "vqc" if source == "VQC export" else "upload"),
        tickers=sel_universe,
        start=str(start) if start else "1990-01-01",
        end=str(end) if end else None,
        benchmark=(None if benchmark == BLEND else benchmark),
        cash_proxy=cash_proxy,
        adjusted=bool(adjusted), use_dividends=bool(use_divs),
        base_currency=base_currency,
        currencies=(dict(fx_preview.raw) if (base_currency and fx_preview is not None)
                    else {}),
    ),
    exog=ExogConfig(
        enabled=exog_raw is not None,
        publication_lag_days=int(exog_lag),
        columns=exog_columns,
        note=", ".join(f.name for f in exog_files) if exog_files else "",
    ),
    strategy=StrategyConfig(mode=mode, name=strat_key, params=params,
                            weights_normalize=w_normalize,
                            weights_calendar=w_calendar,
                            weights_source=w_source),
    engine=EngineConfig(initial_capital=float(capital), rebalance=rebalance,
                        execution_lag=int(lag), max_leverage=float(max_lev),
                        execute_at_open=bool(exec_at_open and has_open_data),
                        trim_warmup=bool(trim_warm),
                        whole_shares=bool(whole_shares),
                        cash_sweep=cash_sweep,
                        cash_sweep_threshold=float(cash_sweep_thr),
                        cash_buffer=float(cash_buffer),
                        day_rule=day_rule, day_of_month=int(day_of_month),
                        weekday=int(weekday), nth=int(nth),
                        anchor_month=int(anchor_month),
                        fx_cash=fx_cash_policy),
    costs=CostConfig(commission_bps=comm, slippage_bps=slip,
                     fx_spread_bps=float(fx_spread),
                     foreign_cash_rate_pa=float(fx_cash_rate),
                     impact_model=impact_model,
                     impact_bps_at_10pct_adv=impact_bps10,
                     impact_coef=impact_coef,
                     slippage_overrides=dict(slip_overrides),
                     cash_rate_pa=cash_rate, management_fee_pa=mgmt_fee,
                     apply_frictions_to_fee_liquidation=fee_pays_frictions),
)

# ----------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------
st.markdown(
    '<div class="masthead"><h1>Quant Backtest Studio</h1>'
    '<div class="sub">Backtest</div></div>',
    unsafe_allow_html=True)

if upload_error:
    st.error(f"The file could not be read: {upload_error}")

problems = cfg.validate()
blocking = [p for p in problems if not p.startswith("WARNING")]
for p in problems:
    (st.error if p in blocking else st.warning)(p)

# ----------------------------------------------------------------------
# Execution
# ----------------------------------------------------------------------
def build_market() -> MarketData:
    """Prices, plus opens and dividends when the settings call for them."""
    if source == "Yahoo Finance":
        needed = list(dict.fromkeys(
            sel_universe
            + [t for t in (benchmark, cash_proxy) if t and t != BLEND]
            + list(bench_blend.keys())))
        # Adjusted close is fetched whenever the benchmark is measured on
        # total return while the strategy runs on price-return prices.
        need_div = bool(use_divs) or (
            benchmark is not None
            and bench_mode.startswith("Price return + dividends"))
        # Volume is fetched automatically once the volume-aware impact
        # model is selected in Frictions -- no separate control to forget.
        need_ohlc = (impact_model != "flat")
        return fetch_market(tuple(needed), str(start), str(end),
                            bool(adjusted), bool(exec_at_open) or need_ohlc,
                            need_div, need_ohlc)
    if source == "VQC export":
        if prices_raw is None:
            raise RuntimeError("No VQC prices file loaded.")
        # VQC's export is price-return (TR.PriceClose, split-adjusted but
        # NOT dividend-adjusted) with dividends supplied separately -- the
        # exact opposite convention from this branch's neighbour below,
        # which assumes a single price file is already total-return.
        # Mixing the two up here would double-count VQC's dividends.
        close = prices_raw
        adj_close = None
        notes: List[str] = []
        # Benchmark instruments the export does not carry come from Yahoo
        # Finance as total return: the typed ticker, and the components of
        # a blend (the default XIC.TO / XBB.TO blend included).
        extra = list(dict.fromkeys(
            ([_yahoo_bench] if _yahoo_bench else [])
            + (list(bench_blend.keys()) if benchmark == BLEND else [])))
        extra = [t for t in extra if t not in close.columns]
        if extra:
            try:
                bench_md = fetch_market(
                    tuple(extra), str(close.index.min().date()),
                    str((close.index.max() + pd.Timedelta(days=1)).date()),
                    True, False, False, False)
                got = [t for t in extra if t in bench_md.close.columns
                       and bench_md.close[t].notna().any()]
                if got:
                    bpx = bench_md.close[got].reindex(close.index).ffill()
                    close = pd.concat([close, bpx], axis=1)
                    adj_close = bpx
                for t in extra:
                    if t not in got:
                        notes.append(f"Benchmark {t}: no prices from Yahoo "
                                     f"Finance for the export's period.")
            except Exception as exc:
                notes.append(f"Could not fetch the benchmark "
                             f"({', '.join(extra)}) from Yahoo Finance: {exc}")
        return MarketData(close=close, open=vqc_open_raw, dividends=vqc_div_raw,
                          adj_close=adj_close, adjusted=False, notes=notes)
    if price_import is None or not price_import.instruments:
        raise RuntimeError("No file loaded.")
    return PI.to_market(price_import, file_convention or "auto")


if run_clicked and not blocking:
    try:
        with st.spinner("Loading prices..."):
            market = build_market()
            fx_book = None
            if cfg.data.base_currency:
                with st.spinner("Loading exchange rates..."):
                    fx_book = fetch_fxbook(
                        tuple(_fx_universe), cfg.data.base_currency,
                        tuple(sorted((k, v) for k, v in cfg.data.currencies.items())),
                        source == "Yahoo Finance",
                        str(cfg.data.start), cfg.data.end)
                # A cash proxy outside the universe is a RATE, not a holding:
                # its own-currency return is what cash earns, so it is not
                # converted (that would pour exchange-rate noise into cash).
                market = fx_book.convert_market(
                    market, skip=([cash_proxy] if cash_proxy and
                                  cash_proxy not in sel_universe else []),
                    at_open=bool(cfg.engine.execute_at_open
                                 and market.open is not None))
            prices, quality = clean_prices(market.close, cfg.data)
            for msg in market.notes:
                quality.warnings.append(msg)
            if fx_book is not None and cash_proxy:
                _pc_ccy = fx_book.currency_of(cash_proxy)
                if _pc_ccy != fx_book.base:
                    quality.warnings.append(
                        f"The cash proxy {cash_proxy} is quoted in {_pc_ccy}, not "
                        f"{fx_book.base}: its own-currency return is used as the "
                        f"{fx_book.base} cash rate. Use a {fx_book.base} cash ETF "
                        f"or a fixed rate for a cash rate that belongs to the "
                        f"base currency.")
            if fx_book is not None and not fx_book.is_active(
                    [c for c in sel_universe]):
                quality.warnings.append(
                    f"Every instrument is quoted in {fx_book.base}: nothing was "
                    f"converted.")

        cash_px = prices[cash_proxy] if (cash_proxy and cash_proxy in prices.columns) else None
        drop = [c for c in [cash_proxy] if c and c in prices.columns and c not in sel_universe]
        universe = prices.drop(columns=drop)
        universe = universe[[c for c in sel_universe if c in universe.columns]]

        if universe.empty or universe.shape[1] == 0:
            st.error("No usable instrument in the selected universe.")
            st.stop()

        # Exogenous series: publication lag, then alignment
        exog_aligned, ex_rep = None, None
        if exog_raw is not None and not exog_raw.empty:
            exog_aligned = prepare_exog(exog_raw, universe.index, exog_lag)
            ex_rep = exog_report(exog_raw, exog_aligned, exog_lag, universe.index)

        # The cash series strategies compare against. A proxy ETF when one
        # is selected, otherwise a series compounding the fixed rate, so an
        # excess-return test still has something real to measure against.
        if cash_px is not None:
            cash_series = cash_px
        elif float(cfg.costs.cash_rate_pa) != 0.0:
            cash_series = pd.Series(
                100.0 * (1.0 + float(cfg.costs.cash_rate_pa) / 252.0)
                ** np.arange(len(universe.index)), index=universe.index)
        else:
            cash_series = None

        w_report, rebal_dates, sleeve_report = None, None, None
        with st.spinner("Generating signals and running simulation..."):
            if mode == "external_weights":
                if weights_raw is None or weights_raw.empty:
                    st.error("No target weights file was imported.")
                    st.stop()
                weights, rebal_dates, w_report = prepare_target_weights(
                    weights_raw, universe.index, list(universe.columns),
                    w_normalize, float(max_lev))
                if w_calendar == "Engine calendar":
                    # Weights stay those from the file, but the portfolio is
                    # reset onto them at every engine checkpoint: drift
                    # between two file rows is corrected.
                    rebal_dates = None
            else:
                # Sleeves resolve to an ordinary weight frame; from here the
                # engine cannot tell whether sleeves were involved.
                if construction == "By asset class" and class_budgets:
                    sleeves = ALLOC.sleeves_from_classes(
                        {t: c for t, c in class_map.items() if t in universe.columns},
                        class_budgets, strat_key, params)
                    weights, sleeve_report = ALLOC.resolve(
                        universe, sleeves, REGISTRY, exog_aligned,
                        float(cfg.engine.max_leverage), cash=cash_series)
                elif construction == "Blend of strategies" and blend_sleeves:
                    sleeves = [
                        ALLOC.Sleeve(
                            f"{b['label']}", float(b["budget"]),
                            list(universe.columns), mode="strategy",
                            strategy_key=b["key"], params=dict(b["params"]))
                        for b in blend_sleeves if b["budget"] > 1e-9
                    ]
                    weights, sleeve_report = ALLOC.resolve(
                        universe, sleeves, REGISTRY, exog_aligned,
                        float(cfg.engine.max_leverage), cash=cash_series)
                elif construction == "Core + strategy":
                    core = ALLOC.parse_fixed(core_spec, list(universe.columns))
                    sleeves = []
                    if core and core_budget > 0:
                        sleeves.append(ALLOC.Sleeve(
                            "Core", float(core_budget), list(core),
                            mode="fixed", fixed=core))
                    sat = 1.0 - float(core_budget)
                    if sat > 1e-9:
                        pool = [c for c in universe.columns
                                if not (core_exclusive and c in core)]
                        if not pool:
                            st.warning(
                                "The core covers the whole universe, leaving "
                                "the strategy nothing to pick from. Its share "
                                "stays in cash.")
                        else:
                            sleeves.append(ALLOC.Sleeve(
                                "Strategy", sat, pool,
                                mode="strategy", strategy_key=strat_key,
                                params=dict(params)))
                    weights, sleeve_report = ALLOC.resolve(
                        universe, sleeves, REGISTRY, exog_aligned,
                        float(cfg.engine.max_leverage), cash=cash_series)
                else:
                    weights = strategy.generate(universe, params, exog_aligned,
                                                cash_series)

            cols = list(universe.columns)
            open_px = None
            if market.open is not None and cfg.engine.execute_at_open:
                open_px = market.open.reindex(index=universe.index,
                                              columns=cols)
            div_px = None
            if market.dividends is not None and cfg.data.use_dividends:
                div_px = market.dividends.reindex(index=universe.index,
                                                  columns=cols).fillna(0.0)
            vol_px = None
            if market.volume is not None and cfg.costs.impact_model != "flat":
                vol_px = market.volume.reindex(index=universe.index, columns=cols)

            # A VQC export's universe is survivorship-bias-free: delisted
            # names carry a caret suffix (e.g. VRN.TO^E25) and their price
            # series genuinely ends at delisting. Without this, a holding
            # that delists is marked at zero forever instead of closed out
            # at its last (possibly reviewed-terminal) price -- the caret
            # is exactly what distinguishes "this name delisted" from an
            # ordinary data gap, so it's the only source used here, never
            # inferred from wherever a price series happens to end.
            delistable_assets = ({c for c in cols if "^" in c}
                                 if cfg.data.source == "vqc" else None)
            result = run_backtest(universe, weights, cfg.engine, cfg.costs,
                                  cash_px, run_label, rebal_dates,
                                  open_prices=open_px, dividends=div_px,
                                  volume=vol_px, fx=fx_book,
                                  liquidate_on_delist=bool(delistable_assets),
                                  delistable_assets=delistable_assets)
            # Comparison strategies: the same inputs, calendar, execution and
            # frictions as the main run, each with its own model.
            cmp_results: Dict[str, Any] = {}
            cmp_weights: Dict[str, pd.DataFrame] = {}
            cmp_names = CMP.unique_labels(
                [run_label], [s["label"] for s in cmp_specs])
            for spec, name in zip(cmp_specs, cmp_names):
                try:
                    w_c = REGISTRY[spec["key"]].generate(
                        universe, spec["params"], exog_aligned, cash_series)
                    cmp_weights[name] = w_c
                    cmp_results[name] = run_backtest(
                        universe, w_c, cfg.engine, cfg.costs, cash_px, name,
                        None, open_prices=open_px, dividends=div_px,
                        volume=vol_px, fx=fx_book,
                        liquidate_on_delist=bool(delistable_assets),
                        delistable_assets=delistable_assets)
                except Exception as exc:
                    quality.warnings.append(
                        f"Comparison strategy {name} failed: {exc}")
            bench_strat_name = (cmp_names[cmp_bench_idx] if bench_is_strategy
                                and cmp_bench_idx < len(cmp_names)
                                and cmp_names[cmp_bench_idx] in cmp_results
                                else None)

            # Where the model itself first takes a position. A permanently
            # held core keeps total exposure above zero from session one,
            # hiding the model's warm-up; the record starts here instead.
            sig_start = (sleeve_report.signal_start
                         if sleeve_report is not None else None)
            # With several strategies the record starts on the latest date
            # any of them first holds a position. One that was invested
            # earlier would only be cut down to that date, never paying to
            # enter on it, so it is run again with its weights held at zero
            # until then: every strategy buys, and pays, on the shared date.
            shared_start = None
            if cfg.engine.trim_warmup:
                shared_start = common_start(
                    result, *cmp_results.values(), signal_start=sig_start)
            if shared_start is not None and cmp_results:
                def _enter_on_shared_start(r, w, dates=None):
                    first = first_active_date(r)
                    if first is None or first >= shared_start:
                        return r
                    return run_backtest(
                        universe,
                        CMP.masked_until(w, shared_start, cfg.engine.execution_lag),
                        cfg.engine, cfg.costs, cash_px, r.label, dates,
                        open_prices=open_px, dividends=div_px, volume=vol_px,
                        fx=fx_book)
                result = _enter_on_shared_start(result, weights, rebal_dates)
                cmp_results = {k: _enter_on_shared_start(v, cmp_weights[k])
                               for k, v in cmp_results.items()}

            # A benchmark that pays frictions buys on the shared start date,
            # not on its own first session: its entry cost would otherwise
            # fall inside the warm-up and be trimmed away with it.
            bench_costs = benchmark_costs(cfg.costs, bench_fric)
            bench_vol, bench_start = None, None
            if bench_costs is not None:
                if market.volume is not None and cfg.costs.impact_model != "flat":
                    bench_vol = market.volume.reindex(index=prices.index)
                bench_start = shared_start
            bench = None
            bdiv = None
            if benchmark == BLEND and bench_blend:
                have = {k: v for k, v in bench_blend.items() if k in prices.columns}
                missing = [k for k in bench_blend if k not in prices.columns]
                if missing:
                    quality.warnings.append(
                        "Benchmark component(s) unavailable and dropped: "
                        + ", ".join(missing))
                if have:
                    bsrc, bdiv = prices, None
                    if bench_mode.startswith("Total return") and \
                            market.adj_close is not None:
                        bsrc = market.adj_close.reindex(prices.index)
                    elif bench_mode.startswith("Price return + dividends"):
                        if market.dividends is not None:
                            bdiv = market.dividends.reindex(prices.index)
                        else:
                            quality.warnings.append(
                                "No dividend data for the benchmark blend: it "
                                "is shown on price return only, which "
                                "understates it.")
                    _tot = sum(abs(v) for v in have.values()) or 1.0
                    blabel = " / ".join(
                        f"{k} {abs(v)/_tot*100:.0f}%" for k, v in have.items())
                    try:
                        bench = blended_benchmark(
                            bsrc, have, cfg.engine, blabel,
                            dividends=bdiv, rebalance=bench_blend_rule,
                            costs=bench_costs, volume=bench_vol,
                            start=bench_start)
                    except Exception as exc:
                        quality.warnings.append(f"Benchmark blend failed: {exc}")
            elif benchmark and benchmark in prices.columns:
                bseries, bdiv = prices[benchmark], None
                if bench_mode.startswith("Total return"):
                    # If the strategy runs on price-return prices, the
                    # total-return series is the separate adjusted close.
                    if market.adj_close is not None and \
                            benchmark in market.adj_close.columns:
                        bseries = market.adj_close[benchmark].reindex(prices.index)
                    elif not market.adjusted:
                        quality.warnings.append(
                            f"No adjusted close for {benchmark}: the benchmark "
                            f"is measured on price return, which understates "
                            f"it. Supply an Adj Close column, or choose "
                            f"\u201cPrice return + dividends\u201d.")
                elif bench_mode.startswith("Price return + dividends"):
                    if market.dividends is not None and \
                            benchmark in market.dividends.columns:
                        bdiv = market.dividends[benchmark].reindex(prices.index)
                    else:
                        quality.warnings.append(
                            f"No dividend data available for {benchmark}: the "
                            f"benchmark is shown on price return only, which "
                            f"understates it.")
                bench = benchmark_result(bseries.dropna(), cfg.engine, benchmark,
                                         dividends=bdiv,
                                         reinvest_rule=cfg.engine.rebalance,
                                         costs=bench_costs, volume=bench_vol,
                                         start=bench_start)

            if bench_strat_name is not None:
                bench = cmp_results[bench_strat_name]
                bdiv = div_px          # for the benchmark's tax calculation
            elif bench_is_strategy:
                quality.warnings.append(
                    "No strategy was available to use as the benchmark: the "
                    "run has none.")

            # Warm-up: both series must start on the same day or the
            # benchmark is credited with a stretch the strategy sat out.
            raw_start = result.equity.index[0]
            if cfg.engine.trim_warmup:
                aligned = align_start(
                    result, bench, *cmp_results.values(),
                    initial_capital=cfg.engine.initial_capital,
                    signal_start=sig_start)
                result, bench = aligned[0], aligned[1]
                cmp_results = dict(zip(cmp_results, aligned[2:]))
                if bench_strat_name is not None:
                    bench = cmp_results[bench_strat_name]

        st.session_state["run"] = {
            "result": result, "bench": bench, "bench_dividends": bdiv,
            "prices": universe,
            "cash": cash_px, "quality": quality, "cfg": cfg,
            "params": dict(params), "strategy_key": strat_key, "mode": mode,
            "exog": exog_aligned, "exog_raw": exog_raw, "exog_report": ex_rep,
            "weights_report": w_report, "rebalance_dates": rebal_dates,
            "weights": weights,
            "sleeves": sleeve_report,
            "cash_series": cash_series,
            "volume": vol_px,
            "dividends": div_px,
            "open": open_px,
            "fx": fx_book,
            "construction": construction,
            # Asset class per instrument, for the Attribution tab: the
            # sleeve assignment when the run was built by asset class,
            # otherwise the preset's own tags.
            "classes": (dict(class_map) if class_map else PRESETS.classes_for(
                st.session_state.get("_preset_applied", ""), list(universe.columns))),
            # GICS sector per instrument, from a VQC export, for the
            # Attribution tab and the Excel report.
            "sectors": (dict(vqc_sectors) if source == "VQC export" else {}),
            # Month-end holdings of a fund in the book, from the same bundle:
            # Attribution can then split the fund by constituent.
            "lookthrough": (vqc_look if source == "VQC export" else None),
            "market": market,
            "bench_mode": bench_mode,
            "bench_frictions": (list(bench_fric) if bench is not None
                                and bench_strat_name is None else []),
            "compare": cmp_results,
            "bench_strategy": bench_strat_name,
            "raw_start": raw_start,
            "trimmed": bool(cfg.engine.trim_warmup
                            and result.equity.index[0] > raw_start),
            "stamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
        }
        for k in ("sweep", "mc", "daysweep", "report_html", "report_pdf"):
            st.session_state.pop(k, None)
    except Exception as exc:
        st.error(f"The backtest stopped: {exc}")

run = st.session_state.get("run")

if run is None:
    st.markdown(
        '<div class="note">Pick a source on the left, then run the backtest. '
        'Everything below fills in from that one action.</div>',
        unsafe_allow_html=True)

    routes = [
        ("Simulate a strategy",
         "Pull ETFs from Yahoo Finance or upload a price file, choose a model, "
         "and the engine handles drift, frictions and execution."),
        ("Test an allocation you already have",
         "Upload target weights from a spreadsheet or committee and measure "
         "them under the same frictions as any built-in model."),
        ("Analyse a track record",
         "Set the source to Return stream: upload periodic returns or pick "
         "Yahoo tickers, and get the statistics with no simulation at all."),
    ]
    left, right = st.columns([1, 1.3], gap="large")
    with left:
        eyebrow("Where to start")
        st.markdown("".join(f'<div class="route"><div class="t">{t}</div>'
                            f'<div class="b">{b}</div></div>' for t, b in routes),
                    unsafe_allow_html=True)
    with right:
        eyebrow(f"{len(REGISTRY)} models")
        st.markdown("".join(
            f'<details class="strat"><summary>{REGISTRY[k].label}</summary>'
            f'<div class="ds">{REGISTRY[k].description}</div></details>'
            for k in sorted(REGISTRY, key=lambda x: REGISTRY[x].label)),
            unsafe_allow_html=True)
    st.stop()

# ----------------------------------------------------------------------
# Results
# ----------------------------------------------------------------------
res = run["result"]
bench = run["bench"]
universe = run["prices"]
quality = run["quality"]
rcfg: RunConfig = run["cfg"]
ppy = rcfg.engine.periods_per_year
run_mode = run.get("mode", "builtin")
exog_used = run.get("exog")
ex_rep = run.get("exog_report")
w_report = run.get("weights_report")
sleeve_report = run.get("sleeves")
run_rebal = run.get("rebalance_dates")

bench_r = bench.returns if bench is not None else None
# The risk-free rate is what the portfolio's own cash earned: the cash proxy
# when one is set, otherwise the cash rate -- the same series the engine
# credits, so Sharpe, Sortino and alpha are in excess of the real
# alternative to being invested.
rf_bt = _cash_returns(res.equity.index, run.get("cash"), rcfg.costs.cash_rate_pa, ppy)
rf_bt_label = (f"cash proxy {rcfg.data.cash_proxy}" if rcfg.data.cash_proxy
               else f"{rcfg.costs.cash_rate_pa * 100:.2f}% a year (cash rate)")
stats = M.summary(res.returns, res.equity, bench_r, res.turnover,
                  res.exposure, rf_bt, ppy)
bstats = M.summary(bench.returns, bench.equity, None, None, None,
                   rf_bt, ppy) if bench is not None else {}

# Context strip: which run is on screen, visible from every tab.
_bits = [f'<span class="lead">{rcfg.label}</span>']
_bits.append(f'<span class="item">{res.equity.index[0].date()} '
             f'&rarr; {res.equity.index[-1].date()}</span>')
_bits.append(f'<span class="item">{len(universe.columns)} instrument'
             f'{"s" if len(universe.columns) != 1 else ""}</span>')
_bits.append(f'<span class="item">{REBALANCE_RULES.get(rcfg.engine.rebalance, "").lower()}</span>')
if bench is not None:
    _bits.append(f'<span class="item">vs <b>{bench.label}</b></span>')
_cagr = stats.get("CAGR", float("nan"))
if _cagr == _cagr:
    _bits.append(f'<span class="item">CAGR <b>{M.format_metric("CAGR", _cagr)}</b></span>')
if run.get("trimmed"):
    _bits.append('<span class="item">warm-up trimmed</span>')
st.markdown(f'<div class="runbar">{"".join(_bits)}</div>', unsafe_allow_html=True)

battr_cfg = None        # set by the Attribution tab; the Excel export reuses it
tabs = st.tabs(["Results", "Compare", "Signals", "Positions", "Attribution",
                "Tax", "Robustness", "Data", "Builder", "Export", "Diversification"])

# --------------------------- RESULTS -----------------------------------
with tabs[0]:
    if run.get("trimmed"):
        dropped = run["raw_start"].date()
        _why = ("the first day the model took a position"
                if (sleeve_report is not None
                    and sleeve_report.signal_start is not None)
                else "the first day the strategy held a position")
        note(f"Warm-up trimmed: the record starts on "
             f"{res.equity.index[0].date()}, {_why}, rather than {dropped}. "
             f"Anything held before that (a fixed core, cash) is "
             f"excluded, and the benchmark is measured over the same window.")
    _nx, _nx_err = _next_rebalance_for(run)
    if _nx is not None:
        note("<b>Next rebalance.</b> " + _nx.headline()
             + " The trade list is in Positions.")
    keys = ["CAGR", "Volatility", "Sharpe", "Max Drawdown", "Calmar", "Sortino"]
    cols = st.columns(len(keys))
    for col, k in zip(cols, keys):
        with col:
            v = stats.get(k, np.nan)
            tone = ""
            if k in ("CAGR", "Sharpe", "Calmar", "Sortino"):
                tone = "pos" if (v == v and v > 0) else "neg"
            elif k == "Max Drawdown":
                tone = "neg"
            sub = ""
            if bstats:
                bv = bstats.get(k, np.nan)
                if bv == bv:
                    sub = f"bench. {M.format_metric(k, bv)}"
            dial(k, M.format_metric(k, v), sub, tone)

    st.write("")
    c1, c2 = st.columns([3, 1])
    log_scale = c2.toggle("Log scale", value=True,
                          help="A log scale makes relative changes comparable "
                               "across the whole period.")
    curves = {res.label: res.equity}
    if bench is not None:
        curves[bench.label] = bench.equity
    # align_results rebases both curves to 100 at their *common* start, which
    # is the only way the comparison means anything when one series begins
    # earlier than the other.
    rebased = align_results(curves)
    st.plotly_chart(C.equity_curve(rebased, log_scale), use_container_width=True,
                    config={"displaylogo": False})

    st.plotly_chart(C.underwater({k: v for k, v in curves.items()}),
                    use_container_width=True, config={"displaylogo": False})

    left, right = st.columns([1.15, 1])
    with left:
        st.plotly_chart(C.monthly_heatmap(res.returns, ppy=ppy),
                        use_container_width=True,
                        config={"displaylogo": False})
    with right:
        st.plotly_chart(C.return_distribution(res.returns, ppy=ppy),
                        use_container_width=True,
                        config={"displaylogo": False})
        win = min(252, max(63, len(res.returns) // 6))
        st.plotly_chart(
            C.rolling_metric(M.rolling_sharpe(res.returns, win, ppy, rf_bt),
                             "Rolling Sharpe", ref=0.0,
                             title=f"Rolling Sharpe over {win} sessions"),
            use_container_width=True, config={"displaylogo": False})

    eyebrow("Full statistics")
    order = list(stats.keys())
    tbl = pd.DataFrame({
        "Metric": order,
        rcfg.label: [M.format_metric(k, stats[k]) for k in order],
    })
    if bstats:
        tbl[bench.label] = [M.format_metric(k, bstats.get(k, np.nan)) for k in order]
    st.dataframe(tbl, use_container_width=True, hide_index=True)

    with st.expander("CIPM appraisal: risk-adjusted, relative and drawdown measures"):
        _ap = CIPM.appraisal_table(res.returns, bench_r, rf_bt, ppy)
        st.dataframe(CIPM.format_appraisal(_ap), use_container_width=True,
                     hide_index=True, height=min(900, 38 + 35 * len(_ap)))
        note("One consistent set: same dates, same risk-free, population "
             "standard deviation, geometric annualisation and geometric excess "
             "return. Alpha, beta, Treynor and the appraisal ratio are "
             "withheld when R\u00b2 against the benchmark is below 0.70, since "
             "the regression then explains too little to mean anything. "
             "Annualised figures need a full year of history.")
        st.caption(CIPM.methodology_block(
            ppy, rf=rf_bt_label, benchmark=(bench.label if bench is not None else "none"),
            n_obs=len(res.returns)))

    eyebrow("Trailing periods")
    ptabs = M.period_table(res.equity, res.returns,
                           bench.equity if bench is not None else None,
                           bench.returns if bench is not None else None,
                           ppy, rcfg.label, bench.label if bench is not None else "Benchmark")
    fmt = _fmt_period_tables(ptabs, rcfg.label,
                             bench.label if bench is not None else None)
    if not fmt["trailing"].empty:
        _cols = [c for c in fmt["trailing"].columns
                 if c not in ("Period", "Annualized", "From", "To")]
        st.dataframe(signed(fmt["trailing"], _cols, emphasise=["Excess"]),
                     use_container_width=True, hide_index=True)
        note("Periods longer than one year are annualized; shorter ones are "
             "cumulative, as the <b>Annualized</b> column records. A window "
             "the history does not cover is omitted rather than measured "
             "over a shorter span and labelled as though it were complete.")

    eyebrow("Calendar years")
    if not fmt["calendar"].empty:
        _cols = [c for c in fmt["calendar"].columns
                 if c not in ("Year", "Partial")]
        st.dataframe(signed(fmt["calendar"], _cols, emphasise=["Excess"]),
                     use_container_width=True, hide_index=True)
        cy = ptabs["calendar"]
        if rcfg.label in cy.columns:
            st.plotly_chart(
                C.bar_series([str(y) for y in cy["Year"]],
                             (cy[rcfg.label] * 100).tolist(),
                             "Return by calendar year", "%"),
                use_container_width=True, config={"displaylogo": False})
        if (cy["Partial"].astype(str) != "").any():
            note("A partial first or last year is flagged in the "
                 "<b>Partial</b> column: those are not full-year figures.")

    eyebrow("Main drawdown episodes")
    dd_tbl = M.drawdown_table(res.equity, 6, ppy)
    if not dd_tbl.empty:
        dd_tbl["Drawdown"] = dd_tbl["Drawdown"].map(lambda v: f"{v*100:.2f}%")
        # "Recovery" mixes date objects with the string "ongoing"; Arrow
        # (Streamlit's serialization layer) rejects a mixed-type column.
        dd_tbl["Recovery"] = dd_tbl["Recovery"].astype(str)
    st.dataframe(signed(dd_tbl, ["Drawdown"]), use_container_width=True,
                 hide_index=True)

# --------------------------- COMPARE -------------------------------------
with tabs[1]:
    cmp_res = run.get("compare") or {}
    if not cmp_res:
        note("Nothing to compare yet. Under <b>Compare strategies</b> in the "
             "sidebar, add up to three more models, then run the backtest "
             "again. They run on the same universe, rebalancing, execution "
             "and frictions as this one, so the differences are the models'. "
             "You can also choose <b>Another strategy</b> as the comparison "
             "benchmark.")
    else:
        everyone = {res.label: res, **cmp_res}
        _bs = run.get("bench_strategy")
        note(f"{len(everyone)} strategies over {res.equity.index[0].date()} "
             f"to {res.equity.index[-1].date()}, the window they all share: "
             f"it starts on the latest date any of them first holds a "
             f"position, so none is credited with a stretch another sat out. "
             f"Same universe, calendar, execution and frictions throughout."
             + (f" <b>{_bs}</b> is also the benchmark." if _bs else ""))

        # The benchmark joins the charts unless it is one of the strategies.
        _plot = dict(everyone)
        if bench is not None and not any(bench is r for r in everyone.values()):
            _plot[bench.label] = bench
        _log = st.toggle("Log scale", value=True, key="cmp_log")
        st.plotly_chart(
            C.equity_curve(align_results(_plot), _log), use_container_width=True,
            key="cmp_equity",
            config={"displaylogo": False})
        st.plotly_chart(C.underwater({k: v.equity for k, v in _plot.items()}),
                        key="cmp_underwater",
                        use_container_width=True, config={"displaylogo": False})

        eyebrow("Full statistics")
        ctab = CMP.comparison_table(everyone, bench, rf_bt, ppy)
        st.dataframe(
            pd.DataFrame({c: [M.format_metric(k, ctab.loc[k, c]) for k in ctab.index]
                          for c in ctab.columns}, index=ctab.index
                         ).rename_axis("Metric").reset_index(),
            use_container_width=True, hide_index=True)

        eyebrow(f"{res.label} against each of the others")
        h2h = CMP.head_to_head(res.label, everyone, rf_bt, ppy)
        if not h2h.empty:
            _pct = ("Excess CAGR", "Tracking error", "Months ahead")
            h2h_f = h2h.copy().astype(object)
            for c in h2h_f.columns:
                h2h_f[c] = h2h[c].map(
                    lambda v, c=c: "n/a" if pd.isna(v) else (
                        f"{v*100:+.2f}%" if c == "Excess CAGR" else
                        f"{v*100:.1f}%" if c in _pct else f"{v:.2f}"))
            h2h_f = h2h_f.rename_axis("Versus").reset_index()
            st.dataframe(signed(h2h_f, ["Excess CAGR"]),
                         use_container_width=True, hide_index=True)
            note("<b>Excess CAGR</b> is the difference in annualized return "
                 "(positive: the first strategy is ahead). <b>Months ahead</b> "
                 "is the share of months it beat the other. Beta and the "
                 "information ratio are of the first strategy on the other.")

        eyebrow("Calendar years")
        cyt = CMP.calendar_year_table(everyone)
        cyt_f = cyt.map(lambda v: "n/a" if pd.isna(v) else f"{v*100:+.2f}%")
        cyt_f = cyt_f.reset_index()
        cyt_f["Year"] = cyt_f["Year"].astype(int).astype(str)
        st.dataframe(signed(cyt_f, [c for c in cyt_f.columns if c != "Year"]),
                     use_container_width=True, hide_index=True)

        eyebrow("How alike they are")
        st.plotly_chart(C.correlation_matrix(CMP.return_correlation(everyone),
                                             title="Correlation of returns"),
                        key="cmp_corr",
                        use_container_width=True, config={"displaylogo": False})

# --------------------------- SIGNALS -------------------------------------
with tabs[2]:
    _sk = run.get("strategy_key")
    _strat = REGISTRY.get(_sk) if run_mode == "builtin" else None
    _params = run.get("params", {})

    if _strat is None:
        note("Imported target weights carry no model, so there is no score "
             "to show. The weights themselves are in Positions.")
    else:
        try:
            _score = _strat.score(universe, _params, exog_used,
                                  run.get("cash_series"))
        except Exception as exc:
            _score = None
            st.markdown(f'<div class="flag">The score could not be computed: '
                        f'{exc}</div>', unsafe_allow_html=True)

        _tw = res.target_weights.reindex(columns=universe.columns)
        _held = res.weights.reindex(columns=universe.columns)
        _last = _held.index[-1]

        if _score is None:
            note(f"{_strat.label} does not rank on a single number: it "
                 f"allocates by rule rather than by score, so there is "
                 f"nothing to display beyond the target weights below.")
        else:
            eyebrow(f"Where each name stands as of {_last.date()}")
            _s_now = _score.loc[_last]
            _rank = _s_now.rank(ascending=False, method="min")
            cur_tbl = pd.DataFrame({
                "Instrument": universe.columns,
                "Score": [_s_now.get(c, np.nan) for c in universe.columns],
                "Rank": [_rank.get(c, np.nan) for c in universe.columns],
                "Target weight": [_tw.loc[_last].get(c, 0.0) for c in universe.columns],
                "Held": [_held.loc[_last].get(c, 0.0) for c in universe.columns],
            }).sort_values("Score", ascending=False, na_position="last")
            cur_tbl["Status"] = np.where(
                cur_tbl["Held"].abs() > 1e-9, "Held",
                np.where(cur_tbl["Target weight"].abs() > 1e-9,
                         "Ordered", "Not held"))
            disp = cur_tbl.copy()
            disp["Score"] = disp["Score"].map(
                lambda v: "n/a" if pd.isna(v) else f"{v:,.4f}")
            disp["Rank"] = disp["Rank"].map(
                lambda v: "n/a" if pd.isna(v) else f"{int(v)}")
            for c in ("Target weight", "Held"):
                disp[c] = disp[c].map(lambda v: f"{v*100:.2f}%")
            st.dataframe(signed(disp, ["Held", "Target weight"]),
                         use_container_width=True, hide_index=True)

            _gap = int((cur_tbl["Status"] == "Not held").sum())
            note("Score is what the model ranks on; it is not the whole "
                 "decision. Most models apply a filter as well (an "
                 "absolute threshold, a trend test, a screen), so a "
                 "high-scoring name can still be excluded. Read the score "
                 "for the ordering and the status for the outcome."
                 + (f" {_gap} of {len(cur_tbl)} names are currently out."
                    if _gap else ""))

            eyebrow("Score through time")
            _pick = st.multiselect(
                "Instruments", list(universe.columns),
                default=list(cur_tbl["Instrument"].head(5)), key="sig_pick")
            if _pick:
                _sub = _score[_pick].dropna(how="all")
                if not _sub.empty:
                    st.plotly_chart(
                        C.equity_curve(_sub, False, "Model score"),
                        use_container_width=True,
                        config={"displaylogo": False})

            eyebrow("Rank through time")
            _rk = _score.rank(axis=1, ascending=False, method="min")
            if _pick and not _rk.empty:
                st.plotly_chart(
                    C.equity_curve(_rk[_pick].dropna(how="all"), False,
                                   "Rank, 1 is the strongest"),
                    use_container_width=True, config={"displaylogo": False})
                note("A line that stays low is persistently favoured. Lines "
                     "that cross often mean the model is reshuffling, which "
                     "shows up as turnover.")

            eyebrow("Score distribution now")
            _fin = _s_now.dropna()
            if not _fin.empty:
                st.plotly_chart(
                    C.bar_series(_fin.sort_values(ascending=False).index,
                                 _fin.sort_values(ascending=False).values,
                                 "Current score by instrument"),
                    use_container_width=True, config={"displaylogo": False})

            eyebrow("Download")
            sg1, sg2 = st.columns(2)
            sg1.download_button("Score history (CSV)",
                                _score.to_csv().encode("utf-8"),
                                "scores.csv", "text/csv", key="dlscore")
            sg2.download_button("Current standing (CSV)",
                                cur_tbl.to_csv(index=False).encode("utf-8"),
                                "signal_now.csv", "text/csv", key="dlsignow")

        eyebrow("Target weights through time")
        st.plotly_chart(C.weights_area(_tw.clip(lower=0), None,
                                       "What the model asked for"),
                        use_container_width=True,
                        config={"displaylogo": False})
        note("Target weights are the signal the engine acts on, shifted by "
             "the execution lag. Positions shows what was actually held "
             "after drift and frictions.")


# --------------------------- POSITIONS ----------------------------------
with tabs[3]:
    if w_report is not None:
        eyebrow("Target weights file check")
        a, b, c, d = st.columns(4)
        with a:
            dial("Rebalance dates", f"{w_report.n_dates:,}")
        with b:
            dial("Weighted instruments", f"{w_report.n_instruments}")
        with c:
            dial("Average exposure", f"{w_report.mean_gross*100:,.1f}%",
                 f"max {w_report.max_gross*100:,.1f}%")
        with d:
            dial("Detected scale", w_report.scale.capitalize(),
                 "short positions" if w_report.has_shorts else "long only")
        for wmsg in w_report.warnings:
            st.markdown(f'<div class="flag">{wmsg}</div>', unsafe_allow_html=True)
        with st.expander("First rows retained, after calendaring onto trading days"):
            st.dataframe((w_report.preview * 100).round(2),
                         use_container_width=True)

    if sleeve_report is not None and not sleeve_report.rows.empty:
        eyebrow("Sleeves")
        _sr = sleeve_report.rows.copy()
        for _c in ("Budget", "Average weight", "Cash within sleeve"):
            _sr[_c] = _sr[_c].map(lambda v: f"{v*100:.1f}%")
        st.dataframe(_sr, use_container_width=True, hide_index=True)
        for _w in sleeve_report.warnings:
            st.markdown(f'<div class="flag">{_w}</div>', unsafe_allow_html=True)
        note("A sleeve holds at most its budget. Whatever its model leaves "
             "in cash stays inside that sleeve rather than being handed to "
             "another, so a defensive signal in one class cannot quietly "
             "become extra risk in another.")
        if sleeve_report.by_sleeve is not None and not sleeve_report.by_sleeve.empty:
            st.plotly_chart(
                C.weights_area(sleeve_report.by_sleeve,
                               (1.0 - sleeve_report.by_sleeve.sum(axis=1)).clip(lower=0),
                               "Weight held by sleeve"),
                use_container_width=True, config={"displaylogo": False})

    eyebrow("Composition over time")
    st.plotly_chart(C.weights_area(res.weights, res.cash_weight),
                    use_container_width=True, config={"displaylogo": False})

    c1, c2, c3 = st.columns(3)
    with c1:
        dial("Annual turnover", f"{stats.get('Annual Turnover', float('nan')):.2f}x",
             "sum of weight changes")
    with c2:
        dial("Average exposure",
             M.format_metric("Average Exposure", stats.get("Average Exposure", np.nan)),
             "share invested outside cash")
    with c3:
        drag = float(res.costs.sum())
        dial("Cumulative friction cost", f"{drag*100:,.2f}%",
             "each day's cost as % of value, summed", "neg")

    if res.fees is not None and float(res.fees.sum()) > 0:
        eyebrow("Management fee")
        _yrs = max(len(res.fees) / ppy, 1e-9)
        g1, g2, g3 = st.columns(3)
        with g1:
            dial("Cumulative fee", f"{float(res.fees.sum())*100:,.2f}%",
                 "of value, summed", "neg")
        with g2:
            dial("Average per year", f"{float(res.fees.sum())/_yrs*100:,.2f}%",
                 f"headline rate {rcfg.costs.management_fee_pa*100:.2f}%")
        with g3:
            dial("Charges", f"{int(res.fees.gt(0).sum()):,}", "monthly deductions")
        note("Accrued daily on the value, deducted at each month-end. The "
             "average per year can differ slightly from the headline rate: "
             "each deduction is measured against the value on the day it is "
             "taken, which is not the average value it accrued on, and a "
             "partial first or last year is annualized.")
        _cf = res.cash_flows
        if _cf is not None and not _cf.empty:
            _fl = _cf[_cf["Type"] == "Management fee"]
            if not _fl.empty:
                with st.expander(f"Every fee deduction ({len(_fl)}), in dollars",
                                 expanded=False):
                    _fd = _fl[["Date", "Amount", "Sessions accrued", "Average value",
                               "Annual rate", "Paid from cash", "Raised by selling",
                               "Trading costs", "Cash after"]].copy()
                    _fd["Date"] = pd.to_datetime(_fd["Date"]).dt.date
                    _fd["Amount"] = -_fd["Amount"]
                    _fd = _fd.rename(columns={"Amount": "Fee"})
                    for c in ("Fee", "Average value", "Paid from cash",
                              "Raised by selling", "Trading costs", "Cash after"):
                        _fd[c] = _fd[c].map(lambda v: f"${v:,.2f}")
                    _fd["Annual rate"] = _fd["Annual rate"].map(lambda v: f"{v*100:.2f}%")
                    st.dataframe(_fd, use_container_width=True, hide_index=True)
                    note("Each fee is the annual rate \u00f7 " f"{ppy}" " \u00d7 the "
                         "portfolio's value on every session since the previous "
                         "deduction: that is, rate \u00d7 average value \u00d7 "
                         "sessions \u00f7 " f"{ppy}" ". It is paid from cash first; "
                         "only a shortfall is raised by selling, and those sales "
                         "appear in the trade log as \u201cFee liquidation\u201d.")

    if res.dividend_income is not None and float(res.dividend_income.sum()) > 0:
        eyebrow("Dividends")
        di = res.dividend_income
        years = max(len(di) / ppy, 1e-9)
        d1, d2, d3 = st.columns(3)
        with d1:
            dial("Cumulative dividends", f"{float(di.sum())*100:,.2f}%",
                 "of portfolio value, summed", "pos")
        with d2:
            dial("Average per year", f"{float(di.sum())/years*100:,.2f}%",
                 "cash yield on the portfolio")
        with d3:
            dial("Payment days", f"{int((di > 0).sum()):,}",
                 "ex-dates with a credit")
        note("Dividends are credited as cash on their ex-date and stay "
             "uninvested until the next rebalance, which is what actually "
             "happens in an account. Prices are ex-dividend, so nothing is "
             "counted twice.")
        st.plotly_chart(
            C.rolling_metric((di * 100).cumsum(), "Cumulative dividends (%)",
                             title="Dividend income, cumulative"),
            use_container_width=True, config={"displaylogo": False})

    eyebrow("Average weight by instrument")
    avg = (res.weights.mean() * 100).sort_values(ascending=False)
    st.plotly_chart(C.bar_series(avg.index, avg.values,
                                 "Average weight over the period", "%"),
                    use_container_width=True, config={"displaylogo": False})

    eyebrow("Next rebalance")
    nx, nx_err = _next_rebalance_for(run)
    if nx is None:
        st.markdown(f'<div class="flag">The next trades could not be worked out: '
                    f'{nx_err}</div>', unsafe_allow_html=True)
    else:
        note(nx.headline())
        _today = pd.Timestamp.today().normalize()
        _due = pd.bdate_range(end=_today, periods=2)[0]
        if nx.as_of < _due:
            st.markdown(
                f'<div class="flag">The latest price in the data is '
                f'{nx.as_of.date()}, but today is {_today.date()}: the signal is '
                f'out of date. Run the backtest again to pull the latest prices '
                f'(downloaded prices are kept for an hour).</div>',
                unsafe_allow_html=True)
        n1, n2, n3, n4 = st.columns(4)
        with n1:
            dial("Trades", f"{nx.n_buys} buy / {nx.n_sells} sell",
                 "from the latest signal" if nx.has_trades
                 else "the book is already on target")
        with n2:
            dial("Trades on", f"{nx.exec_date:%a %b} {nx.exec_date.day}",
                 "at the open" if nx.at_open else "at the close")
        with n3:
            dial("Signal from", f"{nx.as_of:%a %b} {nx.as_of.day}",
                 "last close in the data")
        with n4:
            dial("Estimated cost",
                 f"{nx.cost / max(nx.portfolio_value, 1e-9) * 1e4:.1f} bps",
                 f"{nx.cost:,.0f} on the model portfolio")
        # A new run resets the account size to its own model value: a figure
        # typed for an earlier run would silently rescale this one's trades.
        if st.session_state.get("_nx_acct_stamp") != run["stamp"]:
            st.session_state["_nx_acct_stamp"] = run["stamp"]
            st.session_state["nx_acct"] = float(round(nx.portfolio_value, 0))
        _acct = st.number_input(
            "Size the trades for an account of ($)", min_value=0.0,
            step=1000.0, key="nx_acct",
            help="Defaults to the model portfolio's value at the last close. "
                 "Units and amounts scale in proportion; weights do not change."
                 + (" Scaled units are rounded to whole shares, buys down so "
                    "they stay affordable." if nx.whole_shares else ""))
        _f = _acct / nx.portfolio_value if nx.portfolio_value > 0 else 0.0
        _t = nx.table.copy()
        _rescaled = abs(_f - 1.0) > 1e-6
        if _rescaled:
            _tr = _t["Units to trade"] * _f
            _now = _t["Units now"] * _f
            if nx.whole_shares:
                # Whole shares stay whole: a buy rounds down so it can be
                # paid for, a sell to the nearest share.
                _tr = pd.Series(np.where(_tr > 0, np.floor(_tr + 1e-9),
                                         np.round(_tr)), index=_t.index
                                ).where(_t["Units to trade"].notna())
                _now = _now.round()
                _moved = _t["Action"].ne("") & _tr.notna()
                _t.loc[_moved & (_tr == 0), "Action"] = "Hold"
                _px = _t["Price"]
                _t["Amount"] = np.where(_px.notna() & _tr.notna(), _tr * _px,
                                        _t["Amount"] * _f)
            else:
                _t["Amount"] = _t["Amount"] * _f
            _t["Units to trade"] = _tr
            _t["Units now"] = _now
        def _pc(v):                      # no "-0.00%": a rounding dust of zero is zero
            return f"{(0.0 if abs(v) < 5e-7 else v) * 100:.2f}%"

        # Units and Amount read as numbers to the grid, which turns any text
        # in them (an em dash) into "None": an unchanged row shows 0.
        def _mv(v, fmt):
            return "0" if (pd.isna(v) or abs(v) < 0.005) else fmt(v)

        _disp = pd.DataFrame({
            "Instrument": _t["Instrument"], "Action": _t["Action"],
            "Now": _t["Weight now"].map(_pc),
            "Target": _t["Target weight"].map(_pc),
            "After": _t["Weight after"].map(_pc),
            "Change": _t["Change"].map(
                lambda v: "—" if abs(v) < 5e-5 else f"{v*100:+.2f} pts"),
            "Units": _t["Units to trade"].map(
                lambda v: _mv(v, lambda x: f"{x:+,.0f}"
                              if (abs(x) >= 10 or nx.whole_shares)
                              else f"{x:+,.2f}")),
            "Price": _t["Price"].map(lambda v: "" if pd.isna(v) else f"{v:,.2f}"),
            "Amount ($)": _t["Amount"].map(
                lambda v: "0" if (pd.isna(v) or abs(v) < 0.5) else f"{v:+,.0f}"),
        })
        st.dataframe(signed(_disp, ["Change", "Units", "Amount ($)"]),
                     use_container_width=True, hide_index=True)
        st.download_button("Download next trades (CSV)",
                           _t.to_csv(index=False).encode("utf-8"),
                           "next_trades.csv", "text/csv", key="dlnexttrades")
        _bits = [
            "Sized on the last close, because the price at the next "
            f"{'open' if nx.at_open else 'close'} is not known yet: units and "
            "amounts move a little with it. The trades follow the same rules as "
            "the backtest's own (minimum trade size, whole units, costs, "
            "execution lag), and assume the account holds what the model "
            "holds.",
            "Dates assume the market is open on each weekday; a holiday moves a "
            "trade to the next session."]
        if rcfg.data.adjusted:
            _bits.append("Prices are dividend-adjusted, so units and prices are "
                         "approximate; weights are exact.")
        _bits += nx.notes
        note(" ".join(_bits))

        eyebrow("Trades for your account")
        st.caption("Enter what you hold now and your cash. The list below is the set "
                   "of trades that leaves your account as close as possible to the "
                   "target above, after costs. Paste a column of units straight from "
                   "a spreadsheet if that is quicker.")
        _units = st.session_state.setdefault("_my_units", {})
        _order = sorted(nx.prices.index, key=lambda a: (-abs(float(nx.target[a])), str(a)))
        _hb = st.session_state.get("_hold_base")
        if _hb is None or _hb[0] != run["stamp"]:
            _hb = (run["stamp"], pd.DataFrame({
                "Instrument": _order,
                "Target": [f"{float(nx.target[a]) * 100:.2f}%" for a in _order],
                "Units held": [float(_units.get(a, 0.0)) for a in _order]}))
            st.session_state["_hold_base"] = _hb
        ha, hb = st.columns([3, 2])
        with ha:
            _ed = st.data_editor(
                _hb[1], key=f"nx_hold_{run['stamp']}", hide_index=True,
                use_container_width=True, disabled=["Instrument", "Target"],
                height=min(420, 38 + 35 * len(_order)),
                column_config={"Units held": st.column_config.NumberColumn(
                    "Units held", step=1.0,
                    help="Number of shares or units in your account now.")})
        with hb:
            _cash = st.number_input(
                "Cash in the account", value=float(st.session_state.get("_my_cash", 0.0)),
                step=100.0, key="nx_cash",
                help="In the same currency as the prices above.")
            _whole = st.checkbox("Whole units only", value=True, key="nx_whole",
                                 help="Round each position to whole shares and spend "
                                      "the leftover cash where it helps most.")
        st.session_state["_my_cash"] = float(_cash)
        _units.update({a: float(u) for a, u in zip(_ed["Instrument"], _ed["Units held"])
                       if pd.notna(u)})
        _held = pd.Series({a: float(u) for a, u in zip(_ed["Instrument"], _ed["Units held"])
                           if pd.notna(u)})
        if float((_held * nx.prices.reindex(_held.index)).sum(skipna=True)) + _cash <= 0:
            st.markdown('<div class="flag">Enter the units you hold, or your cash, '
                        'to see the trades.</div>', unsafe_allow_html=True)
        else:
            try:
                fit = NR.fit_to_holdings(nx.target, nx.prices, _held, _cash,
                                         nx.cost_rate, _whole, nx.min_trade_weight)
            except Exception as exc:
                fit = None
                st.markdown(f'<div class="flag">The trades could not be worked out: '
                            f'{exc}</div>', unsafe_allow_html=True)
            if fit is not None:
                m1, m2, m3, m4 = st.columns(4)
                with m1:
                    dial("Trades", f"{fit.n_buys} buy / {fit.n_sells} sell",
                         "to place" if fit.has_trades else "nothing to do")
                with m2:
                    dial("Account value", f"{fit.value_before:,.0f}",
                         "holdings at the last close plus cash")
                with m3:
                    dial("Away from target",
                         f"{fit.distance_before * 100:.1f}% → {fit.distance_after * 100:.1f}%",
                         "share of the account out of place")
                with m4:
                    dial("Cash left", f"{fit.cash_after:,.0f}",
                         f"after {fit.cost:,.0f} of estimated costs")
                _m = fit.table
                _md = pd.DataFrame({
                    "Instrument": _m["Instrument"], "Action": _m["Action"],
                    "Held": _m["Units held"].map(
                        lambda v: "" if pd.isna(v) else "0" if v == 0
                        else f"{v:,.0f}" if abs(v) >= 10 else f"{v:,.2f}"),
                    "Units": _m["Units to trade"].map(
                        lambda v: _mv(v, lambda x: f"{x:+,.0f}" if abs(x) >= 10
                                      else f"{x:+,.2f}")),
                    "Units after": _m["Units after"].map(
                        lambda v: "" if pd.isna(v) else "0" if v == 0
                        else f"{v:,.0f}" if abs(v) >= 10 else f"{v:,.2f}"),
                    "Price": _m["Price"].map(lambda v: "" if pd.isna(v) else f"{v:,.2f}"),
                    "Amount ($)": _m["Amount"].map(
                        lambda v: "—" if abs(v) < 0.5 else f"{v:+,.0f}"),
                    "Now": _m["Weight now"].map(_pc),
                    "Target": _m["Target weight"].map(_pc),
                    "After": _m["Weight after"].map(_pc),
                })
                st.dataframe(signed(_md, ["Units", "Amount ($)"]),
                             use_container_width=True, hide_index=True)
                st.download_button("Download my trades (CSV)",
                                   _m.to_csv(index=False).encode("utf-8"),
                                   "my_trades.csv", "text/csv", key="dlmytrades")
                _mb = ["The trades minimise the total gap between each position and its "
                       "target value, after commission and slippage, and never spend "
                       "cash you do not have. Trades smaller than the backtest's "
                       "minimum trade size are skipped. Prices are the last close; the "
                       "fills will differ a little."]
                _mb += fit.notes
                note(" ".join(_mb))

    eyebrow("Current position as of the last date")
    last = res.weights.iloc[-1]
    cur = pd.DataFrame({
        "Instrument": last.index,
        "Weight": [f"{v*100:.2f}%" for v in last.values],
        "Value ($)": [f"{v * res.equity.iloc[-1]:,.0f}" for v in last.values],
    })
    cur.loc[len(cur)] = ["Cash", f"{res.cash_weight.iloc[-1]*100:.2f}%",
                         f"{res.cash_weight.iloc[-1] * res.equity.iloc[-1]:,.0f}"]
    st.dataframe(cur, use_container_width=True, hide_index=True)
    st.download_button("Download current holdings (CSV)",
                       cur.to_csv(index=False).encode("utf-8"),
                       "current_holdings.csv", "text/csv", key="dlholdings")

    _cf = res.cash_flows
    if _cf is not None and not _cf.empty:
        _dv = _cf[_cf["Type"] == "Dividend"]
        _rv = _cf[_cf["Type"] == "Cash reinvestment"]
        if not _rv.empty:
            eyebrow("Cash reinvestment")
            r1, r2, r3 = st.columns(3)
            with r1:
                dial("Reinvestments", f"{len(_rv):,}", "between rebalances")
            with r2:
                dial("Amount reinvested", f"${-_rv['Amount'].sum():,.0f}")
            with r3:
                dial("Average cash held", f"{res.cash_weight.mean()*100:.2f}%",
                     f"buffer {rcfg.engine.cash_buffer*100:.2f}%")
        with st.expander("Cash-flow ledger: every fee, dividend and "
                         "reinvestment, in dollars", expanded=False):
            _led = _cf.copy()
            _led["Date"] = pd.to_datetime(_led["Date"]).dt.date
            _led = _led.dropna(axis=1, how="all")
            st.dataframe(_led, use_container_width=True, hide_index=True, height=360)
            st.download_button("Download cash-flow ledger (CSV)",
                               _cf.to_csv(index=False).encode("utf-8"),
                               "cash_flows.csv", "text/csv", key="dlcashflows")

    _fxb = run.get("fx")
    if _fxb is not None and res.foreign_cash is not None:
        eyebrow(f"Currency ({_fxb.base} base)")
        _prev = res.equity.shift(1).fillna(float(rcfg.engine.initial_capital))
        _fx_paid = float((res.fx_costs * _prev).sum())
        _yrs = max(len(res.equity) / ppy, 1e-9)
        _cur = {}
        for _a in res.weights.columns:
            _c = _fxb.currency_of(_a)
            _cur[_c] = _cur.get(_c, 0) + res.weights[_a]
        _cur = pd.DataFrame(_cur)
        for _c in res.foreign_cash.columns:
            _cur[_c] = _cur.get(_c, 0) + res.foreign_cash[_c] / res.equity
        _held_cash = (res.cash_weight - (res.foreign_cash.sum(axis=1) / res.equity))
        f1, f2, f3, f4 = st.columns(4)
        with f1:
            dial("Exchange spread paid", f"{_fxb.base} {_fx_paid:,.0f}",
                 f"{_fx_paid / max(res.equity.mean(), 1e-9) / _yrs * 1e4:.1f} bps a year")
        with f2:
            dial("Share of all costs",
                 f"{(res.fx_costs.sum() / max(res.costs.sum(), 1e-12)) * 100:.0f}%"
                 if res.costs.sum() > 0 else "n/a", "the rest is commission and slippage")
        with f3:
            dial("Foreign cash held", f"{(res.foreign_cash.sum(axis=1) / res.equity).mean() * 100:.2f}%",
                 "average share of the portfolio")
        with f4:
            _nconv = 0 if res.cash_flows is None else int(
                (res.cash_flows["Type"] == "FX conversion").sum())
            dial("Conversions", f"{_nconv:,}", "movements between currencies")
        _tbl = pd.DataFrame({"Average": _cur.mean(), "Latest": _cur.iloc[-1],
                             "Highest": _cur.max()}).mul(100).round(2)
        _tbl.index.name = "Currency exposure (% of portfolio)"
        _tbl["Average"] = _tbl["Average"].map(lambda v: f"{v:.2f}%")
        _tbl["Latest"] = _tbl["Latest"].map(lambda v: f"{v:.2f}%")
        _tbl["Highest"] = _tbl["Highest"].map(lambda v: f"{v:.2f}%")
        st.dataframe(_tbl.reset_index(), use_container_width=True, hide_index=True)
        note("Prices and dividends of foreign instruments are converted at each "
             "day's exchange rate, so their returns include the currency move. "
             "The account holds a cash balance per currency; the spread is "
             "paid only on the net amount converted at each settlement. "
             "Exposure is by the currency an instrument is quoted in, so a "
             "Canadian-listed ETF holding US stocks counts as the base "
             "currency. Trades at the close convert at that day's close rate. "
             "Trades at the open convert at the previous close's rate, the "
             "only one known when the order is placed; the rest of the day "
             "then earns the move to the close.")

    eyebrow("Trade log")
    if res.trades.empty:
        note("No trades were generated.")
    else:
        t = res.trades.copy()
        for c in ("Shares Before", "Shares After"):
            if c in t: t[c] = t[c].map(lambda v: f"{v:,.4f}".rstrip("0").rstrip("."))
        if "Change" in t:
            t["Change"] = t["Change"].map(lambda v: f"{v:+,.4f}".rstrip("0").rstrip("."))
        for c in ("Price", "Notional", "Local Price"):
            if c in t: t[c] = t[c].map(lambda v: f"{v:,.2f}")
        if "FX Rate" in t:
            t["FX Rate"] = t["FX Rate"].map(lambda v: f"{v:.4f}")
        if "Effective Cost (bps)" in t:
            t["Effective Cost (bps)"] = t["Effective Cost (bps)"].map(
                lambda v: f"{v:.1f}" if pd.notna(v) else "n/a")
        n_liq = int((res.trades.get("Reason", pd.Series(dtype=str))
                    == "Fee liquidation").sum())
        st.dataframe(t.tail(400), use_container_width=True, hide_index=True, height=380)
        note("Every fill records the units traded, the price they filled "
             "at, and the realized commission-plus-slippage rate that "
             "traded size incurred, so the execution and cost assumptions "
             "can both be checked rather than taken on trust. With "
             "execution set to the open, these prices are that session's "
             "opens. In a multi-currency run Price is in the base currency, "
             "and Local Price and FX Rate show what it was converted from.")
        if n_liq:
            st.markdown(
                f'<div class="flag">{n_liq} of these are pro-rata sales to '
                f'raise the management fee, tagged \u201cFee liquidation\u201d '
                f'rather than \u201cRebalance\u201d: the model did not '
                f'choose to sell these; the fee did.</div>',
                unsafe_allow_html=True)
        st.download_button("Download full trade log (CSV)",
                           res.trades.to_csv(index=False).encode("utf-8"),
                           "trades.csv", "text/csv")

# --------------------------- ATTRIBUTION -------------------------------
with tabs[4]:
    if res.contributions is None:
        note("Run the backtest again to see return contribution: this "
             "result was produced before the engine recorded it.")
    else:
        note("Where the return came from. Each instrument's contribution is "
             "its price move plus dividends on the units actually held, day "
             "by day; cash interest and borrowing, trading costs and the "
             "management fee are shown as their own lines. Days are linked "
             "in currency, so the contributions add up to the portfolio's "
             "return exactly, for the whole backtest and for every period.")
        # `_ares` is what the tables below read: the run itself, or the same
        # run with a fund's line split into its constituents. Its total, and
        # every period's, are identical.
        _ares, _look = res, run.get("lookthrough")
        _lfunds = [f for f in (_look.funds if _look else []) if f in res.weights.columns
                   and (res.weights[f].abs() > 1e-9).any()]
        _through = False
        if _lfunds:
            _fn = ", ".join(_lfunds)
            _through = st.radio(
                f"{_fn} shown as", ["One line", "Look-through"], horizontal=True, key="attr_look",
                help="Look-through splits the fund's contribution over its month-end holdings and adds "
                     "each stock's part to what the portfolio holds of it directly. The backtest does "
                     "not change.") == "Look-through"
            if _through:
                try:
                    _ares = LT.look_through(res, _look, _lfunds)
                except Exception as _exc:
                    st.warning(f"Look-through not available: {_exc}")
                    _through = False
        _assets = list(_ares.weights.columns)
        a1, a2 = st.columns([1.2, 1])
        _sectors = {a: v for a, v in (run.get("sectors") or {}).items()
                    if a in _assets}
        if _through:
            _sectors = {**{a: v for a, v in _look.sectors().items() if a in _assets}, **_sectors,
                        **{LT.rest_label(f): LT.rest_label(f) for f in _lfunds}}
        _views = ["Security", "Asset class"] + (["Sector"] if _sectors else [])
        _view = a1.radio("Group by", _views, horizontal=True, key="attr_view")
        _period = a2.selectbox("Period table by", ["Year", "Quarter", "Month"],
                               key="attr_period")

        _groups: Optional[Dict[str, str]] = None
        if _view == "Asset class":
            _cls0 = dict(run.get("classes") or {})
            _unc = [a for a in _assets if _cls0.get(a, "Unclassified") == "Unclassified"]
            with st.expander("Asset class of each instrument", expanded=bool(_unc)):
                if _unc:
                    note(f"{len(_unc)} instrument(s) have no asset class yet. "
                         f"Assign them here; this only changes the grouping "
                         f"below, not the backtest.")
                _ed = st.data_editor(
                    pd.DataFrame({"Instrument": _assets,
                                  "Name": [N.label(a) for a in _assets],
                                  "Asset class": [_cls0.get(a, "Unclassified")
                                                  for a in _assets]}),
                    column_config={"Asset class": st.column_config.SelectboxColumn(
                        options=ALLOC.DEFAULT_CLASSES + ["Unclassified"], required=True)},
                    disabled=["Instrument", "Name"], hide_index=True,
                    use_container_width=True, key="attr_cls_editor")
            _groups = dict(zip(_ed["Instrument"], _ed["Asset class"]))
        elif _view == "Sector":
            _groups = {a: _sectors.get(a, "Unclassified") for a in _assets}
            _nun = sum(1 for a in _assets if a not in _sectors)
            note(f"Grouped by the sector in the VQC export"
                 + (f"; {_nun} instrument(s) have none and sit under "
                    f"“Unclassified”." if _nun else "."))
        elif len(_assets) > 12:
            # Thirty lines on one chart is unreadable: the ten largest
            # contributors by size keep their own line, the rest are pooled.
            _tot = ATTR.cumulative(_ares).iloc[-1][_assets].abs()
            _top = set(_tot.sort_values(ascending=False).index[:10])
            _groups = {a: (a if a in _top else "Other holdings") for a in _assets}
            note(f"The ten largest contributors are shown individually; the "
                 f"other {len(_assets) - 10} are pooled as “Other holdings”.")

        _summ = ATTR.summary(_ares, _groups, ppy)
        _total = ATTR.total_return(res)
        _check = float(_summ["Contribution"].sum())
        k1, k2, k3 = st.columns(3)
        with k1:
            dial("Total return", f"{_total * 100:+.2f}%",
                 f"contributions add up to {_check * 100:+.2f}%",
                 "pos" if _total > 0 else "neg")
        _inst = _summ[~_summ["Name"].isin(ATTR.NON_ASSET_LINES + [LT.rest_label(f) for f in _lfunds])]
        if len(_inst) >= 2:
            _best = _inst.loc[_inst["Contribution"].idxmax()]
            _worst = _inst.loc[_inst["Contribution"].idxmin()]
            _nm = lambda a: a
            with k2:
                dial("Largest contributor", str(_nm(_best["Name"])),
                     f"{_best['Contribution'] * 100:+.2f}%",
                     "pos" if _best["Contribution"] > 0 else "neg")
            with k3:
                _neg = _worst["Contribution"] < 0
                dial("Largest detractor" if _neg else "Smallest contributor",
                     str(_nm(_worst["Name"])),
                     f"{_worst['Contribution'] * 100:+.2f}%", "neg" if _neg else "")

        eyebrow("Cumulative contribution")
        _cum = ATTR.cumulative(_ares, _groups)
        _cum = _cum.loc[:, (_cum.abs() > 1e-12).any()]
        _cum_plot = _cum.copy()
        _cum_plot["Portfolio"] = _cum.sum(axis=1)
        if _view == "Security":
            _cum_plot = _cum_plot.rename(columns={a: N.label(a) for a in _assets
                                                  if a in _cum_plot.columns})
        st.plotly_chart(C.multi_line(_cum_plot * 100,
                                     "Running contribution, % of starting capital",
                                     "%", ref=0.0),
                        use_container_width=True, config={"displaylogo": False})
        note("Each line is what that holding has added to the portfolio since "
             "the start, in percent of starting capital. The lines add up to "
             "the Portfolio line on every date.")

        eyebrow("Contribution and risk")
        _disp = _summ.copy()
        _disp = _disp.loc[_disp["Contribution"].abs().sort_values(ascending=False).index]
        _short = _disp["Name"].tolist()          # tickers: short enough for an axis
        if _view == "Security":
            _disp["Name"] = _disp["Name"].map(lambda a: N.label(a) if a in _assets else a)
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(C.bar_series(_short, (_disp["Contribution"] * 100).tolist(),
                                         "Contribution to total return", "%"),
                            use_container_width=True, config={"displaylogo": False})
        with c2:
            _rk_mask = _disp["Share of risk"].notna().tolist()
            _rk = _disp[_disp["Share of risk"].notna()]
            st.plotly_chart(C.bar_series([n for n, k in zip(_short, _rk_mask) if k],
                                         (_rk["Share of risk"] * 100).tolist(),
                                         "Share of portfolio risk", "%"),
                            use_container_width=True, config={"displaylogo": False})
        _fmt = _disp.copy()
        for c_ in ["Average weight", "Time held"]:
            _fmt[c_] = _fmt[c_].map(lambda v: "n/a" if pd.isna(v) else f"{v * 100:.1f}%")
        for c_ in ["Contribution", "Share of result", "Share of risk"]:
            _fmt[c_] = _fmt[c_].map(lambda v: "n/a" if pd.isna(v) else f"{v * 100:+.2f}%")
        st.dataframe(signed(_fmt, ["Contribution", "Share of result"]),
                     use_container_width=True, hide_index=True)
        note("Contribution is in percent of starting capital. Share of result "
             "divides it by the total return, so it can exceed 100% when "
             "other lines detracted. Share of risk is each line's share of "
             "the variance of daily returns; the shares add up to 100%, and "
             "a negative share means the holding reduced the portfolio's "
             "volatility. Weights are end-of-day averages over the whole "
             "backtest, including days at zero.")

        eyebrow(f"Contribution by {_period.lower()}")
        _bp = ATTR.by_period(_ares, _period, _groups)
        _bp = _bp.loc[:, [(c == "Total") or bool((_bp[c].abs() > 1e-12).any())
                          for c in _bp.columns]]
        if _view == "Security":
            _bp = _bp.rename(columns={a: N.label(a) for a in _assets if a in _bp.columns})
        _lbl = {"Year": lambda d: str(d.year),
                "Quarter": lambda d: f"{d.year} Q{d.quarter}",
                "Month": lambda d: d.strftime("%Y-%m")}[_period]
        _bpd = _bp.copy()
        _bpd.index = [_lbl(d) for d in _bpd.index]
        _bpd = _bpd.iloc[::-1].reset_index().rename(columns={"index": _period})
        st.dataframe(heat(_bpd, [c for c in _bpd.columns if c != _period]),
                     use_container_width=True, hide_index=True,
                     height=min(560, 38 + 35 * len(_bpd)))
        note(f"Each row adds up to that {_period.lower()}’s return (Total), "
             f"measured from the portfolio's value at the start of the "
             f"{_period.lower()}. The first and last periods may be partial.")

        _dl = ATTR.group_columns(_ares.contributions, _groups)
        _dl["Portfolio return"] = res.returns
        d1, d2 = st.columns(2)
        d1.download_button("Daily contributions (CSV)", _dl.to_csv().encode("utf-8"),
                           "daily_contributions.csv", "text/csv", key="attr_dl1")
        d2.download_button(f"Contribution by {_period.lower()} (CSV)",
                           _bpd.to_csv(index=False).encode("utf-8"),
                           f"contribution_by_{_period.lower()}.csv", "text/csv",
                           key="attr_dl2")

        # ---- Inside the fund ----------------------------------------------
        if _through:
            for _f in _lfunds:
                eyebrow(f"Inside {_f}")
                _fc = LT.decompose(res, _look, _f)
                _fp = _fc.mul(ATTR._pnl(res)[_f].div(res.contributions[_f].where(
                    res.contributions[_f] != 0)).fillna(0.0), axis=0)
                _rest = LT.rest_label(_f)
                _fs = _look.sectors()
                _bysec = _fp.T.groupby({c: _fs.get(c, _rest) for c in _fp.columns}).sum().T
                _tot_f = float(ATTR._pnl(res)[_f].sum())
                _stk = _fp.drop(columns=_rest).sum()
                h1, h2, h3 = st.columns(3)
                with h1:
                    dial(f"{_f} contribution", f"{_tot_f * 100:+.2f}%",
                         f"{(_tot_f - float(_fp[_rest].sum())) * 100:+.2f}% from its stocks",
                         "pos" if _tot_f > 0 else "neg")
                if len(_stk):
                    with h2:
                        dial("Largest contributor inside", str(_stk.idxmax()),
                             f"{_stk.max() * 100:+.2f}%", "pos" if _stk.max() > 0 else "neg")
                with h3:
                    dial("Not explained by holdings", f"{float(_fp[_rest].sum()) * 100:+.2f}%",
                         "fees, cash and timing", "")
                _so = _bysec.sum().sort_values(ascending=False)
                st.plotly_chart(C.bar_series(_so.index.tolist(), (_so * 100).tolist(),
                                             f"{_f} contribution by sector", "%"),
                                use_container_width=True, config={"displaylogo": False})
                _fr = (universe[_f].add(run["dividends"][_f].reindex(universe.index).fillna(0.0))
                       if run.get("dividends") is not None and _f in run["dividends"] else
                       universe[_f]) / universe[_f].shift(1) - 1.0
                _ck = LT.fund_check(_look, _f, _fr.reindex(res.equity.index))
                note(f"Check on the holdings: over {_ck['months']} months, the constituents' returns "
                     f"track {_f}'s own with a correlation of {_ck['correlation']:.4f}, an average gap of "
                     f"{_ck['gap_pa'] * 100:+.2f}% a year and a tracking error of "
                     f"{_ck['te_pa'] * 100:.2f}% a year (worst month {_ck['worst'] * 100:.2f}%).")
            eyebrow("Held directly and through the fund" + ("s" if len(_lfunds) > 1 else ""))
            _st = LT.split_table(res, _ares, _look, _lfunds, _sectors)
            _st = _st.loc[_st["Total"].abs().sort_values(ascending=False).index]
            _std = _st.copy()
            _std["Average weight"] = _std["Average weight"].map(lambda v: f"{v * 100:.2f}%")
            for c_ in ["Direct", "Through the fund", "Total"]:
                _std[c_] = _std[c_].map(lambda v: f"{v * 100:+.2f}%")
            st.dataframe(signed(_std, ["Direct", "Through the fund", "Total"]),
                         use_container_width=True, hide_index=True)
            st.download_button("Look-through by name (CSV)", _st.to_csv(index=False).encode("utf-8"),
                               "lookthrough_by_name.csv", "text/csv", key="attr_dl3")
            note("Contributions in percent of starting capital. The fund's weights are its month-end "
                 "holdings, drifted daily until the next month-end. What they do not explain (the "
                 "fund's fee, its cash, trades between month-ends, and days the portfolio traded the "
                 "fund) stays on its own line.")

        # ---- Benchmark-relative (Brinson-Fachler) attribution -------------
        eyebrow("Benchmark-relative attribution (Brinson-Fachler)")
        note("Explains the excess return over a policy benchmark through the "
             "two decisions of an allocator: how much to hold in each asset "
             "class (allocation) and which holdings to use within it "
             "(selection, interaction included). Costs and fees are shown on "
             "their own line. Set the benchmark weight and a return proxy for "
             "every category; a category you hold must have a proxy that "
             "matches how the decision is made, never an implicit 0%. By "
             "default the proxy is the equal-weight average of the class.")
        _assets = list(res.weights.columns)      # the fund as one line again: it is what was allocated
        _cls_all = (dict(_groups) if (_view == "Asset class" and _groups and not _through) else
                    {a: ((run.get("classes") or {}).get(a) or "Unclassified")
                     for a in _assets})
        _w_cls = res.weights.T.groupby({a: _cls_all.get(a, "Unclassified")
                                        for a in res.weights.columns}, sort=False).sum().T
        _avg = _w_cls.mean()
        _bcats = sorted(set(_cls_all.values())) + [ATTR.CASH_CLASS]
        if len(_bcats) <= 2:
            note("Every holding is in one asset class, so allocation can only "
                 "show the shift between that class and cash. Choose "
                 "<b>Group by: Asset class</b> above and assign each "
                 "instrument its class to see allocation across classes.")
        _dflt = [max(0.0, float(_avg.get(c, 0.0))) for c in _bcats[:-1]]
        _dflt.append(max(0.0, 1.0 - sum(_dflt)))
        _dtot = sum(_dflt) or 1.0
        _bdf = pd.DataFrame({
            "Category": _bcats,
            "Benchmark weight (%)": [round(100 * v / _dtot, 1) for v in _dflt],
            "Return proxy": [ATTR.EQUAL_WEIGHT] * (len(_bcats) - 1) + ["Cash rate"]})
        _bk = "bench_attr_" + str(abs(hash(tuple(_bcats))))
        _bed = st.data_editor(
            _bdf, hide_index=True, use_container_width=True, key=_bk,
            column_config={
                "Return proxy": st.column_config.SelectboxColumn(
                    options=[ATTR.EQUAL_WEIGHT] + _assets + ["Cash rate"], required=True),
                "Benchmark weight (%)": st.column_config.NumberColumn(
                    min_value=-100.0, max_value=300.0, step=0.5),
            }, disabled=["Category"])
        b1, b2 = st.columns(2)
        _bper = b1.selectbox("Attribution period", ["Month", "Quarter"], key="battr_period")
        _blink = b2.selectbox("Multi-period linking",
                              ["Frongello", "Carino", "Menchero", "GRAP"], key="battr_link")
        _bw = {r["Category"]: float(r["Benchmark weight (%)"]) / 100.0
               for _, r in _bed.iterrows()}
        _prox = {r["Category"]: r["Return proxy"] for _, r in _bed.iterrows()
                 if r["Category"] != ATTR.CASH_CLASS}
        battr_cfg = dict(classes=_cls_all, bench_weights=_bw, proxies=_prox,
                         period=_bper, linking=_blink.lower())
        try:
            _ba = ATTR.benchmark_relative(res, _cls_all, _bw, universe.pct_change(),
                                          rf_bt, _prox, _bper, _blink.lower())
        except ValueError as _e:
            st.warning(str(_e))
        else:
            _lk = _ba["linked"]
            bk1, bk2, bk3 = st.columns(3)
            with bk1:
                dial("Portfolio", f"{_ba['R'] * 100:+.2f}%", "linked, net of costs")
            with bk2:
                dial("Benchmark", f"{_ba['B'] * 100:+.2f}%", "weights x proxies")
            with bk3:
                dial("Excess (arithmetic)", f"{_ba['excess'] * 100:+.2f}%",
                     f"reconciliation error {_ba['reconciliation_error'] * 100:+.4f}%",
                     "pos" if _ba["excess"] > 0 else "neg")
            _show = _lk.copy()
            for _c in ("Avg portfolio weight", "Benchmark weight", "Allocation",
                       "Selection", "Total effect"):
                _show[_c] = [("" if pd.isna(v) else
                              (f"{v * 100:.1f}%" if "weight" in _c else f"{v * 100:+.2f}%"))
                             for v in _show[_c]]
            _show = _show.reset_index().rename(columns={"index": "Category"})
            st.dataframe(signed(_show, ["Allocation", "Selection", "Total effect"]),
                         use_container_width=True, hide_index=True)
            if abs(_ba["reconciliation_error"]) > 1e-6:
                st.error("The effects do not reconcile to the excess return. "
                         "This is an error to investigate, not a rounding difference.")
            st.caption(_ba["methodology"])
            st.download_button("Period attribution (CSV)",
                               _ba["periods"].to_csv().encode("utf-8"),
                               "benchmark_attribution_periods.csv", "text/csv",
                               key="battr_dl")


# --------------------------- TAX ------------------------------------------
with tabs[5]:
    note("Tax friendliness for a Canadian non-registered account, where "
         "the fiscal year is the calendar year. Realized capital gains use "
         "the Adjusted Cost Base method Canadian tax law requires, not "
         "FIFO -- the average cost of everything held, recomputed after "
         "every trade. Capital gains and dividend income are taxed "
         "differently and are broken out separately below. This has no "
         "effect on the backtest itself: it is analysis of the trade log "
         "and dividend stream the run already produced.")

    tax_rep = None
    bench_tax_rep = None
    if run.get("dividends") is None or res.shares is None:
        note("No dividend or share data available for this run.")
    else:
        with st.expander("Tax settings", expanded=True):
            tc1, tc2, tc3 = st.columns(3)
            tax_marginal = tc1.number_input(
                "Marginal tax rate (%)", 0.0, 75.0, 40.0, 1.0, key="tax_marginal",
                help="Your own combined federal + provincial marginal rate "
                     "on ordinary income. This varies enormously by income "
                     "and province -- there is no sensible universal "
                     "default, so 40% is a placeholder to replace with your "
                     "own number.") / 100.0
            tax_inclusion = tc2.number_input(
                "Capital gains inclusion rate (%)", 0.0, 100.0, 50.0, 1.0,
                key="tax_inclusion",
                help="The share of a capital gain that is taxable. 50% as "
                     "of this writing for every individual, with no "
                     "threshold -- a 2024 proposal to raise it to 66.67% "
                     "on gains above $250,000/year was deferred and then "
                     "cancelled in March 2025. Exposed as a parameter "
                     "because tax law can change again.") / 100.0
            us_recoverable = tc3.checkbox(
                "US withholding fully recoverable via foreign tax credit",
                value=True, key="tax_uswh",
                help="On, the 15% US withholding on US-listed dividends is "
                     "assumed offset by the Canadian foreign tax credit -- "
                     "true for most taxpayers in a taxable account. Off "
                     "adds it back as a permanent cost.")

            tc4, tc5 = st.columns(2)
            _elig_override = tc4.number_input(
                "Eligible dividend rate override (%, optional)", 0.0, 75.0, 0.0, 1.0,
                key="tax_elig_override",
                help="Leave at 0 to derive this from the marginal rate "
                     "above using the federal gross-up (38%) and federal "
                     "dividend tax credit (15.02%) alone. That federal-only "
                     "figure omits your province's own dividend tax "
                     "credit, which further reduces the true rate -- enter "
                     "your own all-in effective rate here for an accurate "
                     "number.") / 100.0 or None
            _foreign_override = tc5.number_input(
                "Foreign dividend rate override (%, optional)", 0.0, 75.0, 0.0, 1.0,
                key="tax_foreign_override",
                help="Leave at 0 to use the marginal rate above (foreign "
                     "and non-eligible dividends get no gross-up or "
                     "credit, so the marginal rate is already accurate).") / 100.0 or None

            _tick_txt = st.text_area(
                "Per-ticker classification override (optional)",
                placeholder="XEF.TO: foreign\nSPY: eligible",
                height=60, key="tax_overrides",
                help="One per line, TICKER: eligible or foreign. By default "
                     "a \u201c.TO\u201d-suffixed ticker is treated as an "
                     "eligible-dividend payer and everything else as "
                     "foreign -- a simplification, since a Canadian-listed "
                     "ETF holding foreign equities may itself pass through "
                     "foreign income this cannot see from price data alone.")
            _overrides = {}
            for line in (_tick_txt or "").replace(",", "\n").split("\n"):
                if ":" in line:
                    k, _, v = line.partition(":")
                    v = v.strip().lower()
                    if v in ("eligible", "foreign"):
                        _overrides[k.strip().upper()] = v

        settings = TAX.TaxSettings(
            marginal_rate=tax_marginal, inclusion_rate=tax_inclusion,
            eligible_dividend_rate=_elig_override,
            foreign_dividend_rate=_foreign_override,
            us_withholding_recoverable=bool(us_recoverable),
            ticker_overrides=_overrides,
        )
        tax_rep = TAX.evaluate(res.trades, res.shares, run["dividends"],
                               res.equity, settings)

        # The benchmark, taxed under the same settings, when it has what
        # that needs: its own trade log, share counts and a dividend
        # series aligned to whichever ticker(s) it holds. A buy-and-hold
        # benchmark realizes almost no capital gains -- one purchase, then
        # drift -- so this mostly isolates dividend taxation, which is
        # exactly the fair comparison a strategy that trades is judged
        # against.
        bench_res = run.get("bench")
        bench_tax_rep = None
        if (bench_res is not None and bench_res.shares is not None
                and run.get("bench_dividends") is not None):
            bdv = run["bench_dividends"]
            if isinstance(bdv, pd.Series):
                bdv = bdv.to_frame(bench_res.shares.columns[0])
            bdv = bdv.reindex(columns=bench_res.shares.columns).reindex(
                bench_res.shares.index).fillna(0.0)
            try:
                bench_tax_rep = TAX.evaluate(bench_res.trades, bench_res.shares,
                                             bdv, bench_res.equity, settings)
            except Exception:
                bench_tax_rep = None

        for w in tax_rep.warnings:
            st.markdown(f'<div class="flag">{w}</div>', unsafe_allow_html=True)

        if tax_rep.by_year.empty:
            note("Nothing to evaluate for this run.")
        else:
            tt1, tt2, tt3, tt4 = st.columns(4)
            with tt1:
                dial("Total tax", f"${tax_rep.total_tax:,.0f}", "over the backtest", "neg")
            with tt2:
                label, tone = TAX.efficiency_label(tax_rep.tax_cost_ratio)
                dial("Tax Cost Ratio", f"{tax_rep.tax_cost_ratio*100:.2f}%/yr",
                    label, tone)
            with tt3:
                dial("Realized gains", f"${tax_rep.total_pretax_gain:,.0f}",
                    "net of losses, before inclusion rate")
            with tt4:
                yrs_taxed = int((tax_rep.by_year["Total Tax"] > 0).sum())
                dial("Years with tax owed", f"{yrs_taxed} / {len(tax_rep.by_year)}")

            eyebrow("Tax Cost Ratio, on Morningstar's scale")
            note("Morningstar's own Tax Cost Ratio: how much of the "
                 "annualized return taxes take, typically 0-5% across "
                 "funds -- 0% meaning no taxable distributions at all, 5%+ "
                 "meaning meaningfully tax-costly. The bands below split "
                 "that published range into readable steps; they describe "
                 "it; Morningstar does not publish the intermediate cutoffs.")
            gauge_names = [res.label]
            gauge_vals = [tax_rep.tax_cost_ratio * 100]
            if bench_tax_rep is not None:
                gauge_names.append(bench_res.label)
                gauge_vals.append(bench_tax_rep.tax_cost_ratio * 100)
            st.plotly_chart(
                C.bar_series(gauge_names, gauge_vals,
                            "Tax Cost Ratio (lower is more tax-efficient)", "%"),
                use_container_width=True, config={"displaylogo": False})
            if bench_tax_rep is not None:
                b_label, _ = TAX.efficiency_label(bench_tax_rep.tax_cost_ratio)
                note(f"{res.label}: {label} ({tax_rep.tax_cost_ratio*100:.2f}%/yr). "
                     f"{bench_res.label}: {b_label} "
                     f"({bench_tax_rep.tax_cost_ratio*100:.2f}%/yr).")

            eyebrow("Pretax vs. after-tax")
            # All four series stay in real dollars, on the strategy's own
            # scale, throughout. `align_results` rebases to a common
            # starting index of 100 -- exactly right for a shape
            # comparison elsewhere in this app, and exactly wrong here: it
            # would put the benchmark's pretax line on a $100 basis while
            # its after-tax line (built directly from `bench_res.equity`)
            # stayed in real dollars, so the two benchmark lines would sit
            # on entirely different scales on the same axis.
            curves = pd.DataFrame({res.label: res.equity})
            curves[f"{res.label} (after tax)"] = tax_rep.after_tax_equity.reindex(
                res.equity.index).ffill().bfill()
            if bench_tax_rep is not None:
                curves[bench_res.label] = bench_res.equity.reindex(
                    curves.index).ffill().bfill()
                curves[f"{bench_res.label} (after tax)"] = bench_tax_rep.after_tax_equity.reindex(
                    res.equity.index).ffill().bfill()
            st.plotly_chart(C.equity_curve(curves, True),
                            use_container_width=True, config={"displaylogo": False})
            note("The after-tax lines assume tax is paid once a year, at "
                 "each calendar year-end, from money outside the "
                 "portfolio -- not funded by selling more of the position. "
                 "Within a year the line moves exactly like its own pretax "
                 "series; only the level it starts the year from, and a "
                 "lump-sum deduction at year-end, differ.")

            eyebrow("Where the tax bill comes from, by year")
            comp = tax_rep.by_year[["Year", "Capital Gains Tax",
                                    "Eligible Dividend Tax", "Foreign Dividend Tax"]]
            if comp[["Capital Gains Tax", "Eligible Dividend Tax",
                    "Foreign Dividend Tax"]].to_numpy().sum() > 0:
                st.plotly_chart(
                    C.bar_compare(
                        comp["Year"].astype(str),
                        {"Capital gains": comp["Capital Gains Tax"].tolist(),
                         "Eligible dividends": comp["Eligible Dividend Tax"].tolist(),
                         "Foreign dividends": comp["Foreign Dividend Tax"].tolist()},
                        "Tax by source and year", "$"),
                    use_container_width=True, config={"displaylogo": False})
                note("A bill dominated by capital gains points at turnover; "
                     "one dominated by dividends would look the same "
                     "regardless of how often the strategy trades.")

            eyebrow("By tax year")
            disp = tax_rep.by_year.copy()
            money_cols = [c for c in disp.columns if c != "Year"]
            for c in money_cols:
                disp[c] = disp[c].map(lambda v: f"${v:,.0f}")
            st.dataframe(signed(disp, money_cols), use_container_width=True,
                        hide_index=True)

            if not tax_rep.realized_trades.empty:
                with st.expander("Every realized sale (ACB detail)", expanded=False):
                    rt = tax_rep.realized_trades.copy()
                    rt["Date"] = pd.to_datetime(rt["Date"]).dt.date
                    for c in ("Proceeds", "ACB of Shares Sold", "Realized Gain"):
                        rt[c] = rt[c].map(lambda v: f"${v:,.2f}")
                    st.dataframe(signed(rt, ["Realized Gain"]),
                                use_container_width=True, hide_index=True)

            dl1, dl2 = st.columns(2)
            dl1.download_button("Download annual tax summary (CSV)",
                               tax_rep.by_year.to_csv(index=False).encode("utf-8"),
                               "tax_by_year.csv", "text/csv", key="dltaxyear")
            dl2.download_button("Download realized sales detail (CSV)",
                               tax_rep.realized_trades.to_csv(index=False).encode("utf-8"),
                               "tax_realized_sales.csv", "text/csv", key="dltaxsales")

# --------------------------- ROBUSTNESS ----------------------------------
with tabs[6]:
    note("A single backtest is only one observation. These four tests probe "
         "whether the result holds up beyond the exact parameter set chosen.")

    is_external = run_mode == "external_weights"
    strategy_obj = None if is_external else REGISTRY[run["strategy_key"]]
    params_run = run["params"]
    fixed_w = run["weights"] if is_external else None
    # Every re-run sees the same dividends and execution price as the
    # headline result, and starts on the same date, so the tests describe
    # the backtest on screen rather than a variant of it.
    _same = dict(dividends=run.get("dividends"), open_prices=run.get("open"),
                 rf=rf_bt, fx=run.get("fx"))
    kw = dict(cash_prices=run.get("cash_series") if run.get("cash_series")
              is not None else run["cash"],
              exog=exog_used, weights=fixed_w, rebalance_dates=run_rebal,
              volume=run.get("volume"), start=res.equity.index[0], **_same)

    eyebrow("1. Stability over time")
    n_folds = st.slider("Number of folds", 3, 10, 5, key="wf")
    wf = R.walk_forward(universe, strategy_obj, params_run, rcfg.engine,
                        rcfg.costs, n_folds, **kw)
    if not wf.empty:
        disp = wf.copy()
        for c in ("CAGR", "Volatility", "Max Drawdown"):
            disp[c] = disp[c].map(lambda v: f"{v*100:.2f}%")
        disp["Sharpe"] = disp["Sharpe"].map(lambda v: f"{v:.2f}")
        st.dataframe(signed(disp, ["CAGR", "Sharpe", "Max Drawdown"]),
                     use_container_width=True, hide_index=True)
        st.plotly_chart(C.bar_series(wf["Fold"], wf["Sharpe"],
                                     "Sharpe by fold"),
                        use_container_width=True, config={"displaylogo": False})
        disp_sd = wf.attrs.get("sharpe_dispersion", np.nan)
        if disp_sd == disp_sd and disp_sd > 0.6:
            st.markdown('<div class="flag">High Sharpe dispersion across '
                        'folds: the result depends heavily on the market '
                        'regime.</div>', unsafe_allow_html=True)

    ios = R.in_out_sample(universe, strategy_obj, params_run, rcfg.engine,
                          rcfg.costs, 0.6, **kw)
    if not ios.empty:
        d = ios.copy()
        for c in ("CAGR", "Max Drawdown"):
            d[c] = d[c].map(lambda v: f"{v*100:.2f}%")
        d["Sharpe"] = d["Sharpe"].map(lambda v: f"{v:.2f}")
        st.dataframe(signed(d, ["CAGR", "Sharpe", "Max Drawdown"]),
                     use_container_width=True, hide_index=True)

    eyebrow("2. Parameter stability")
    numeric = [] if is_external else [p for p in strategy_obj.params
                                      if p.kind in ("int", "float")]
    if is_external:
        note("With no parameter to vary, this test does not apply to "
             "imported weights. The file is taken as-is: the question of "
             "overfitting plays out upstream, where the weights were "
             "produced.")
    if not is_external:
        # The rebalance frequency is an axis like any parameter: the model
        # is unchanged, only the calendar it trades on moves.
        _FREQ = R.REBALANCE_KEY

        def _plabel(k):
            return k if k in ("None", _FREQ) else next(p.label for p in numeric if p.key == k)

        cols = st.columns(2)
        px_ = cols[0].selectbox("First parameter", [p.key for p in numeric] + [_FREQ],
                                format_func=_plabel,
                                help="Rebalance frequency runs the same model "
                                     "weekly, monthly, quarterly, semi-annually "
                                     "and annually.")
        others = [p.key for p in numeric if p.key != px_] + (
            [_FREQ] if px_ != _FREQ else [])
        py_ = cols[1].selectbox("Second parameter", ["None"] + others,
                                format_func=_plabel)
        metric_choice = st.selectbox("Metric", ["Sharpe", "CAGR", "Calmar",
                                                "Max Drawdown", "Annual Turnover"])

        def _grid(pk: str) -> List[Any]:
            if pk == _FREQ:
                return list(R.SWEEP_FREQUENCIES)
            spec = next(p for p in numeric if p.key == pk)
            lo, hi = float(spec.min), float(spec.max)
            base = float(params_run.get(pk, spec.default))
            lo = max(lo, base * 0.35)
            hi = min(hi, base * 2.0 if base > 0 else hi)
            vals = np.linspace(lo, hi, 7)
            return sorted({int(round(v)) if spec.kind == "int" else round(float(v), 2)
                           for v in vals})

        if st.button("Compute parameter surface", key="sweepbtn"):
            grid = {px_: _grid(px_)}
            if py_ != "None":
                grid[py_] = _grid(py_)
            with st.spinner("Sweeping..."):
                sw = R.parameter_sweep(universe, strategy_obj, params_run, grid,
                                       rcfg.engine, rcfg.costs, run["cash"],
                                       exog=exog_used, volume=run.get("volume"),
                                       **_same)
            st.session_state["sweep"] = (sw, px_, py_, metric_choice)

        if "sweep" in st.session_state:
            sw, sx, sy, sz = st.session_state["sweep"]
            if sz in sw.columns:
                _cat = R.REBALANCE_KEY in (sx, sy)
                if sy != "None" and sy in sw.columns:
                    # A frequency is not a number: no surface across it.
                    view = "Heatmap" if _cat else st.radio("View", ["3D surface", "Heatmap"],
                                    horizontal=True, key="sweepview",
                                    help="Two parameters plus a metric is "
                                         "exactly three variables -- the "
                                         "surface shows the shape between "
                                         "them directly. A heatmap's colour "
                                         "scale can make an isolated peak "
                                         "and a ridge that runs the length "
                                         "of one parameter look similarly "
                                         "warm; tilting the surface tells "
                                         "them apart at a glance.")
                    if view == "3D surface":
                        st.plotly_chart(C.sweep_surface(sw, sx, sy, sz),
                                        use_container_width=True,
                                        config={"displaylogo": False})
                        note("A ridge running the length of one axis means "
                             "the result is robust to that parameter and "
                             "sensitive to the other. An isolated peak with "
                             "steep drop-offs on every side is the "
                             "overfitting shape to worry about.")
                    else:
                        st.plotly_chart(C.sweep_heatmap(sw, sx, sy, sz),
                                        use_container_width=True,
                                        config={"displaylogo": False})
                else:
                    st.plotly_chart(C.sweep_line(sw, sx, sz),
                                    use_container_width=True,
                                    config={"displaylogo": False})
                good = sw[sz].dropna()
                if len(good) > 2:
                    spread = float(good.max() - good.min())
                    st.markdown(
                        f'<div class="note">Gap between the best and worst '
                        f'combination: {spread:.2f}. A flat surface is a good '
                        f'sign; a lone spike on the chosen parameter set is '
                        f'not.</div>', unsafe_allow_html=True)
                    dsr = R.deflated_sharpe_note(stats.get("Sharpe", np.nan),
                                                 len(sw), len(res.returns), ppy)
                    if dsr["expected_max_sharpe"] == dsr["expected_max_sharpe"]:
                        st.markdown(
                            f'<div class="flag">Across {len(sw)} trials, a Sharpe '
                            f'of {dsr["expected_max_sharpe"]:.2f} would be expected '
                            f'by pure chance. Net edge of the model: '
                            f'{dsr["haircut"]:+.2f}.</div>', unsafe_allow_html=True)

    eyebrow("3. Trading-day sensitivity")
    note("The day a strategy rebalances is a parameter that usually goes "
         "unexamined. A monthly system tested only on month-end has been "
         "tested on one day out of twenty. Read the spread, not the best "
         "row: a tight band is evidence the edge is real, a wide one means "
         "the headline figure partly belonged to the calendar.")
    if rcfg.engine.rebalance == "D":
        note("Daily rebalancing has no trading day to vary.")
    elif st.button("Sweep trading days", key="daybtn"):
        with st.spinner("Running every trading day..."):
            st.session_state["daysweep"] = R.rebalance_day_sweep(
                universe, strategy_obj, params_run, rcfg.engine, rcfg.costs,
                run["cash"], exog=exog_used, weights=fixed_w,
                volume=run.get("volume"), **_same)
    if "daysweep" in st.session_state:
        ds = st.session_state["daysweep"]
        if not ds.empty and "CAGR" in ds.columns:
            d = ds.dropna(subset=["CAGR"]).sort_values("CAGR", ascending=False)
            a, b, c = st.columns(3)
            with a:
                dial("CAGR spread", f"{ds.attrs.get('cagr_spread', float('nan'))*100:.2f}%",
                     "best day minus worst")
            with b:
                dial("Standard deviation", f"{ds.attrs.get('cagr_std', float('nan'))*100:.2f}%",
                     "across trading days")
            with c:
                dial("Sharpe spread", f"{ds.attrs.get('sharpe_spread', float('nan')):.2f}")
            st.plotly_chart(
                C.bar_series(d["Trading day"], (d["CAGR"] * 100).tolist(),
                             "CAGR by trading day", "%"),
                use_container_width=True, config={"displaylogo": False})
            disp = d.copy()
            for cc in ("CAGR", "Volatility", "Max Drawdown"):
                if cc in disp:
                    disp[cc] = disp[cc].map(lambda v: f"{v*100:+.2f}%")
            for cc in ("Sharpe", "Sortino", "Calmar", "Annual Turnover"):
                if cc in disp:
                    disp[cc] = disp[cc].map(lambda v: f"{v:.2f}")
            st.dataframe(signed(disp, ["CAGR", "Sharpe", "Max Drawdown"]),
                         use_container_width=True, hide_index=True)
            _sp = ds.attrs.get("cagr_spread", float("nan"))
            _md = ds.attrs.get("cagr_median", float("nan"))
            if _sp == _sp and _md == _md and _md != 0 and abs(_sp) > abs(_md) * 0.5:
                st.markdown(
                    f'<div class="flag">The gap between the best and worst '
                    f'trading day is {_sp*100:.2f}%, against a median CAGR of '
                    f'{_md*100:.2f}%. That is a large share of the result to '
                    f'owe to a date nobody chose deliberately.</div>',
                    unsafe_allow_html=True)

    eyebrow("4. Cost sensitivity")
    note("This sweep rebuilds a clean flat-rate cost for each level on the "
         "axis, independent of the impact model or overrides configured "
         "above: it answers a different question (how sensitive is "
         "the strategy to costs in general) from the headline result (what "
         "it actually costs given the configured model).")
    _kw_flat = {k: v for k, v in kw.items() if k != "volume"}
    cs = R.cost_sensitivity(universe, strategy_obj, params_run, rcfg.engine,
                            rcfg.costs, None, **_kw_flat)
    st.plotly_chart(C.sweep_line(cs, R.COST_AXIS, "CAGR",
                                 "CAGR by level of frictions"),
                    use_container_width=True, config={"displaylogo": False})
    cd = cs.copy()
    for c in ("CAGR", "Max Drawdown"):
        cd[c] = cd[c].map(lambda v: f"{v*100:.2f}%")
    cd["Sharpe"] = cd["Sharpe"].map(lambda v: f"{v:.2f}")
    st.dataframe(signed(cd, ["CAGR", "Sharpe", "Max Drawdown"]),
                 use_container_width=True, hide_index=True)

    eyebrow("5. Stress test periods")
    note("How the strategy's own realized returns behaved inside sixteen "
         "specific, named historical episodes -- 1987 through the 2024 yen "
         "carry-trade unwind -- rather than a statistical resample of them. "
         "Dates are cross-referenced from public sources and the "
         "trend-following \u201ccrisis alpha\u201d literature; exact peaks "
         "and troughs vary by a session or two between sources depending on "
         "methodology, so treat these as well-sourced starting points, not "
         "settled fact.")

    _cats = ["All"] + STRESS.CATEGORIES
    _cat = st.selectbox("Category", _cats, key="stress_cat")
    _periods = (STRESS.DEFAULT_PERIODS if _cat == "All"
               else [p for p in STRESS.DEFAULT_PERIODS if p.category == _cat])

    with st.expander("Add custom periods", expanded=False):
        st.markdown('<div class="note">One per line: '
                    '<code>Name, YYYY-MM-DD, YYYY-MM-DD[, Category]</code>. '
                    'Added to the built-in list below, not a replacement for '
                    'it.</div>', unsafe_allow_html=True)
        _custom_txt = st.text_area("Custom periods", key="stress_custom",
                                   height=70, label_visibility="collapsed")
        _periods = _periods + STRESS.from_text(_custom_txt)

    _bench_returns = bench.returns if bench is not None else None
    ev = STRESS.evaluate_periods(res.returns, _periods, _bench_returns)

    if ev.empty:
        note("No return data to evaluate.")
    else:
        summ = STRESS.summary_stats(ev)
        n_cov = summ.get("n_covered", 0)
        if n_cov == 0:
            st.markdown(
                '<div class="flag">None of these periods fall inside the '
                'backtest\u2019s date range, so there is nothing to show. '
                'Extend the start date to reach further back.</div>',
                unsafe_allow_html=True)
        else:
            has_bench = "n_vs_benchmark" in summ
            sc1, sc2, sc3, sc4, *sc5 = st.columns(5 if has_bench else 4)
            with sc1:
                dial("Periods covered", f"{n_cov} / {summ['n_total']}")
            with sc2:
                dial("Positive in", f"{summ.get('n_positive', 0)} / {n_cov}")
            with sc3:
                wp = summ.get("worst_period") or "n/a"
                dial("Worst period", f"{summ.get('worst_return', float('nan'))*100:+.1f}%",
                    wp if len(wp) <= 28 else wp[:26] + "\u2026")
            with sc4:
                dial("Deepest drawdown", f"{summ.get('worst_drawdown', float('nan'))*100:.1f}%")
            if has_bench:
                with sc5[0]:
                    dial("Beat benchmark in",
                        f"{summ['n_beat_benchmark']} / {summ['n_vs_benchmark']}",
                        f"median excess {summ['median_excess']*100:+.1f}%")
            elif bench is None:
                note("No benchmark is set for this run, so these figures "
                     "show the strategy alone. Set one under Data to see "
                     "how it did against the market during each episode -- "
                     "a strategy that fell 10% in a period the market fell "
                     "30% in behaved very differently from one that fell "
                     "10% while the market was flat.")

            partial_n = int((ev["Coverage"] == "Partial").sum())
            no_data_n = int((ev["Coverage"] == "No data").sum())
            if partial_n:
                st.markdown(
                    f'<div class="flag">{partial_n} period(s) are only '
                    f'partly inside the backtest\u2019s date range -- the '
                    f'figures for those cover only the days actually '
                    f'available, not the full historical episode.</div>',
                    unsafe_allow_html=True)
            if no_data_n:
                note(f"{no_data_n} period(s) fall entirely outside the "
                     f"backtest's date range and are omitted from the chart "
                     f"below.")

            shown = ev[ev["Coverage"] != "No data"].copy()
            if not shown.empty:
                order = shown.sort_values("Start")["Period"]
                ordered = shown.set_index("Period").loc[order]
                if has_bench and ordered["Benchmark Return"].notna().any():
                    st.plotly_chart(
                        C.bar_compare(
                            order,
                            {res.label: (ordered["Return"] * 100).tolist(),
                             (bench.label if bench is not None else "Benchmark"):
                                 (ordered["Benchmark Return"] * 100).tolist()},
                            "Return during each period", "%"),
                        use_container_width=True, config={"displaylogo": False})
                    note("Excess return is the gap between the two bars, not "
                         "a substitute for seeing both: a strategy can beat "
                         "a benchmark by losing less, which looks very "
                         "different from beating it by gaining.")
                else:
                    st.plotly_chart(
                        C.bar_series(order, (ordered["Return"] * 100).tolist(),
                                    "Return during each period", "%"),
                        use_container_width=True, config={"displaylogo": False})

            disp = ev.copy()
            disp["Start"] = disp["Start"].dt.date
            disp["End"] = disp["End"].dt.date
            for c in ("Return", "Max Drawdown", "Best Day", "Worst Day",
                     "Benchmark Return", "Excess vs Benchmark"):
                disp[c] = disp[c].map(
                    lambda v: "n/a" if pd.isna(v) else f"{v*100:+.2f}%")
            st.dataframe(signed(disp, ["Return", "Max Drawdown", "Best Day",
                                      "Worst Day", "Benchmark Return",
                                      "Excess vs Benchmark"]),
                        use_container_width=True, hide_index=True)
            st.download_button(
                "Download stress test results (CSV)",
                ev.to_csv(index=False).encode("utf-8"),
                "stress_periods.csv", "text/csv", key="dlstress")

    eyebrow("5b. Around dated events")
    from qbt.lab import ui as lab_ui
    lab_ui.event_panel({res.label: res.returns},
                       bench.returns if bench is not None else None,
                       periods=_periods, rebalances=res.rebalance_dates, key="rb_ev")

    eyebrow("6. Sampling uncertainty")
    c1, c2 = st.columns(2)
    n_sims = c1.slider("Simulations", 100, 2000, 500, 100)
    blk = c2.slider("Block size (days)", 5, 63, 21, 1)
    if st.button("Run Monte Carlo simulation", key="mcbtn"):
        with st.spinner("Resampling..."):
            st.session_state["mc"] = dict(R.monte_carlo(res.returns, n_sims, blk, ppy,
                                                        rf=rf_bt),
                                          n=n_sims, block=blk)
    if "mc" in st.session_state:
        mc = st.session_state["mc"]
        if not mc["paths"].empty:
            st.plotly_chart(C.monte_carlo_fan(mc["paths"], res.equity),
                            use_container_width=True, config={"displaylogo": False})
            a, b, c = st.columns(3)
            with a:
                dial("Simulated median CAGR", f"{mc['median_cagr']*100:.2f}%")
            with b:
                dial("Probability of loss", f"{mc['prob_loss']*100:.1f}%",
                     "final value below initial capital")
            with c:
                dial("Probability of a drawdown > 20%", f"{mc['prob_dd_20']*100:.1f}%")
            s = mc["stats"].copy()
            for cname in ("CAGR", "Max Drawdown"):
                s[cname] = s[cname].map(lambda v: f"{v*100:.2f}%")
            s["Sharpe"] = s["Sharpe"].map(lambda v: f"{v:.2f}")
            st.dataframe(signed(s, ["CAGR", "Max Drawdown", "Sharpe"]),
                         use_container_width=True, hide_index=True)

# --------------------------- DATA ----------------------------------------
with tabs[7]:
    a, b, c = st.columns(3)
    with a:
        dial("Sessions", f"{quality.rows:,}")
    with b:
        dial("Start", str(quality.start.date()) if quality.start is not None else "n/a")
    with c:
        dial("End", str(quality.end.date()) if quality.end is not None else "n/a")

    eyebrow("Per-instrument diagnostic")
    st.dataframe(quality.per_asset, use_container_width=True, hide_index=True)

    if quality.warnings:
        eyebrow("Flags")
        for w in quality.warnings[:20]:
            st.markdown(f'<div class="flag">{w}</div>', unsafe_allow_html=True)

    if ex_rep is not None:
        eyebrow("Exogenous series")
        a, b, c = st.columns(3)
        with a:
            dial("Imported series", f"{len(ex_rep.columns)}")
        with b:
            dial("Detected frequency", ex_rep.frequency.capitalize())
        with c:
            dial("Publication lag", f"{ex_rep.lag_days}d",
                 "applied before any alignment")
        st.dataframe(ex_rep.per_series, use_container_width=True, hide_index=True)
        for wmsg in ex_rep.warnings:
            st.markdown(f'<div class="flag">{wmsg}</div>', unsafe_allow_html=True)

        roles = split_roles(run["exog_raw"], list(universe.columns))
        if roles["factor"]:
            note("Columns recognized as a cross-sectional factor (matches a "
                 "universe symbol): " + ", ".join(map(str, roles["factor"])))
        if roles["macro"]:
            note("Columns treated as macro series (no matching symbol): "
                 + ", ".join(map(str, roles["macro"][:15])))

        if exog_used is not None and not exog_used.empty:
            show = st.multiselect("Plot one or more series",
                                  list(exog_used.columns),
                                  default=list(exog_used.columns)[:2])
            if show:
                sub = exog_used[show].dropna(how="all")
                fig = C.equity_curve(sub, False, "Exogenous series, after "
                                                 "publication lag")
                st.plotly_chart(fig, use_container_width=True,
                                config={"displaylogo": False})
            st.download_button("Download aligned series (CSV)",
                               exog_used.to_csv().encode("utf-8"),
                               "exogenous_series_aligned.csv", "text/csv")

    eyebrow("Correlation of daily returns")
    corr = universe.pct_change().corr()
    st.plotly_chart(C.correlation_matrix(corr), use_container_width=True,
                    config={"displaylogo": False})

    eyebrow("Normalized prices (base 100)")
    norm = universe.dropna(how="all")
    norm = norm.div(norm.bfill().iloc[0]) * 100
    st.plotly_chart(C.equity_curve(norm, True, "Adjusted prices, base 100"),
                    use_container_width=True, config={"displaylogo": False})

    st.download_button("Download prices used (CSV)",
                       universe.to_csv().encode("utf-8"), "prices.csv", "text/csv")

# --------------------------- BUILDER --------------------------------------
with tabs[8]:
    note("Build a strategy from criteria. Each rule is an indicator, a "
         "comparison and a value; rules combine into a filter that decides "
         "what is eligible and a score that ranks it. The result compiles to "
         "the same expression language the engine already runs, so nothing "
         "here can do anything a typed formula could not.")

    if "rule_list" not in st.session_state:
        st.session_state["rule_list"] = RULES.from_dicts(
            st.session_state.get("loaded_rules", [])) or [
            RULES.Rule(kind="filter", indicator="Price",
                       comparison="is above", target="another indicator",
                       other_indicator="Moving average", other_window=200),
            RULES.Rule(kind="score", indicator="Momentum (total return)",
                       window=126,
                       transform="Rank across universe (high is good)"),
        ]
    rlist: List[RULES.Rule] = st.session_state["rule_list"]

    bc1, bc2, bc3 = st.columns([1, 1, 2])
    if bc1.button("Add filter rule", key="add_filter"):
        rlist.append(RULES.Rule(kind="filter")); st.rerun()
    if bc2.button("Add score rule", key="add_score"):
        rlist.append(RULES.Rule(kind="score")); st.rerun()
    joiner = bc3.radio("Combine filters with", ["AND", "OR"], horizontal=True,
                       key="rule_join",
                       help="AND holds a name only if every filter passes. "
                            "OR needs just one.")

    if not rlist:
        note("No rules yet. Add a filter or a score rule above.")
    for i, rule in enumerate(list(rlist)):
        with st.container():
            st.markdown(
                f'<div class="rulecard"><span class="idx">'
                f'{"Filter" if rule.kind == "filter" else "Score"} {i+1}</span>'
                f'<div class="expr">{RULES.describe_rule(rule)}</div></div>',
                unsafe_allow_html=True)
            cols = st.columns([3, 2, 3, 2, 1, 1, 1])
            names = list(RULES.INDICATORS)
            rule.indicator = cols[0].selectbox(
                "Indicator", names,
                index=names.index(rule.indicator) if rule.indicator in names else 0,
                key=f"ri_{i}", label_visibility="collapsed")
            if RULES.INDICATORS[rule.indicator].get("n"):
                rule.window = cols[1].number_input(
                    "Window", 2, 1000,
                    int(rule.window or RULES.INDICATORS[rule.indicator]
                        .get("default_n", 60)), 1,
                    key=f"rw_{i}", label_visibility="collapsed")
            else:
                cols[1].markdown("&nbsp;", unsafe_allow_html=True)

            if rule.kind == "filter":
                comps = list(RULES.COMPARISONS)
                rule.comparison = cols[2].selectbox(
                    "Test", comps,
                    index=comps.index(rule.comparison) if rule.comparison in comps else 0,
                    key=f"rc_{i}", label_visibility="collapsed")
                tgts = list(RULES.TARGETS)
                rule.target = cols[3].selectbox(
                    "Against", tgts,
                    index=tgts.index(rule.target) if rule.target in tgts else 0,
                    key=f"rt_{i}", label_visibility="collapsed")
                if RULES.TARGETS[rule.target] == "indicator":
                    sub = st.columns([3, 2, 7])
                    rule.other_indicator = sub[0].selectbox(
                        "Compared with", names,
                        index=names.index(rule.other_indicator)
                        if rule.other_indicator in names else 0, key=f"roi_{i}")
                    if RULES.INDICATORS[rule.other_indicator].get("n"):
                        rule.other_window = sub[1].number_input(
                            "Window ", 2, 1000, int(rule.other_window or 200), 1,
                            key=f"row_{i}")
                else:
                    rule.value = st.columns([3, 7])[0].number_input(
                        "Value", -1e6, 1e6, float(rule.value), 1.0, key=f"rv_{i}")
            else:
                tf = list(RULES.SCORE_TRANSFORMS)
                rule.transform = cols[2].selectbox(
                    "Treatment", tf,
                    index=tf.index(rule.transform) if rule.transform in tf else 0,
                    key=f"rf_{i}", label_visibility="collapsed")
                rule.weight = cols[3].number_input(
                    "Weight", 0.0, 10.0, float(rule.weight), 0.1,
                    key=f"rwt_{i}", label_visibility="collapsed")

            rule.enabled = cols[4].checkbox("On", value=rule.enabled, key=f"re_{i}")
            if cols[5].button("\u2191", key=f"ru_{i}", help="Move up"):
                st.session_state["rule_list"] = RULES.move(rlist, i, -1); st.rerun()
            if cols[6].button("\u2193", key=f"rd_{i}", help="Move down"):
                st.session_state["rule_list"] = RULES.move(rlist, i, 1); st.rerun()
            if st.button("Remove", key=f"rx_{i}"):
                rlist.pop(i); st.rerun()

    compiled = RULES.compile_rules(rlist, joiner)
    eyebrow("Compiled expressions")
    if compiled["filter"]:
        st.markdown("**Filter**"); st.code(compiled["filter"], language="text")
    if compiled["score"]:
        st.markdown("**Score**"); st.code(compiled["score"], language="text")
    if not compiled["filter"] and not compiled["score"]:
        note("Nothing to compile yet.")

    if compiled["filter"] or compiled["score"]:
        eyebrow("Preview against the loaded universe")
        try:
            target = compiled["score"] or compiled["filter"]
            d = FORMULA.describe(target, universe, exog_used)
            frame = d["frame"]
            p1, p2, p3, p4 = st.columns(4)
            with p1:
                dial("Type", "Boolean" if d["is_boolean"] else "Continuous",
                     "0 / 1 filter" if d["is_boolean"] else "score to rank")
            with p2:
                dial("Coverage", f"{d['coverage']*100:.0f}%", "of the price grid")
            with p3:
                dial("First value",
                     str(d["first_valid"].date()) if d["first_valid"] is not None
                     else "n/a", "warm-up needed")
            with p4:
                dial("Median", f"{d['median']:.3f}",
                     f"range {d['min']:.2f} to {d['max']:.2f}")
            show = st.multiselect("Instruments", list(frame.columns),
                                  default=list(frame.columns)[:3], key="bld_show")
            if show:
                st.plotly_chart(
                    C.equity_curve(frame[show].dropna(how="all"), False,
                                   "Score value"),
                    use_container_width=True, config={"displaylogo": False})
            if compiled["filter"]:
                fmask = FORMULA.evaluate_frame(compiled["filter"], universe,
                                               exog_used).astype(float)
                st.plotly_chart(
                    C.equity_curve(fmask.rolling(21).mean().dropna(how="all"),
                                   False,
                                   "Share of the last month each name passed "
                                   "the filter"),
                    use_container_width=True, config={"displaylogo": False})
            if d["coverage"] < 0.5:
                st.markdown(
                    f'<div class="flag">These rules only produce a value on '
                    f'{d["coverage"]*100:.0f}% of the grid. A long window '
                    f'costs history: the backtest cannot start until it has '
                    f'one.</div>', unsafe_allow_html=True)
        except FORMULA.FormulaError as exc:
            st.markdown(f'<div class="flag">{exc}</div>', unsafe_allow_html=True)

        eyebrow("Use these rules")
        note("Select <b>Custom Formula</b> as the model in the sidebar, then "
             "paste the two expressions above into <b>Score expression</b> "
             "and <b>Filter expression</b>. Saving a preset from the Export "
             "tab stores these rules alongside the configuration.")
        if st.button("Send to the Custom Formula model", key="push_rules"):
            st.session_state[f"p_custom_formula_score"] = compiled["score"]
            st.session_state[f"p_custom_formula_filter"] = compiled["filter"]
            st.success("Copied into the model's parameters. Select Custom "
                       "Formula in the sidebar and run.")

    with st.expander("Indicator reference", expanded=False):
        for name, spec in RULES.INDICATORS.items():
            st.markdown(
                f'<div style="margin-bottom:.45rem;">'
                f'<span style="font-family:var(--mono);font-size:.8rem;'
                f'color:{BRAND["red"]};">{name}</span>'
                f'<div class="note" style="margin-top:.1rem;">{spec.get("help","")}'
                f'</div></div>', unsafe_allow_html=True)


# --------------------------- EXPORT ---------------------------------------
with tabs[9]:
    note("Every export below reproduces the backtest currently on screen. "
         "The tearsheet is the fastest way to share a result; the workbook "
         "and CSVs are for further analysis elsewhere.")

    eyebrow("Tearsheet report")
    note("A single printable HTML page: key statistics, equity curve, "
         "drawdown, monthly returns, return distribution, full stats table, "
         "top drawdown episodes, and current holdings. Open it in a browser "
         "and use Print \u2192 Save as PDF for a shareable PDF.")
    tearsheet_html = REPORT.render_tearsheet(res, bench, stats, bstats, rcfg)
    st.download_button("Download tearsheet report (HTML)",
                       tearsheet_html.encode("utf-8"),
                       f"tearsheet_{run['strategy_key']}.html", "text/html",
                       key="dltearsheet")

    eyebrow("Detailed report")
    note("Every module in one document: Results, Signals, Positions, "
         "Robustness, Stress test periods and Tax, all pulled from the "
         "backtest already on screen. Walk-forward, in/out-of-sample and "
         "cost sensitivity are recomputed fresh (they are cheap); the "
         "parameter surface, trading-day sweep and Monte Carlo are only "
         "included if already run from the Robustness tab in this "
         "session, since forcing those to recompute here would be slow "
         "for a document nobody may have asked for yet.")

    def _build_report_bundle() -> Dict[str, Any]:
        b: Dict[str, Any] = {
            "label": res.label, "equity": res.equity, "returns": res.returns,
            "trades": res.trades,
            "period": f"{res.equity.index[0].date()} to {res.equity.index[-1].date()}",
            "engine_line": f"{REBALANCE_RULES.get(rcfg.engine.rebalance, rcfg.engine.rebalance)} "
                          f"rebalance \u00b7 {run_label}",
            "stats": stats,
        }
        if bench is not None:
            b["benchmark_label"] = bench.label
            b["benchmark_equity"] = bench.equity
        try:
            _tp = M.period_table(res.equity, res.returns,
                                 bench.equity if bench is not None else None,
                                 bench.returns if bench is not None else None,
                                 rcfg.engine.periods_per_year, res.label,
                                 bench.label if bench is not None else "Benchmark")
            b["trailing_table"] = _tp.get("trailing")
            b["calendar_table"] = _tp.get("calendar")
        except Exception:
            pass
        if run_mode == "builtin" and strategy_obj.has_score:
            try:
                b["scores"] = strategy_obj.score(universe, params_run, exog_used,
                                                 run.get("cash_series"))
            except Exception:
                pass
        b["walk_forward"] = globals().get("wf")
        b["in_out_sample"] = globals().get("ios")
        b["cost_sensitivity"] = globals().get("cs")
        if "sweep" in st.session_state:
            _sw, _sx, _sy, _sz = st.session_state["sweep"]
            b["parameter_sweep"] = {"df": _sw, "x": _sx,
                                    "y": None if _sy == "None" else _sy,
                                    "z": _sz}
        b["day_sweep"] = st.session_state.get("daysweep")
        _mc_res = st.session_state.get("mc")
        if isinstance(_mc_res, dict) and not _mc_res["stats"].empty:
            _pc = _mc_res["stats"].set_index("Percentile")["CAGR"]
            b["monte_carlo"] = {"median_cagr": _mc_res["median_cagr"],
                                "p5": float(_pc.get("5th", np.nan)),
                                "p95": float(_pc.get("95th", np.nan))}
        try:
            b["stress"] = STRESS.evaluate_periods(
                res.returns, benchmark=bench.returns if bench is not None else None)
        except Exception:
            pass
        if tax_rep is not None:
            b["tax_report"] = tax_rep
            b["tax_benchmark_report"] = bench_tax_rep
        return b

    rc1, rc2 = st.columns(2)
    if rc1.button("Generate detailed report", key="genreport"):
        with st.spinner("Assembling every section..."):
            bundle = _build_report_bundle()
            st.session_state["report_html"] = FULLREPORT.render_full_report(bundle, dark=True)
            st.session_state["report_pdf"] = FULLREPORT.render_full_report_pdf(bundle)
    if "report_html" in st.session_state:
        rc1.download_button("Download report (HTML)",
                            st.session_state["report_html"].encode("utf-8"),
                            f"detailed_report_{run['strategy_key']}.html", "text/html",
                            key="dlfullhtml")
        rc2.download_button("Download report (PDF)", st.session_state["report_pdf"],
                            f"detailed_report_{run['strategy_key']}.pdf", "application/pdf",
                            key="dlfullpdf")

    eyebrow("Holdings")
    hc1, hc2 = st.columns(2)
    hc1.download_button("Current holdings (CSV)", cur.to_csv(index=False).encode("utf-8"),
                        "current_holdings.csv", "text/csv", key="dlholdings2")
    hc2.download_button("Holdings history (CSV)",
                        res.weights.to_csv().encode("utf-8"),
                        "holdings_history.csv", "text/csv", key="dlw")

    eyebrow("Save as a preset")
    note("Recall this setup by name from the sidebar, instead of exporting "
         "and re-uploading a YAML file.")
    sp1, sp2 = st.columns([2, 3])
    _pname = sp1.text_input("Preset name", value=rcfg.label[:60], key="save_name")
    _pnote = sp2.text_input("Note (optional)", key="save_note",
                            placeholder="What this run was for")
    if st.button("Save preset", key="save_preset"):
        payload = {
            "config": json.loads(json.dumps(_cfg_as_dict(rcfg))),
            "label": rcfg.label,
            "strategy_name": rcfg.strategy.name,
            "rules": [r.to_dict() for r in
                      st.session_state.get("rule_list", [])],
        }
        ok, msg = STORE.save(_pname, payload, _pnote)
        (st.success if ok else st.error)(msg)
    if STORE.is_ephemeral():
        st.markdown(
            '<div class="flag">Saved presets live on the server\u2019s disk, '
            'which this host rebuilds on every deploy. Use <b>Export all '
            'presets</b> in the sidebar and keep that file in the repository '
            'if you want them to last.</div>', unsafe_allow_html=True)

    eyebrow("Configuration")
    note("This configuration exactly reproduces the backtest shown. Keep it "
         "with the result; re-import it to replay the test. Imported files "
         "are not included: the YAML retains their name, settings, and "
         "publication lag, but the files themselves must be re-uploaded.")
    y = rcfg.to_yaml()
    st.code(y, language="yaml")

    eyebrow("Other downloads")
    xl_pick = st.multiselect(
        "Modules in the Excel report", XL.BACKTEST_MODULES,
        default=XL.BACKTEST_MODULES, key="xl_modules",
        help="Choose what the Full report (Excel) carries. The About sheet "
             "(settings and an index of every table) always comes, and lists "
             "whatever was left out.")
    xl_div = st.checkbox(
        "Add the Diversification sheet", value=False, key="xl_div",
        help="Clusters of the holdings and strategies, effective number of "
             "bets, redundant pairs and the correlation matrices, with the "
             "settings chosen on the Diversification tab.")
    cio_comments = ""
    if "Executive summary" in xl_pick:
        cio_comments = st.text_area(
            "Comments for the CIO (optional)", key="cio_comments", height=90,
            placeholder="Your read of the result, the recommendation, open "
                        "questions... One paragraph per line.",
            help="Printed on the executive summary, under the observations "
                 "the report generates from the figures.")
    _d0, _d1 = res.equity.index[0].date(), res.equity.index[-1].date()
    # A new run can have a different date range: forget the old window
    # rather than hold dates the new one may not contain.
    if st.session_state.get("_xl_stamp") != run["stamp"]:
        st.session_state["_xl_stamp"] = run["stamp"]
        st.session_state["xl_start"], st.session_state["xl_end"] = _d0, _d1
    xw1, xw2 = st.columns(2)
    xl_start = xw1.date_input(
        "Excel report from", min_value=_d0, max_value=_d1, key="xl_start",
        help="Limit the workbook to part of the backtest. The positions and "
             "trades are those of the full run; statistics, drawdowns, "
             "attribution, stress tests and regimes are measured over the "
             "window alone. Robustness tests re-simulate the whole run and "
             "are marked as such.")
    xl_end = xw2.date_input("to", min_value=_d0, max_value=_d1, key="xl_end")
    xl_windowed = (xl_start, xl_end) != (_d0, _d1)
    if xl_windowed and xl_start >= xl_end:
        st.markdown('<div class="flag">The Excel window must end after it '
                    'starts; exporting the full period instead.</div>',
                    unsafe_allow_html=True)
        xl_windowed = False
    c1, c2, c3 = st.columns(3)
    c1.download_button("Configuration (YAML)", y.encode("utf-8"),
                       f"config_{run['strategy_key']}.yaml", "text/yaml")

    series = pd.DataFrame({
        "value": res.equity, "return": res.returns,
        "exposure": res.exposure, "cash": res.cash_weight,
        "turnover": res.turnover, "costs": res.costs,
    })
    if bench is not None:
        series["benchmark"] = bench.equity
    c2.download_button("Daily series (CSV)",
                       series.to_csv().encode("utf-8"), "series.csv", "text/csv")

    def _workbook_modules(inc, res, bench, stats, windowed):
        """Every other tab's tables, as (module, sheet, frame, index[, note]).

        The tabs above have all run by the time this one renders, so their
        results are reused as computed -- with the settings chosen there
        (stress category, custom periods, tax rates, fold count) -- rather
        than recomputed with defaults. The parameter surface, trading-day
        sweep and Monte Carlo are included when they have been run for this
        backtest; the About sheet says so when they have not.

        `res`, `bench` and `stats` are the window being exported. When that
        is only part of the run, anything measured on returns is measured
        again over the window; the robustness tests, which re-simulate the
        whole run, are kept and marked as covering the full backtest.
        """
        g = globals()
        secs: List[Any] = []
        miss: List[Any] = []
        w0, w1 = res.equity.index[0], res.equity.index[-1]
        full = "Covers the full backtest, not the selected window." if windowed else ""

        # Signals, standing as of the last day exported
        _sc = g.get("_score")
        if run_mode == "builtin" and _sc is not None:
            _sc = _sc.loc[:w1]
            _cols = list(universe.columns)
            _now = None
            if len(_sc):
                _s = _sc.iloc[-1]
                _rk = _s.rank(ascending=False, method="min")
                _tw = res.target_weights.reindex(columns=_cols).iloc[-1]
                _hd = res.weights.reindex(columns=_cols).iloc[-1]
                _now = pd.DataFrame({
                    "Instrument": _cols,
                    "Score": [_s.get(c, np.nan) for c in _cols],
                    "Rank": [_rk.get(c, np.nan) for c in _cols],
                    "Target weight": [_tw.get(c, 0.0) for c in _cols],
                    "Held": [_hd.get(c, 0.0) for c in _cols],
                }).sort_values("Score", ascending=False, na_position="last")
                _now["Status"] = np.where(
                    _now["Held"].abs() > 1e-9, "Held",
                    np.where(_now["Target weight"].abs() > 1e-9,
                             "Ordered", "Not held"))
            _sc = _sc.loc[w0:]
            secs += [("Signals", f"Signals on {w1.date()}", _now, False),
                     ("Signals", "Signal Scores", _sc, True),
                     ("Signals", "Signal Ranks",
                      _sc.rank(axis=1, ascending=False, method="min"), True)]
        else:
            miss.append(("Signals", "Scores",
                         "Imported target weights carry no model score."
                         if run_mode != "builtin" else
                         "This model allocates by rule, not by a score."))

        # Positions
        if w_report is not None:
            secs.append(("Positions", "Weights File Check", pd.DataFrame({
                "Measure": ["Rebalance dates", "Weighted instruments",
                            "Average exposure", "Maximum exposure",
                            "Detected scale", "Short positions",
                            "Unknown instruments", "Instruments absent",
                            "Dropped dates"],
                "Value": [w_report.n_dates, w_report.n_instruments,
                          w_report.mean_gross, w_report.max_gross,
                          w_report.scale, "Yes" if w_report.has_shorts else "No",
                          ", ".join(map(str, w_report.unknown)),
                          ", ".join(map(str, w_report.absent)),
                          w_report.dropped_dates]}), False, full))
        if sleeve_report is not None:
            _bs = sleeve_report.by_sleeve
            secs += [("Positions", "Sleeves", sleeve_report.rows, False, full),
                     ("Positions", "Weight by Sleeve",
                      _bs.loc[w0:w1] if _bs is not None else None, True)]
        secs.append(("Positions", "Average Weight",
                     res.weights.mean().sort_values(ascending=False)
                     .rename("Average weight").rename_axis("Instrument")
                     .reset_index(), False))
        _inc = {}
        if res.dividend_income is not None and float(res.dividend_income.sum()) > 0:
            _inc["Dividend income"] = res.dividend_income
        if res.fees is not None and float(res.fees.sum()) > 0:
            _inc["Management fee"] = res.fees
        _inc["Trading cost"] = res.costs
        _inc["Turnover"] = res.turnover
        _yr = pd.DataFrame(_inc).groupby(lambda d: d.year).sum()
        _yr.index.name = "Year"
        secs.append(("Positions", "Income and Costs by Year", _yr, True))
        _cf = res.cash_flows
        if _cf is not None and not _cf.empty:
            secs.append(("Positions", "Cash Flows", _cf.dropna(axis=1, how="all"), False))
            _fees = _cf[_cf["Type"] == "Management fee"]
            if not _fees.empty:
                _fy = (_fees.assign(Year=pd.to_datetime(_fees["Date"]).dt.year)
                       .groupby("Year")
                       .agg(**{"Fees paid": ("Amount", lambda x: -x.sum()),
                               "Deductions": ("Amount", "size"),
                               "Paid from cash": ("Paid from cash", "sum"),
                               "Raised by selling": ("Raised by selling", "sum"),
                               "Sale costs": ("Trading costs", "sum")}))
                secs.append(("Positions", "Fees by Year", _fy, True))

        # Attribution: by quarter and month, and by asset class
        if res.contributions is not None:
            secs += [("Attribution", "Contribution by Quarter",
                      ATTR.by_period(res, "Quarter"), True),
                     ("Attribution", "Contribution by Month",
                      ATTR.by_period(res, "Month"), True)]
            _cls = dict(run.get("classes") or {})
            if _cls:
                _cls = {a: _cls.get(a, "Unclassified") for a in res.weights.columns}
                secs += [("Attribution", "Contribution by Class",
                          ATTR.summary(res, _cls, ppy), False),
                         ("Attribution", "Class Contribution by Year",
                          ATTR.by_period(res, "Year", _cls), True)]
            _sec = dict(run.get("sectors") or {})
            if _sec:
                _sec = {a: _sec.get(a, "Unclassified") for a in res.weights.columns}
                secs += [("Attribution", "Contribution by Sector",
                          ATTR.summary(res, _sec, ppy), False),
                         ("Attribution", "Sector Contribution by Year",
                          ATTR.by_period(res, "Year", _sec), True)]
            _lk = run.get("lookthrough")
            _lf = [f for f in (_lk.funds if _lk else []) if f in res.weights.columns
                   and (res.weights[f].abs() > 1e-9).any()]
            if _lf:
                try:
                    _lv = LT.look_through(res, _lk, _lf)
                    _ls = {a: _sec.get(a) or _lk.sectors().get(a) or
                           (a if a in {LT.rest_label(f) for f in _lf} else "Unclassified")
                           for a in _lv.weights.columns}
                    secs += [("Attribution", "Look-Through by Sector",
                              ATTR.summary(_lv, _ls, ppy), False),
                             ("Attribution", "Look-Through Sector by Year",
                              ATTR.by_period(_lv, "Year", _ls), True),
                             ("Attribution", "Look-Through by Name",
                              LT.split_table(res, _lv, _lk, _lf, _sec).sort_values(
                                  "Total", ascending=False), False)]
                except Exception as _exc:
                    miss.append(("Attribution", "Look-Through", str(_exc)))
        else:
            miss.append(("Attribution", "Contribution",
                         "This result predates contribution tracking; run again."))

        # Tax: the cost base keeps the full history; the sheets keep the
        # tax years and sales inside the window.
        if tax_rep is not None:
            secs += [sec + (("Tax years overlapping the window; cost base "
                             "from the full history.",) if windowed and len(sec) == 4
                            else ())
                     for sec in XL.tax_sections(
                         tax_rep, bench_tax_rep, res.label,
                         bench.label if bench is not None else "Benchmark",
                         res.equity, bench.equity if bench is not None else None,
                         windowed=windowed)]
        else:
            miss.append(("Tax", "Tax analysis",
                         "No dividend or share data available for this run."))

        # Robustness: each test re-simulates the whole run
        _sw = st.session_state.get("sweep")
        _sweep_df, _sweep_setup = None, None
        if _sw is not None:
            _sweep_df = _sw[0]
            _sweep_setup = {"First parameter": _sw[1],
                            "Second parameter": _sw[2], "Metric": _sw[3]}
            _dsr = R.deflated_sharpe_note(g["stats"].get("Sharpe", np.nan),
                                          len(_sweep_df), len(g["res"].returns), ppy)
            _sweep_setup["Sharpe expected by chance across trials"] = \
                _dsr["expected_max_sharpe"]
            _sweep_setup["Net edge of the model (Sharpe)"] = _dsr["haircut"]
        secs += [sec + ((full,) if full else ()) for sec in XL.robustness_sections(
            walk_forward=g.get("wf"), in_out_sample=g.get("ios"),
            cost_sensitivity=g.get("cs"), parameter_sweep=_sweep_df,
            sweep_setup=_sweep_setup, day_sweep=st.session_state.get("daysweep"),
            monte_carlo=st.session_state.get("mc"))]
        if _sw is None:
            miss.append(("Robustness", "Parameter sweep",
                         "Not applicable to imported weights." if is_external else
                         "Not run for this backtest (Robustness tab, "
                         "Compute parameter surface)."))
        if st.session_state.get("daysweep") is None:
            miss.append(("Robustness", "Trading-day sweep",
                         "Not applicable to daily rebalancing."
                         if rcfg.engine.rebalance == "D" else
                         "Not run for this backtest (Robustness tab, "
                         "Sweep trading days)."))
        if st.session_state.get("mc") is None:
            miss.append(("Robustness", "Monte Carlo",
                         "Not run for this backtest (Robustness tab, "
                         "Run Monte Carlo simulation)."))

        # Stress tests, with the category and custom periods chosen above,
        # measured again when only part of the run is exported
        if windowed:
            secs += XL.stress_sections(STRESS.evaluate_periods(
                res.returns, g.get("_periods"),
                bench.returns if bench is not None else None))
        else:
            secs += XL.stress_sections(g.get("ev"))

        # Market regimes, as on the Return stream tab: the strategy and its
        # benchmark in every rate, volatility, equity and economic regime.
        # Fetched only when asked for, since it needs market data.
        if inc & {"Market regimes", "Executive summary"}:
            _mkt = fetch_regime_market()
            if _mkt is None:
                miss.append(("Market regimes", "Regime tables",
                             "The regime market data (S&P 500, VIX, Treasury "
                             "yields) could not be downloaded."))
            else:
                _rets = {res.label: res.returns}
                if bench is not None:
                    _rets[bench.label] = bench.returns
                secs += XL.regime_sections(
                    _rets, regime_labels(_mkt), ppy,
                    bench.returns if bench is not None else None, rf=rf_bt)

        # Data
        if quality is not None and quality.warnings:
            secs.append(("Data", "Data Flags",
                         pd.DataFrame({"Flag": quality.warnings}), False, full))
        if ex_rep is not None:
            secs.append(("Data", "Exogenous Series Check", ex_rep.per_series,
                         False, full))
        secs.append(("Data", "Return Correlation",
                     universe.loc[w0:w1].pct_change().corr(), True))
        return secs, miss

    def _cio_summary(res, bench, stats, bstats, secs, windowed, comments):
        """Inputs of the executive summary, from tables already
        assembled for the workbook."""
        ppy_ = rcfg.engine.periods_per_year
        bl = bench.label if bench is not None else None
        yrs = max(len(res.equity) / ppy_, 1e-9)
        per = M.period_table(res.equity, res.returns,
                             bench.equity if bench is not None else None,
                             bench.returns if bench is not None else None,
                             ppy_, res.label, bl or "Benchmark")
        cap = float(rcfg.engine.initial_capital)
        curve = pd.DataFrame({res.label: res.equity / res.equity.iloc[0] * cap})
        if bench is not None:
            b_ = bench.equity.reindex(res.equity.index).ffill()
            curve[bl] = b_ / b_.dropna().iloc[0] * cap
        curve = curve.resample("ME").last()
        curve.iloc[0] = cap
        ts = _section(secs, "Tax Summary")
        tax = None
        if ts is not None and len(ts.columns) > 1:
            tv = ts.set_index("Measure")
            tax = {"tcr": tv.iloc[:, 0].get("Tax Cost Ratio (per year)"),
                   "label": str(tv.iloc[:, 0].get("Tax efficiency", "")),
                   "bench_tcr": (tv.iloc[:, 1].get("Tax Cost Ratio (per year)")
                                 if tv.shape[1] > 1 else None)}
        mc = st.session_state.get("mc")
        mc = mc if isinstance(mc, dict) else None
        # Current weights against the last rebalance's targets, with cash.
        _last = res.weights.index[-1]
        weights = ES.current_weights_table(res)
        contributions = (ATTR.summary(res, None, ppy_)
                         if res.contributions is not None else None)
        e, c = rcfg.engine, rcfg.costs
        _sweep = {"none": "only at rebalances", "W": "weekly", "M": "monthly",
                  "Q": "quarterly"}.get(getattr(e, "cash_sweep", "none"), "only at rebalances")
        _imp = {"flat": "none", "sqrt": f"square-root, {c.impact_bps_at_10pct_adv:g} bps at 10% ADV",
                "sqrt_vol": f"square-root law, Y = {getattr(c, 'impact_coef', 1.0):g} x volatility"}
        strat = (REGISTRY[rcfg.strategy.name].label
                 if rcfg.strategy.mode == "builtin" and rcfg.strategy.name in REGISTRY
                 else "Imported target weights")
        assumptions = {
            "Strategy": strat,
            "Data": ({"yfinance": "Yahoo Finance", "vqc": "VQC export"}.get(
                         rcfg.data.source, "Imported files"))
                    + (", total return" if rcfg.data.adjusted else ", price return + cash dividends"),
            "Period": f"{res.equity.index[0].date()} to {res.equity.index[-1].date()}"
                      + (" (window)" if windowed else ""),
            "Initial capital": f"${cap:,.0f}",
            "Rebalance": REBALANCE_RULES.get(e.rebalance, e.rebalance),
            "Execution": f"{'open' if e.execute_at_open else 'close'}, "
                         f"{e.execution_lag}-session lag",
            "Commission": f"{c.commission_bps:g} bps per trade",
            "Slippage": f"{c.slippage_bps:g} bps per trade"
                        + (" (per-instrument multipliers)" if c.slippage_overrides else ""),
            "Market impact": _imp.get(c.impact_model, c.impact_model),
            "Management fee": (f"{c.management_fee_pa * 100:.2f}% a year, accrued daily, "
                               f"paid monthly" if c.management_fee_pa else "none"),
            "Cash": (f"earns {rcfg.data.cash_proxy}" if rcfg.data.cash_proxy
                     else f"earns {c.cash_rate_pa * 100:.2f}% a year"),
            "Risk-free rate": rf_bt_label + " (Sharpe, Sortino, alpha)",
            "Performance standard": "CIPM: population SD, geometric annualisation, "
                                    "geometric excess; alpha withheld below R² 0.70",
            "Cash reinvestment": _sweep + (f", {e.cash_buffer * 100:.1f}% buffer"
                                           if getattr(e, "cash_sweep", "none") != "none"
                                           or getattr(e, "cash_sweep_threshold", 0) else ""),
            "Units": "whole units only" if e.whole_shares else "fractional",
            "Minimum trade": f"{e.min_trade_weight * 100:.2f}% of value",
            "Benchmark": (
                f"{bl}, a strategy run like this one" if bl and run.get("bench_strategy")
                else f"{bl}, {run.get('bench_mode', '').lower()}" if bl else "none"),
            "Benchmark frictions": (
                "same as the strategy" if run.get("bench_strategy") else
                ", ".join({"commission": "commission", "slippage": "slippage and impact",
                           "fee": "management fee"}[k]
                          for k in run.get("bench_frictions", []))
                if bl and run.get("bench_frictions") else "none (frictionless index)"),
            "Compared strategies": (
                ", ".join(run["compare"]) if run.get("compare") else "none"),
            "Warm-up": "trimmed to first investment" if e.trim_warmup else "included",
        }
        return {
            "title": rcfg.label or res.label,
            "subtitle": " \u00b7 ".join(x for x in [
                f"{res.equity.index[0].date()} to {res.equity.index[-1].date()}",
                f"vs {bl}" if bl else "", f"{REBALANCE_RULES.get(e.rebalance, e.rebalance).lower()} rebalance",
                f"generated {datetime.now():%Y-%m-%d}"] if x),
            "label": res.label, "bench_label": bl, "stats": stats, "bench_stats": bstats or {},
            "trailing": per["trailing"], "calendar": per["calendar"],
            "drawdowns": M.drawdown_table(res.equity, 5, ppy_), "curve": curve,
            "capital_label": f"${cap:,.0f}",
            "stress": _section(secs, "Stress Periods"),
            "regimes": _section(secs, "Market Regimes"),
            "walk_forward": _section(secs, "Walk-Forward"),
            "in_out": _section(secs, "In-Out of Sample"),
            "cost": _section(secs, "Cost Sensitivity"), "monte_carlo": mc,
            "weights": weights, "as_of": str(_last.date()),
            "contributions": contributions,
            "years": yrs, "cost_pa": float(res.costs.sum()) / yrs,
            "fee_pa": float(res.fees.sum()) / yrs if res.fees is not None else None,
            "tax": tax, "assumptions": assumptions, "comments": comments,
            "footer": f"{rcfg.label or res.label} \u00b7 {datetime.now():%Y-%m-%d}",
        }

    try:
        if xl_windowed:
            _t0, _t1 = pd.Timestamp(xl_start), pd.Timestamp(xl_end)
            xres = result_window(res, _t0, _t1)
            xbench = result_window(bench, _t0, _t1) if bench is not None else None
            xstats = M.summary(xres.returns, xres.equity,
                               xbench.returns if xbench is not None else None,
                               xres.turnover, xres.exposure,
                               rf_bt, ppy)
            xbstats = (M.summary(xbench.returns, xbench.equity, None, None, None,
                                 rf_bt, ppy)
                       if xbench is not None else {})
            _xw0, _xw1 = xres.equity.index[0], xres.equity.index[-1]
            _xnotes = {"Export window": f"{_xw0.date()} to {_xw1.date()}, of a "
                                        f"backtest run {_d0} to {_d1}"}
        else:
            xres, xbench, xstats, xbstats = res, bench, stats, bstats
            _xw0, _xw1 = res.equity.index[0], res.equity.index[-1]
            _xnotes = {}
        try:
            _xl_secs, _xl_miss = _workbook_modules(set(xl_pick), xres, xbench,
                                                   xstats, xl_windowed)
        except Exception as exc:
            _xl_secs, _xl_miss = [], [("All", "Additional modules",
                                       f"Could not be assembled: {exc}")]
        _xl_include = list(xl_pick)
        if xl_div:
            _xl_include.append("Diversification")
            try:
                _dv_r, _dv_b, _dv_bl, _dv_def = CLUI.backtest_streams(run)
                _xl_secs += CLUI.export_sections(_dv_r, "btdiv", bench=_dv_b,
                                                 bench_label=_dv_bl, start=_xw0,
                                                 end=_xw1, default=_dv_def)
            except Exception as exc:
                _xl_miss.append(("Diversification", "Clusters",
                                 f"Could not be assembled: {exc}"))
        _summary = None
        if "Executive summary" in xl_pick:
            try:
                _summary = _cio_summary(xres, xbench, xstats, xbstats, _xl_secs,
                                        xl_windowed, cio_comments)
            except Exception as exc:
                _xl_miss.append(("Executive summary", "Summary page",
                                 f"Could not be assembled: {exc}"))
        _analysis = None
        if xl_pick and ({"Results", "Attribution"} & set(xl_pick)):
            try:
                _acfg = None
                if battr_cfg and "Attribution" in xl_pick and xres.contributions is not None:
                    _acfg = dict(battr_cfg, asset_returns=universe.pct_change())
                _analysis = ANALYSIS.build_analysis(
                    xres, xbench, rf_bt, ppy, title=rcfg.label or xres.label,
                    subtitle=" · ".join(x for x in [
                        f"{_xw0.date()} to {_xw1.date()}",
                        f"vs {xbench.label}" if xbench is not None else "",
                        f"generated {datetime.now():%Y-%m-%d}"] if x),
                    footer=f"{rcfg.label or xres.label} · {datetime.now():%Y-%m-%d}",
                    rf_label=rf_bt_label, attribution=_acfg)
                if _analysis.get("battr_error"):
                    _xl_miss.append(("Attribution", "Benchmark-relative attribution",
                                     _analysis["battr_error"]))
            except Exception as exc:
                _xl_miss.append(("Attribution", "Attribution and analysis sheet",
                                 f"Could not be assembled: {exc}"))
        _args = dict(analysis=_analysis, prices=universe.loc[_xw0:_xw1],
                     exog=exog_used.loc[_xw0:_xw1] if exog_used is not None else None,
                     quality=quality.per_asset if quality is not None else None,
                     sections=_xl_secs, omitted=_xl_miss, include=_xl_include,
                     extra_notes=_xnotes, summary=_summary)
        _pos = (xres, xbench, xstats, xbstats or None, rcfg)
        book = _deferred_book(lambda _p=_pos, _k=_args: XL.workbook_from_backtest(*_p, **_k))
        c3.download_button("Full report (Excel)", book,
                           f"backtest_{run['strategy_key']}"
                           + (f"_{_xw0.date()}_{_xw1.date()}" if xl_windowed else "")
                           + ".xlsx",
                           "application/vnd.openxmlformats-officedocument."
                           "spreadsheetml.sheet", key="dlxl", on_click="ignore")
        note("The workbook is built when you click, so the page stays quick. "
             "It opens on a two-page executive summary for the CIO, printable "
             "as is, then an About sheet indexing every table, then about a "
             "dozen sheets grouped by module -- small tables stacked under a "
             "title, daily series side by side on their dates: statistics, "
             "trailing periods, calendar years, "
             "drawdowns, monthly returns and the daily series; current and "
             "historical holdings, target weights, the trade log and share "
             "counts; signals; attribution by security, class and period; "
             "the full tax analysis; walk-forward, in/out-of-sample, cost "
             "sensitivity and stress test periods; returns in every market "
             "regime; the parameter surface, "
             "trading-day sweep and Monte Carlo when run; and prices, "
             "imported series and data diagnostics, plus the settings these "
             "figures depend on.")
    except Exception as exc:
        st.markdown(f'<div class="flag">Excel export unavailable: {exc}</div>',
                    unsafe_allow_html=True)

    st.markdown(
        f'<div class="note" style="margin-top:1.5rem;">Run on {run["stamp"]} \u00b7 '
        f'execution lag {rcfg.engine.execution_lag}d \u00b7 '
        f'{REBALANCE_RULES[rcfg.engine.rebalance].lower()} \u00b7 '
        f'{rcfg.costs.commission_bps + rcfg.costs.slippage_bps:.0f} bps of '
        f'costs per trade.</div>', unsafe_allow_html=True)

# ----------------------- DIVERSIFICATION --------------------------------
# Which holdings and strategies are distinct bets (qbt/clustering.py).
with tabs[10]:
    _dv_r, _dv_b, _dv_bl, _dv_def = CLUI.backtest_streams(run)
    CLUI.render(_dv_r, "btdiv", bench=_dv_b, bench_label=_dv_bl, default=_dv_def,
                source_note="Holdings are measured on price returns (dividends "
                            "not included); strategies and the benchmark on "
                            "their total returns from the backtest.")
