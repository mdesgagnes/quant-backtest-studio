"""Streamlit page for the Security review. Thin by design: it collects the
inputs, calls `engine.run_many` / `engine.sweep`, and renders
`report.all_sections` (the same tables the Excel export writes). No
calculation lives here.

The page answers one question: what does adding this security (or return
stream) do to a portfolio? The portfolio can be a benchmark ticker, a blend
of tickers, an uploaded portfolio return stream or an investor profile; the
summary comes first and every detail table sits behind "Details".
"""
from __future__ import annotations

import io
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from .. import returns_input as RI
from ..brand import BRAND, RED
from . import config as CF
from . import engine as E
from . import export as X
from . import onepager as OP
from . import onepager_pptx as PX
from . import portfolio as P
from . import report as RP
from .bundle import load_bundle, load_macro, with_streams

# Red, then the sand / gold family: no blue (house colour scheme).
PALETTE = [RED, "#C9B896", "#D08C4E", "#EFE9DE", "#9A9389", "#B01419", "#CBBFA8", "#8C6D4F"]
BASE_KINDS = ["Benchmark", "Blend", "Uploaded portfolio", "Investor profile"]
NO_OBJECTIVE = "(none)"
FUND_ALL, FUND_PICK = "Every holding, pro rata", "Chosen holdings"
FUND_SPLIT = "Split between bonds and equities"
FUND_GROUP = {"bonds": "Bonds", "equities": "Equities"}
BENCH_MODES = ["The portfolio (default)", "Each security's sleeve benchmark", "A ticker"]


@st.cache_resource(show_spinner=False)
def _config() -> CF.AllConfig:
    return CF.load_all()


# The equity sleeve mix chosen in the sidebar (block key -> share). Kept in
# its own session key so it survives switching the portfolio kind away from
# "Investor profile" and back.
EQ_MIX_KEY = "sr_eq_mix"


def _eq_mix_from_state(cfg: CF.AllConfig) -> Optional[Dict[str, float]]:
    """The mix in the sidebar widgets (or the last one saved), as shares
    summing to 1; None when it is the configured default or adds to 0."""
    saved = st.session_state.get(EQ_MIX_KEY) or {}
    raw = {k: float(st.session_state.get(f"sr_eqmix_{k}",
                                         saved.get(k, cfg.profiles.equity_mix.get(k, 0.0)) * 100))
           for k in cfg.profiles.equity_blocks()}
    tot = sum(raw.values())
    if tot <= 0:
        return None
    mix = {k: v / tot for k, v in raw.items() if v > 0}
    same = (set(mix) == set(cfg.profiles.equity_mix)
            and all(abs(mix[k] - cfg.profiles.equity_mix[k]) < 1e-9 for k in mix))
    return None if same else mix


def _mix_key(mix: Optional[Dict[str, float]]) -> Optional[tuple]:
    return tuple(sorted((k, round(v, 10)) for k, v in mix.items())) if mix else None


def _active_config(mix_key: Optional[tuple] = None) -> CF.AllConfig:
    """The configuration with the sidebar's equity sleeve mix applied to the
    preset profiles."""
    return _config().with_equity_mix(dict(mix_key) if mix_key else None)


def _reset_eq_mix() -> None:
    st.session_state.pop(EQ_MIX_KEY, None)
    for k in _config().profiles.equity_blocks():
        st.session_state.pop(f"sr_eqmix_{k}", None)


def _eq_mix_editor(sb, cfg: CF.AllConfig) -> None:
    """Sidebar: the equity sleeve shares every preset profile uses."""
    base = _config().profiles
    saved = st.session_state.get(EQ_MIX_KEY) or {}
    changed = bool(_eq_mix_from_state(_config()))
    with sb.expander("Equity sleeve mix" + (" (changed)" if changed else ""), expanded=changed):
        st.caption("How each profile's equity share is split. Firm default: "
                   + base.describe_equity_mix() + ". Applies to every preset profile "
                   "(and the profile sweep) for this review only.")
        vals = {}
        for k, blk in base.equity_blocks().items():
            vals[k] = st.number_input(f"{blk.label} ({blk.ticker}), %", 0.0, 100.0,
                                      float(saved.get(k, base.equity_mix.get(k, 0.0))) * 100,
                                      5.0, key=f"sr_eqmix_{k}")
        tot = sum(vals.values())
        if tot <= 0:
            st.warning("The equity mix adds to 0%: the firm default is used.")
        elif abs(tot - 100) > 1e-6:
            st.warning(f"The equity mix adds to {tot:.1f}%, not 100%: each share is scaled "
                       f"by 100 / {tot:.1f}.")
        if tot > 0:
            st.session_state[EQ_MIX_KEY] = {k: v / tot for k, v in vals.items()}
        st.button("Reset to firm default", key="sr_eqmix_reset", on_click=_reset_eq_mix,
                  disabled=not changed)


@st.cache_resource(show_spinner="Loading T-bill, CPI and factor data…", ttl=6 * 3600)
def _macro():
    return load_macro(_config())


@st.cache_resource(show_spinner="Loading prices (cached on disk after the first run)…", ttl=6 * 3600,
                   max_entries=8)
def _bundle(tickers: tuple, mix_key: Optional[tuple] = None):
    """Prices for exactly the tickers a run needs (the securities, the
    portfolio's holdings, and the benchmark, factor, regime and FX series),
    not the whole universe. `mix_key`: the equity sleeve mix, which the
    equity / bond regimes (built from the 100% profiles) depend on."""
    cfg = _active_config(mix_key)
    b = load_bundle(cfg, list(tickers), macro_data=_macro())
    return b, E.regime_labels(cfg, b)


# ----------------------------------------------------------------------
# Formatting
# ----------------------------------------------------------------------
_PY = {RP.PCT: "{:.2%}", RP.PTS: "{:+.2%}", RP.RATIO: "{:.2f}", RP.INT: "{:.0f}",
       RP.MONEY: "{:,.0f}"}


def _text(df: pd.DataFrame) -> pd.DataFrame:
    """The numbers of a report table as the text the workbook shows."""
    out = df.astype(object).copy()
    col_fmt = df.attrs.get("col_fmt") or {}
    row_fmt = df.attrs.get("row_fmt")

    def f(v, fmt):
        if isinstance(v, (int, float, np.floating)) and not isinstance(v, bool):
            return "n/a" if v != v else _PY.get(fmt, "{:.4g}").format(v)
        return v

    if row_fmt:
        cols = [df.columns[i - 1] for i in (df.attrs.get("fmt_cols") or range(2, df.shape[1] + 1))]
        for i, fmt in enumerate(row_fmt):
            for c in cols:
                out.iat[i, df.columns.get_loc(c)] = f(df.iat[i, df.columns.get_loc(c)], fmt)
    for c in df.columns:
        if c in col_fmt or (not row_fmt and pd.api.types.is_float_dtype(df[c])):
            out[c] = [f(v, col_fmt.get(c, RP.RATIO)) for v in df[c]]
    return out.astype(object).where(out.notna(), "")


# Colours of the Backtest's tables (gain / loss / faint), from the brand file.
_GOOD, _BAD, _DIM = BRAND["gain"], BRAND["loss"], BRAND["faint"]
# A rise in these is bad for the investor; everything else, a rise is good.
_LOWER_IS_BETTER = ("volatility", "ulcer", "cvar", "var 95", "tracking error", "underwater",
                    "downside capture", "probability", "depletion", "mer")


def _lower_better(name: str) -> bool:
    n = str(name).lower()
    return any(w in n for w in _LOWER_IS_BETTER)


def _tone(v, lower_better: bool) -> str:
    """Teal when the figure helps the investor, rust when it hurts; works on
    the formatted text ("+0.42%", "-0.60%")."""
    t = str(v).strip()
    if t in ("", "n/a", "nan", "None"):
        return f"color:{_DIM}"
    try:
        x = float(t.replace("%", "").replace(",", "").replace("+", ""))
    except ValueError:
        return ""
    if abs(x) < 1e-12:
        return f"color:{_DIM}"
    good = (x < 0) if lower_better else (x > 0)
    return f"color:{_GOOD if good else _BAD}"


def _is_change(col: str) -> bool:
    c = str(col)
    return c.startswith(("Change in", "Excess return")) or c == "Change"


def _styled(df: pd.DataFrame):
    """The table as the workbook shows it, coloured the way the Backtest
    colours its tables: every change is teal when it helps the investor and
    rust when it hurts (a fall in volatility is teal, a fall in return rust)."""
    txt = _text(df)
    sty = txt.style
    if df.attrs.get("row_fmt") and "Change" in txt.columns:
        names = txt.iloc[:, 0].astype(str).tolist()
        sty = sty.apply(lambda col: [_tone(v, _lower_better(n)) for v, n in zip(col, names)],
                        subset=["Change"])
    for c in txt.columns:
        if _is_change(c) and c != "Change":
            lb = _lower_better(c)
            sty = sty.map(lambda v, lb=lb: _tone(v, lb), subset=[c])
    first = txt.columns[0] if len(txt.columns) else None
    if first is not None and first in ("Security", "Candidate", "Portfolio", "Measure"):
        sty = sty.set_properties(subset=[first], **{"font-weight": "600"})
    return sty


def _show(secs: List[RP.Section]) -> None:
    for _, title, df, note in secs:
        if df is None or df.empty:
            continue
        st.markdown(f'<div class="eyebrow">{title}</div>', unsafe_allow_html=True)
        st.dataframe(_styled(df), hide_index=True, width="stretch")
        if note:
            st.caption(note)


def _fig(height=340, title="") -> go.Figure:
    fig = go.Figure()
    fig.update_layout(template="plotly_dark", height=height, title=title,
                      paper_bgcolor=BRAND["bg"], plot_bgcolor=BRAND["bg"],
                      font=dict(color=BRAND["text"], size=11),
                      margin=dict(l=40, r=20, t=40 if title else 10, b=30),
                      legend=dict(orientation="h", y=-0.15))
    return fig


# ----------------------------------------------------------------------
# Inputs
# ----------------------------------------------------------------------
def _parse_weights(text: str) -> Dict[str, float]:
    out = {}
    for line in text.replace(";", "\n").splitlines():
        parts = line.replace(",", " ").replace(":", " ").replace("\t", " ").split()
        if len(parts) >= 2:
            try:
                w = float(parts[1].rstrip("%"))
            except ValueError:
                continue
            out[parts[0].upper()] = w / 100 if parts[1].endswith("%") or w > 1.0 else w
    return out


def _weights_file(up) -> Dict[str, float]:
    raw = up.getvalue()
    df = (pd.read_excel(io.BytesIO(raw)) if up.name.lower().endswith((".xlsx", ".xls"))
          else pd.read_csv(io.BytesIO(raw)))
    df = df.iloc[:, :2].dropna()
    w = {str(t).strip().upper(): float(x) for t, x in zip(df.iloc[:, 0], df.iloc[:, 1])}
    if sum(w.values()) > 1.5:          # given in percent
        w = {t: x / 100 for t, x in w.items()}
    return w


def _streams(up) -> Tuple[Dict[str, pd.Series], List[str]]:
    """Monthly return streams from an uploaded file: one per numeric column.
    Daily or weekly returns are compounded to calendar months."""
    raw, meta = RI.load_return_stream(up.getvalue(), up.name)
    df, rep = RI.prepare_returns(raw, "auto", meta)
    msgs = list(rep.warnings)
    out = {}
    for c in df.columns:
        s = df[c].dropna()
        if rep.frequency != "monthly":
            s = RI.compound_to(s.to_frame(), "Monthly").iloc[:, 0]
            msgs.append(f"{c}: {rep.frequency} returns compounded to months.")
        out[str(c).strip().upper()] = s
    return out, msgs


def _ticker_list(text: str) -> List[str]:
    return [t.strip().upper() for t in text.replace(";", ",").replace(" ", ",").split(",") if t.strip()]


def _request_words(cands, bases, mode, weight, holding, fund_from, ok, cfg) -> str:
    """The request in one plain sentence, so the sidebar reads top to bottom."""
    if not cands or not bases:
        return "Pick at least one security and one portfolio."
    who = ", ".join(cands[:6]) + (f" and {len(cands) - 6} more" if len(cands) > 6 else "")
    where = "; ".join(p.describe() for p in bases[:3]) + (f" and {len(bases) - 3} more"
                                                         if len(bases) > 3 else "")
    if mode != "Add":
        what = f"Replace {holding} with {who} in {where}."
    else:
        plan = E.funding_plan(cfg, bases[0], fund_from) if fund_from else None
        how = E.funding_label(fund_from, None, plan, weight) if fund_from else "funded pro rata"
        what = f"Add {weight:.0%} of {who} to {where}, {how}."
    judge = (" Judge it on: " + cfg.objectives.objectives[ok].label + "."
             if ok != NO_OBJECTIVE else " No objective: the facts only.")
    return what + judge


def _funding_preview(cfg, base: CF.Profile, weight: float, fund_from) -> None:
    """The holdings that change, before the run: 'XBB.TO 40.0% → 37.0%'."""
    sb = st.sidebar
    try:
        plan = E.funding_plan(cfg, base, fund_from)
        if not plan or any(not p["holdings"] for p in plan if p["share"] > 0):
            return
        new = P.split_fund_weights(base.weights, "(new)", weight, [(p["holdings"], p["share"]) for p in plan])
    except (ValueError, KeyError, CF.ConfigError) as exc:
        sb.warning(str(exc))
        return
    sb.caption(" · ".join(f"{t} {w:.1%} → {new.get(t, 0.0):.1%}"
                          for t, w in base.weights.items() if abs(new.get(t, 0.0) - w) > 1e-9))


def _sidebar(cfg: CF.AllConfig):
    sb = st.sidebar
    uploads: Dict[str, pd.Series] = {}
    msgs: List[str] = []

    # 1. What to analyse ------------------------------------------------
    sb.markdown('<div class="eyebrow">1. Securities to analyse</div>', unsafe_allow_html=True)
    sleeves = cfg.universe.sleeves
    universe = cfg.universe.all_tickers()
    st.session_state.setdefault("sr_cands", ["USMV"])
    with sb.expander("Pick a whole sleeve"):
        fill = st.selectbox("Sleeve", ["(keep my picks)"] + list(sleeves),
                            format_func=lambda k: sleeves[k].label if k in sleeves else k, key="sr_fill")
    if fill != st.session_state.get("_sr_fill_applied"):
        st.session_state["_sr_fill_applied"] = fill
        if fill in sleeves:
            st.session_state["sr_cands"] = list(sleeves[fill].tickers)
    extra_now = [t for t in st.session_state["sr_cands"] if t not in universe]
    cands = sb.multiselect("From the universe", universe + extra_now, key="sr_cands",
                           format_func=lambda t: f"{t} ({cfg.universe.sleeve_of(t).label})"
                           if cfg.universe.sleeve_of(t) else t)
    typed = sb.text_input("Or type tickers", "", key="sr_typed",
                          help="Any Yahoo Finance symbol, comma-separated: .TO for Toronto listings.")
    cands = list(dict.fromkeys(cands + _ticker_list(typed)))
    up_c = sb.file_uploader("Or upload return streams (CSV or Excel)", type=["csv", "xlsx", "xls"],
                            key="sr_cand_file",
                            help="A date column and one column of returns per stream; each column "
                                 "is analysed as a security.")
    if up_c is not None:
        try:
            s, m = _streams(up_c)
            uploads.update(s)
            msgs += m
            cands += [k for k in s if k not in cands]
        except Exception as exc:
            sb.error(f"Could not read the returns file: {exc}")

    # 2. What to add it to ------------------------------------------------
    sb.markdown('<div class="eyebrow">2. Add it to</div>', unsafe_allow_html=True)
    kind = sb.radio("Portfolio", BASE_KINDS, key="sr_kind", horizontal=False,
                    captions=["One or more tickers, each compared separately",
                              "Tickers and weights", "Your portfolio's own return history",
                              "The firm's preset profiles"])
    bases: List[CF.Profile] = []
    presets = list(cfg.profiles.profiles)
    if kind == "Benchmark":
        picks = sb.multiselect("Benchmark(s)", universe, default=["XIC.TO"], key="sr_bench_pick")
        picks = list(dict.fromkeys(picks + _ticker_list(sb.text_input("Or type tickers", "",
                                                                      key="sr_bench_typed"))))
        bases = [CF.custom_profile(t, {t: 1.0}) for t in picks]
    elif kind == "Blend":
        how = sb.radio("Weights from", ["Type them", "Upload a file"], horizontal=True, key="sr_cust_how")
        w: Dict[str, float] = {}
        if how == "Type them":
            w = _parse_weights(sb.text_area("One holding per line: ticker weight",
                                            "XIC.TO 30\nVFV.TO 30\nXBB.TO 40",
                                            key="sr_cust_txt", height=110))
        else:
            up = sb.file_uploader("CSV or Excel: ticker, weight", type=["csv", "xlsx", "xls"],
                                  key="sr_cust_file")
            if up is not None:
                try:
                    w = _weights_file(up)
                except Exception as exc:
                    sb.error(f"Could not read the file: {exc}")
        name = sb.text_input("Name", "My blend", key="sr_cust_name")
        try:
            p = CF.custom_profile(name, w)
            sb.caption(" · ".join(f"{t} {x:.0%}" for t, x in p.weights.items()))
            if sb.button("Save as a profile", key="sr_cust_save"):
                path = CF.save_custom_profile(p)
                _config.clear()
                sb.success(f"Saved to {path}.")
            bases = [p]
        except CF.ConfigError as exc:
            sb.warning(str(exc))
    elif kind == "Uploaded portfolio":
        up_b = sb.file_uploader("Portfolio returns (CSV or Excel)", type=["csv", "xlsx", "xls"],
                                key="sr_base_file",
                                help="A date column and one column of returns per portfolio; each "
                                     "column is compared separately.")
        if up_b is not None:
            try:
                s, m = _streams(up_b)
                uploads.update(s)
                msgs += m
                bases = [CF.custom_profile(k, {k: 1.0}) for k in s]
            except Exception as exc:
                sb.error(f"Could not read the returns file: {exc}")
    else:
        keys = sb.multiselect("Profile(s)", presets, default=["balanced"] if "balanced" in presets else [],
                              format_func=lambda k: cfg.profiles.profiles[k].describe(), key="sr_profiles")
        _eq_mix_editor(sb, cfg)
        bases = [cfg.profiles.profiles[k] for k in keys]

    # 3. How much ---------------------------------------------------------
    sb.markdown('<div class="eyebrow">3. How much</div>', unsafe_allow_html=True)
    can_replace = len(bases) == 1 and len(bases[0].weights) > 1
    mode = sb.radio("Change", ["Add", "Replace a holding"] if can_replace else ["Add"],
                    horizontal=True, key="sr_mode")
    weight, holding, fund_from = None, None, None
    if mode == "Add":
        weight = sb.slider("Add weight (% of the portfolio)", 1, 40,
                           int(round(cfg.objectives.add_weight * 100)), key="sr_w") / 100
        classes = {E.asset_class(cfg, t) for p in bases for t in p.weights}
        groups = [g for g in ("bonds", "equities") if E.GROUPS[g] in classes]
        opts = [FUND_ALL] + [FUND_GROUP[g] for g in groups]
        if len(groups) == 2:
            opts.append(FUND_SPLIT)
        if len(bases) == 1 and len(bases[0].weights) > 1:
            opts.append(FUND_PICK)
        how = sb.selectbox("Funded from", opts, key="sr_fund",
                           help="Every holding, pro rata: each holding gives up the same share. "
                                "Bonds / equities: only that part of the portfolio is reduced, pro "
                                "rata within it. Split: you set how much of the add weight each "
                                "side pays (e.g. 6% gold, half from bonds and half from equities), "
                                "whatever the portfolio's own split. Chosen holdings: only those.")
        if how == FUND_PICK:
            fund_from = sb.multiselect("Holdings to reduce", list(bases[0].weights), key="sr_fund_pick",
                                       format_func=lambda t: f"{t} ({bases[0].weights[t]:.0%})") or None
        elif how == FUND_SPLIT:
            b0 = bases[0]
            own = sum(w for t, w in b0.weights.items() if E.asset_class(cfg, t) == "bond")
            pb = sb.number_input("Share paid by bonds (%)", 0, 100, int(round(own * 100 / 5) * 5),
                                 step=5, key="sr_fund_split",
                                 help="The rest is paid by equities. The default is the portfolio's "
                                      "own bond share (pro rata between the two).")
            sb.caption(f"Bonds pay {pb / 100 * weight:.1%} of the portfolio, equities "
                       f"{(100 - pb) / 100 * weight:.1%}.")
            fund_from = {"bonds": pb, "equities": 100 - pb}
        elif how != FUND_ALL:
            fund_from = [next(g for g, lab in FUND_GROUP.items() if lab == how)]
        if fund_from and len(bases) == 1:
            _funding_preview(cfg, bases[0], weight, fund_from)
    else:
        hs = list(bases[0].weights)
        holding = sb.selectbox("Holding to replace", hs, key="sr_hold",
                               format_func=lambda t: f"{t} ({bases[0].weights[t]:.0%})")

    # 4. Objective (optional) ----------------------------------------------
    sb.markdown('<div class="eyebrow">4. Objective (optional)</div>', unsafe_allow_html=True)
    objs = [NO_OBJECTIVE] + list(cfg.objectives.objectives)
    ok = sb.selectbox("Judge it against", objs, key="sr_obj",
                      format_func=lambda k: "None: just show what changes" if k == NO_OBJECTIVE
                      else cfg.objectives.objectives[k].label)
    if ok != NO_OBJECTIVE:
        sb.caption(cfg.objectives.objectives[ok].description + " Adds a verdict to each result.")

    with sb.expander("Advanced"):
        reb = st.selectbox("Rebalancing", ["(each portfolio's own)"] + list(CF.REBALANCE_OPTIONS),
                           key="sr_reb", help="Blends, benchmarks and uploads default to quarterly.")
        align = st.radio("Analysis period", ["common", "each"], key="sr_align",
                         format_func=lambda a: "Common to all securities" if a == "common"
                         else "Each security's own history",
                         help="Common: every security is judged on the same months (fair "
                              "comparison). Each: a long-history security keeps its full record.")
        currency = st.radio("Uploaded returns are in", ["CAD", "USD"], horizontal=True, key="sr_ccy")
        bmode = st.radio("Benchmark for the relative statistics", BENCH_MODES, key="sr_bench_mode",
                         help="Capture, tracking error, beta, factor regression and the Fund Review "
                              "comparison. Default: the portfolio the security is added to, so "
                              "every figure is measured against the same thing.")
        bench = None
        if bmode == BENCH_MODES[1]:
            bench = "sleeve"
        elif bmode == BENCH_MODES[2]:
            bench = st.text_input("Ticker", "", key="sr_bench").strip().upper() or None
        sweep_on = st.checkbox("Also run a profile sweep", key="sr_sweep_on",
                               help="The first security across all 7 preset profiles.")
    for m in msgs:
        sb.caption(m)
    sb.markdown('<div class="eyebrow">Your request</div>', unsafe_allow_html=True)
    sb.caption(_request_words(cands, bases, mode, weight, holding, fund_from, ok, cfg))
    run = sb.button("Run", type="primary", width="stretch", key="sr_run")
    return dict(bases=bases, kind=kind, rebalance=None if reb.startswith("(") else reb,
                objective=None if ok == NO_OBJECTIVE else ok, candidates=cands, uploads=uploads,
                currency=currency, benchmark=bench, mode="add" if mode == "Add" else "replace",
                weight=weight, holding=holding, fund_from=fund_from, alignment=align,
                sweep=sweep_on, eq_mix=_mix_key(_eq_mix_from_state(_config())), run=run)


# ----------------------------------------------------------------------
# Results
# ----------------------------------------------------------------------
def _charts(rvs: List[E.Review]) -> None:
    pairs = [(rv, c) for rv in rvs for c in rv.results]
    if not pairs:
        return
    if len(rvs) == 1 and len(pairs) <= 5:
        chosen = pairs
    else:
        lab = {f"{c} added to {RP.base_label(rv)}": (rv, c) for rv, c in pairs}
        pick = st.selectbox("Chart", list(lab), key="sr_chart_pick")
        chosen = [lab[pick]]
    fig = _fig(340, "Growth of 1 (CAD)")
    fig2 = _fig(260, "Drawdown")
    seen = set()
    for i, (rv, c) in enumerate(chosen):
        r = rv.results[c]
        base = r.series["Portfolio without"].dropna()
        if id(rv) not in seen:
            seen.add(id(rv))
            eq = (1 + base).cumprod()
            name = RP.base_label(rv)
            fig.add_scatter(x=eq.index, y=eq, name=name, line=dict(color=BRAND["muted"], width=2, dash="dot"))
            fig2.add_scatter(x=eq.index, y=eq / eq.cummax() - 1, name=name,
                             line=dict(color=BRAND["muted"], dash="dot"))
        e = (1 + r.series["Portfolio with"].dropna()).cumprod()
        lbl = f"with {c}" if len(rvs) == 1 else f"{RP.base_label(rv)} with {c}"
        fig.add_scatter(x=e.index, y=e, name=lbl, line=dict(color=PALETTE[i % len(PALETTE)], width=1.8))
        fig2.add_scatter(x=e.index, y=e / e.cummax() - 1, name=lbl,
                         line=dict(color=PALETTE[i % len(PALETTE)], width=1.4))
    fig2.update_yaxes(tickformat=".0%")
    c1, c2 = st.columns([3, 2])
    c1.plotly_chart(fig, width="stretch")
    c2.plotly_chart(fig2, width="stretch")


def _detail_charts(rv: E.Review) -> None:
    fig = _fig(320, "Stress windows: change in portfolio return")
    for i, (c, r) in enumerate(rv.results.items()):
        t = r.stress
        ok = t[t["Status"] == "ok"] if "Status" in t else t
        if len(ok):
            fig.add_bar(x=ok["Window"], y=ok["Change in portfolio return"], name=c,
                        marker_color=PALETTE[i % len(PALETTE)])
    fig.update_yaxes(tickformat=".1%")
    st.plotly_chart(fig, width="stretch")
    obj = _config().objectives.objectives[rv.objective_key]
    if rv.objective_chosen and obj.rolling_metric:
        fig = _fig(300, f"Rolling 36-month {obj.rolling_metric} (with minus without)")
        for i, (c, r) in enumerate(rv.results.items()):
            s = r.rolling.get(obj.rolling_metric, {}).get("series")
            if s is not None and len(s):
                fig.add_scatter(x=s.index, y=s, name=c, line=dict(color=PALETTE[i % len(PALETTE)]))
        st.plotly_chart(fig, width="stretch")


def _run(inp, cfg):
    if not inp["bases"]:
        st.error("Choose the portfolio to add the securities to.")
        st.stop()
    if not inp["candidates"]:
        st.error("Pick at least one security.")
        st.stop()
    uploads = inp["uploads"]
    tickers = [t for t in inp["candidates"] if t not in uploads]
    extra = [t for p in inp["bases"] for t in p.weights if t not in uploads]
    if inp["benchmark"] and inp["benchmark"] != "sleeve":
        extra.append(inp["benchmark"])
    st.session_state["sr_ctx"] = {"tickers": tuple(sorted(set(tickers + extra))), "uploads": uploads,
                                  "currency": inp["currency"], "eq_mix": inp["eq_mix"]}
    try:
        b, reg = _bundle(tuple(sorted(set(tickers + extra))), inp["eq_mix"])
        b = with_streams(b, uploads, inp["currency"])
        bases = [p if p.custom else p.key for p in inp["bases"]]
        req = E.Request(bases[0], inp["objective"], inp["candidates"], inp["benchmark"], inp["mode"],
                        inp["weight"], inp["holding"], inp["rebalance"], inp["alignment"],
                        fund_from=inp["fund_from"])
        with st.spinner("Running…"):
            rvs = E.run_many(req, bases, cfg, b, reg)
            first = next((c for rv in rvs for c in rv.results), None)
            sw = (E.sweep(cfg, b, first, inp["objective"] or next(iter(cfg.objectives.objectives)),
                          inp["mode"], inp["weight"], inp["holding"], reg,
                          fund_from=_sweepable(inp["fund_from"]))
                  if inp["sweep"] and first else None)
    except (CF.ConfigError, KeyError, ValueError) as exc:
        st.error(str(exc))
        st.stop()
    st.session_state["sr_result"] = (rvs, sw)


def _sweepable(fund_from):
    """Funding that means something in every preset profile: groups and
    splits between groups carry over; named holdings do not."""
    if isinstance(fund_from, dict):
        return fund_from if all(k in E.GROUPS for k in fund_from) else None
    return [f for f in (fund_from or []) if f in E.GROUPS] or None


def _deferred(build):
    """Builds the workbook only when the button is clicked (as the Backtest
    does); a failure gives a one-line workbook saying why, never a broken
    download."""
    def _make():
        try:
            return build()
        except Exception as exc:
            buf = io.BytesIO()
            pd.DataFrame({"The workbook could not be built": [str(exc)]}).to_excel(buf, index=False)
            return buf.getvalue()
    return _make


def _downloads(rvs, cfg, sw, pairs) -> None:
    if not pairs:
        return
    focus = pairs[0]
    c1, c2 = st.columns([2, 3])
    if len(pairs) > 1:
        lab = {f"{c} added to {RP.base_label(rv)}": (rv, c) for rv, c in pairs}
        focus = lab[c2.selectbox("Report on", list(lab), key="sr_report_focus",
                                 help="The executive summary and performance sheets are for this "
                                      "result; every result's tables follow.")]
    rv, c = focus
    name = "".join(ch if ch.isalnum() else "_" for ch in f"{c}_in_{RP.base_label(rv)}")[:60]
    c1.download_button("Full report (Excel)",
                       _deferred(lambda _r=rvs, _f=focus, _s=sw: X.full_report(_r, cfg, _f, _s)),
                       f"security_review_{name}.xlsx",
                       "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                       key="sr_xlsx", on_click="ignore", type="primary")
    st.caption("The workbook opens on a two-page executive summary, then an About sheet indexing "
               "every table: statistics, CIPM appraisal, trailing periods, calendar years, "
               "drawdowns, monthly returns and the performance analysis of the portfolio with the "
               "security against the portfolio without it, followed by every table on this page.")


HOW_IT_WORKS = """
<b>1. Securities.</b> The tickers or return streams you want to judge.<br>
<b>2. Portfolio.</b> What you would add them to: a benchmark, a blend, your portfolio's returns or a
profile. It is also the benchmark every comparison is made against.<br>
<b>3. Two portfolios.</b> For each security the review builds the portfolio <i>without</i> it and
<i>with</i> it: the add weight is funded pro rata, from bonds or equities, from a split between them,
or from chosen holdings (or one holding is replaced). Both are rebalanced the same way.<br>
<b>4. Same months, same measures.</b> Both are measured over the same months with the Backtest's own
statistics (CIPM): return, volatility, drawdown, Sharpe, costs and yield. The difference is the answer.<br>
<b>5. Checks.</b> Stress windows, market regimes, rolling windows and other add weights show whether
the result holds; the caveats list what limits it.<br>
<b>6. Verdict (optional).</b> With an objective, the measures are scored into Add / Consider /
Do not add, with a confidence level.
"""

TAB_PURPOSE = {
    "Scenarios": "How the portfolio did with and without the security in each historical stress window.",
    "Regimes": "Annualised returns in each market regime (rising yields, high inflation, equity bear...).",
    "Portfolio Impact": "Every measure with and without, the risk-of-ruin simulation and the target weights.",
    "Diversification": "How the securities move with each other and with the portfolio, including in its "
                       "worst months.",
    "Factor Exposures": "Which style tilts (size, value, momentum, quality, low volatility) explain each "
                        "security's returns.",
    "Fund Review": "Each security on its own, next to the portfolio, with fund costs and liquidity.",
    "Relative to Benchmark": "Each security against the benchmark: excess return, tracking error, "
                             "capture, beta.",
    "Robustness": "Whether the result holds over rolling 36-month windows and other add weights, and the "
                  "data caveats.",
    "Verdict": "How each security scores on every objective, and the rationale.",
    "Ranking": "The ranking for the chosen objective and its score breakdown.",
    "Profile Sweep": "The first security across every preset profile.",
    "Charts": "Stress-window and rolling charts, with the monthly series used.",
    "Methodology": "Data sources, period, assumptions and definitions.",
}


def _signature(inp) -> str:
    """What the result depends on, to tell when the sidebar no longer matches it."""
    d = {k: v for k, v in inp.items() if k not in ("run", "bases", "uploads")}
    d["bases"] = [(p.label, tuple(sorted(p.weights.items())), p.rebalance) for p in inp["bases"]]
    d["uploads"] = [(k, len(v), round(float(v.sum()), 10)) for k, v in inp["uploads"].items()]
    return repr(d)


def _step(n: int, title: str, why: str = "") -> None:
    st.markdown(f'<div class="eyebrow">{n} · {title}</div>', unsafe_allow_html=True)
    if why:
        st.caption(why)


def _request_strip(rvs: List[E.Review]) -> None:
    rv0 = rvs[0]
    cands = list(dict.fromkeys(c for rv in rvs for c in list(rv.results) + list(rv.skipped)))
    bench = rv0.request.benchmark
    items = [("Securities", ", ".join(cands)),
             ("Added to", "; ".join(RP.base_label(rv) for rv in rvs)),
             ("Change", RP.change_label(rv0) if rv0.request.mode == "replace" else f"{rv0.weight:.0%}"),
             ("Paid for by", re.sub(r"^(funded |taken )", "", RP.fund_text(rv0))
              if rv0.request.mode == "add" else "the replaced holding"),
             ("Objective", rv0.objective_label if rv0.objective_chosen else "none (facts only)"),
             ("Benchmark", "the portfolio" if not bench else "sleeve benchmarks" if bench == "sleeve"
              else bench),
             ("Period", rv0.period),
             ("Rebalancing", rv0.request.rebalance or rv0.profile.rebalance)]
    if not rv0.profile.custom and rv0.profile.equity:
        items.append(("Equity mix", _active_config(
            (st.session_state.get("sr_ctx") or {}).get("eq_mix")).profiles.describe_equity_mix()))
    st.markdown('<div class="runbar"><span class="lead">Your request</span>'
                + "".join(f'<span class="item">{k} <b>{v}</b></span>' for k, v in items)
                + "</div>", unsafe_allow_html=True)


# ----------------------------------------------------------------------
# The verdict and the one-page summary (qbt/security_review/onepager.py)
# ----------------------------------------------------------------------
_VERDICT_COLOUR = {"add": BRAND["gain"], "consider": "#C9B896", "not": RED}


def _ctx_bundle():
    """The bundle of the last run (cached prices plus uploaded streams)."""
    ctx = st.session_state.get("sr_ctx")
    if not ctx:
        return None, None
    b, reg = _bundle(ctx["tickers"], ctx.get("eq_mix"))
    return with_streams(b, ctx["uploads"], ctx["currency"]), reg


def _profile_arg(rv: E.Review):
    return rv.profile if rv.profile.custom else rv.profile.key


def _verdicts(rvs: List[E.Review], cfg) -> Dict[str, Any]:
    """Same-exposure mix and value added for each security in the first
    portfolio (cheap: one constrained regression each)."""
    key = st.session_state.get("sr_sig")
    cache = st.session_state.get("sr_verdicts")
    if cache and cache[0] == key:
        return cache[1]
    b, _ = _ctx_bundle()
    out: Dict[str, Any] = {}
    if b is not None:
        rv = rvs[0]
        for c in list(rv.results)[:6]:
            try:
                out[c] = OP.verdict_for(cfg, b, _profile_arg(rv), c)
            except (CF.ConfigError, KeyError, ValueError) as exc:
                out[c] = str(exc)
    st.session_state["sr_verdicts"] = (key, out)
    return out


def _verdict_cards(rvs: List[E.Review], cfg) -> None:
    vs = _verdicts(rvs, cfg)
    if not vs:
        return
    cols = st.columns(min(len(vs), 3))
    for i, (c, cv) in enumerate(vs.items()):
        with cols[i % len(cols)]:
            if isinstance(cv, str):
                st.markdown(f'<div class="note"><b>{c}</b>: no verdict ({cv})</div>', unsafe_allow_html=True)
                continue
            va = cv.va
            col = _VERDICT_COLOUR[cv.verdict]
            recent = (f"<br>Last {va['recent_months']} months: <b>{va['alpha_recent']:+.1%}</b> a year "
                      f"(t {va['t_recent']:.2f})" if va.get("recent_months") else "")
            mer = (f"<br>MER {cv.mer:.2%} vs about {cv.mix_mer if cv.mix_mer is not None else 0.001:.2%} "
                   f"for the mix" if cv.mer is not None else "")
            low = (f'<br><span style="color:{RED};">Caution: the mix explains only {cv.mix.r2:.0%} of its '
                   f'moves, so part of the value added may be exposure the basic ETFs miss.</span>'
                   if cv.mix.r2 == cv.mix.r2 and cv.mix.r2 < OP.MIN_R2 else "")
            st.markdown(
                f'<div style="border-top:4px solid {col};background:rgba(255,255,255,.03);'
                f'padding:.7rem .9rem;margin-bottom:.6rem;">'
                f'<div style="font-size:.8rem;opacity:.7;">{c} in {RP.base_label(rvs[0])}</div>'
                f'<div style="font-size:1.5rem;font-weight:700;color:{col};margin:.1rem 0 .3rem;">'
                f'{OP.TXT["en"]["verdict"][cv.verdict]}</div>'
                f'<div style="font-size:.85rem;line-height:1.45;">Behaves like '
                f'<b>{OP.mix_text(cv.mix, "en")}</b> (R² {cv.mix.r2:.2f}).<br>'
                f'Value added against that mix: <b>{va["alpha"]:+.1%}</b> a year, t {va["t"]:.2f} '
                f'(about 2 needed){recent}{mer}{low}</div></div>', unsafe_allow_html=True)
    st.caption("The same-exposure mix is the blend of the portfolio's holdings, the firm's building-block "
               "ETFs and T-bills that "
               "tracks the security most closely (returns-based style analysis). Add needs value added "
               "with t ≥ 2; Consider, positive with t ≥ 1; otherwise the mix does the same job.")


def _grid_table(cv, lang: str = "en") -> "pd.io.formats.style.Styler":
    """The desk's sensitivity layout: one block per statistic, sizes down,
    financing splits across; green helps the client, red hurts; the
    reference cell (10% at 50/50) in bold with a border."""
    rows = OP.sensitivity(cv, lang)
    T = OP.TXT[lang]
    recs, fills, refs = [], [], []
    for r in rows:
        recs.append({T["s_stat"]: r["label"] if r["first"] else "", T["s_size"]: r["size_text"],
                     **{sp: r["cells"][sp]["text"] for sp in OP.SENS_SPLITS}})
        fills.append(["", ""] + [r["cells"][sp]["fill"] for sp in OP.SENS_SPLITS])
        refs.append(["", ""] + ["ref" if r["ref_row"] and sp == OP.REF_SPLIT else "" for sp in OP.SENS_SPLITS])
    df = pd.DataFrame(recs)

    def css(_):
        out = []
        for fr, rr in zip(fills, refs):
            row = []
            for f, rf in zip(fr, rr):
                c = f"background-color:{f};color:#1A1A1A" if f else ""
                if rf:
                    c += ";font-weight:700;border:2px solid #1A1A1A"
                row.append(c)
            out.append(row)
        return pd.DataFrame(out, index=df.index, columns=df.columns)
    return df.style.apply(css, axis=None)


def _one_pager(rvs: List[E.Review], cfg) -> None:
    rv = rvs[0]
    if len(rvs) > 1:
        lab = {RP.base_label(r): r for r in rvs}
        rv = lab[st.selectbox("Portfolio", list(lab), key="sr_op_base")]
    cands = list(rv.results)
    c1, c2, c3 = st.columns([3, 2, 2])
    picks = c1.multiselect("Securities (at most two on the page)", cands, default=cands[:2],
                           max_selections=2, key="sr_op_cands")
    lang = c2.radio("Language", ["fr", "en"], horizontal=True, key="sr_op_lang",
                    format_func=lambda x: "Français" if x == "fr" else "English")
    sizes = c3.multiselect("Sizes", [0.05, 0.10, 0.15, 0.20], default=[0.05, 0.10, 0.15],
                           format_func=lambda x: f"{x:.0%}", key="sr_op_sizes")
    names, mer = {}, {}
    if picks:
        with st.expander("Names and fees shown on the page (optional)"):
            st.caption("Uploaded return streams have no fund data: enter the MER here to show it. "
                       "Leave 0 to use Yahoo's figure (ETFs) or to leave it out.")
            for c in picks:
                a, b_ = st.columns([3, 1])
                names[c] = a.text_input(f"Name for {c}", c, key=f"sr_op_name_{c}")
                m = b_.number_input(f"MER of {c} (%)", 0.0, 5.0, 0.0, 0.01, key=f"sr_op_mer_{c}")
                if m > 0:
                    mer[c] = m / 100
    if st.button("Build the scenario grid and one-page summary", type="primary", key="sr_op_go",
                 disabled=not picks or not sizes):
        b, reg = _ctx_bundle()
        if b is None:
            st.error("Run the review first.")
            return
        with st.spinner(f"{len(picks) * len(sizes) * 6} scenarios, each with the security and its mix…"):
            try:
                op = OP.build(cfg, b, reg, _profile_arg(rv), picks, sorted(sizes),
                              rebalance=rv.request.rebalance, mer=mer, names=names)
            except (CF.ConfigError, KeyError, ValueError) as exc:
                st.error(str(exc))
                return
        st.session_state["sr_op"] = (st.session_state.get("sr_sig"), op)
    res = st.session_state.get("sr_op")
    if not res:
        return
    if res[0] != st.session_state.get("sr_sig"):
        st.caption("This summary was built for an earlier run; build it again to update it.")
    op = res[1]
    for n in op.notes:
        st.warning(n)
    for cv in op.candidates:
        st.markdown(f"**{cv.name}** · {OP.TXT['en']['verdict'][cv.verdict]} · grid period {cv.grid_period}")
        st.dataframe(_grid_table(cv), hide_index=True, width="stretch", height=37 * 13 + 3,
                     column_config={OP.TXT["en"]["s_stat"]: st.column_config.TextColumn(width="large"),
                                    OP.TXT["en"]["s_size"]: st.column_config.TextColumn(width="small")})
        g = cv.grid[cv.grid["feasible"]]
        if len(g):
            st.caption(f"Change against the portfolio without the fund. Green helps the client, red hurts; "
                       f"bold: the reference scenario (10% financed 50/50). Replacing {cv.name} with its "
                       f"mix in the same cell changes return by {g['edge_cagr'].min() * 100:+.2f} to "
                       f"{g['edge_cagr'].max() * 100:+.2f} pts a year: that is all the fund itself adds. "
                       f"Beta-neutral financing is in the Excel grid.")
    stem = "_".join(cv.ticker for cv in op.candidates) or "review"
    stem = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in stem)
    d1, d3, d2 = st.columns(3)
    d3.download_button("Presentation (PowerPoint)", _deferred(lambda _o=op, _l=lang: PX.pptx(_o, _l)),
                       f"{stem}_{'presentation' if lang == 'en' else 'presentation_fr'}.pptx",
                       "application/vnd.openxmlformats-officedocument.presentationml.presentation",
                       key="sr_op_pptx", on_click="ignore")
    d1.download_button("One-page summary (PDF)", _deferred(lambda _o=op, _l=lang: OP.pdf(_o, _l)),
                       f"{stem}_{'synthese' if lang == 'fr' else 'summary'}.pdf", "application/pdf",
                       key="sr_op_pdf", on_click="ignore", type="primary")
    d2.download_button("Scenario grid (Excel)", _deferred(lambda _o=op, _l=lang: OP.workbook(_o, _l)),
                       f"{stem}_scenario_grid.xlsx",
                       "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                       key="sr_op_xlsx", on_click="ignore")


def render() -> None:
    # Widgets hold their new values before the script reruns, so the mix can
    # be applied before the sidebar is drawn: the profile list and the run
    # see the same profiles.
    cfg = _active_config(_mix_key(_eq_mix_from_state(_config())))
    st.markdown('<div class="masthead"><div><h1>Security review</h1>'
                '<div class="sub">What does adding this security do to the portfolio?</div>'
                '</div></div>', unsafe_allow_html=True)
    inp = _sidebar(cfg)
    sig = _signature(inp)
    if inp["run"]:
        _run(inp, cfg)
        st.session_state["sr_sig"] = sig
    res = st.session_state.get("sr_result")
    with st.expander("How the review works", expanded=not res):
        st.markdown(f'<div class="note">{HOW_IT_WORKS}</div>', unsafe_allow_html=True)
    if not res:
        st.markdown('<div class="note">Work down the sidebar: 1 securities, 2 portfolio, 3 how much '
                    'and where it comes from, 4 an objective if you want a verdict. Then press '
                    '<b>Run</b>. The first run downloads prices (a few seconds); later runs read the '
                    'disk cache.</div>', unsafe_allow_html=True)
        return
    rvs, sw = res
    # The results (and what is built from them) use the mix they were run with.
    cfg = _active_config((st.session_state.get("sr_ctx") or {}).get("eq_mix"))
    if st.session_state.get("sr_sig") != sig:
        st.markdown('<div class="flag">The sidebar has changed since these results were computed: '
                    'they still show the request below. Press <b>Run</b> to update them.</div>',
                    unsafe_allow_html=True)
    _request_strip(rvs)
    secs = RP.all_sections(rvs, cfg, sw)
    summ = {t: (df, note) for sh, t, df, note in secs if sh == "Summary"}
    pairs = [(rv, c) for rv in rvs for c in rv.results]
    rv0 = rvs[0]
    n = 1

    _step(n, "The verdict", "Does the security add anything that a low-cost mix with the same "
                            "exposure would not?")
    if pairs:
        _verdict_cards(rvs, cfg)
    if pairs and len(pairs) <= 4:
        with st.expander("What adding it changes, in one sentence per result"):
            for rv, c in pairs:
                st.markdown(f'<div class="note" style="margin-bottom:.5rem;">{RP.headline(rv, c)}</div>',
                            unsafe_allow_html=True)
    if "Not analysed" in summ:
        st.dataframe(_styled(summ["Not analysed"][0]), hide_index=True, width="stretch")
    n += 1
    plan = [("What adding it changes", "The portfolio with the security minus without it. Teal helps "
                                       "the investor, rust hurts."),
            ("Costs and income of the portfolio", "Weighted MER and distribution yield, without and "
                                                  "with the security."),
            ("Before and after", "The portfolio's main measures, without and with the security.")]
    for title, why in plan:
        if title in summ:
            df, note = summ[title]
            _step(n, title, why)
            st.dataframe(_styled(df), hide_index=True, width="stretch")
            if note:
                st.caption(note)
            n += 1

    _step(n, "Growth and drawdown", "The two portfolios' value and their falls from a previous peak.")
    _charts(rvs)
    n += 1
    if pairs:
        _step(n, "Scenario grid and one-page summary",
              "Every size and bond/equity financing split at once, each against the same-exposure "
              "mix, the final verdict on one page (PDF) and as a 10-slide deck (PowerPoint), French or English.")
        _one_pager(rvs, cfg)
        n += 1
    _step(n, "Full report (Excel)", "")
    _downloads(rvs, cfg, sw, pairs)
    n += 1
    _step(n, "Details", "The evidence behind the answer, one question per tab.")
    with st.expander("Stress windows, regimes, robustness, factors, fund data, methodology"):
        rv = rv0
        if len(rvs) > 1:
            lab = {RP.base_label(r): r for r in rvs}
            rv = lab[st.selectbox("Portfolio", list(lab), key="sr_detail_base")]
        by_sheet: Dict[str, List[RP.Section]] = {}
        for s in RP.sections(rv, cfg, sw if rv is rv0 else None):
            by_sheet.setdefault(s[0], []).append(s)
        tabs = ["Scenarios", "Regimes", "Robustness", "Portfolio Impact", "Diversification",
                "Relative to Benchmark", "Factor Exposures", "Fund Review", "Verdict", "Ranking",
                "Profile Sweep", "Charts", "Methodology"]
        names = {"Verdict": "Objectives" if not rv.objective_chosen else "Verdict"}
        tabs = [t for t in tabs if t in by_sheet or t == "Charts"]
        for t, tab in zip(tabs, st.tabs([names.get(t, t) for t in tabs])):
            with tab:
                st.caption(TAB_PURPOSE.get(t, ""))
                if t == "Charts":
                    _detail_charts(rv)
                    st.caption("Chart data: the Series sheet of the Excel export.")
                    _show(by_sheet.get("Series", []))
                else:
                    _show(by_sheet[t])
