"""Look-through attribution: a fund held as one line, split into its constituents.

The fund trades as one instrument in the backtest and stays that way; nothing here
changes a result. Each day the fund's contribution is split into

    constituent i     fund weight (previous close) x weight of i in the fund x return of i
    what is left      fund contribution - sum of the constituents

The weights inside the fund are its last month-end holdings strictly before the day,
drifted with the constituents' own returns. What is left is a line of its own, never
spread over the stocks: the fund's fee, its cash, trades between month-ends, and the days
the portfolio bought or sold the fund. The lines therefore add up to the fund's own
contribution, and to the portfolio return, exactly.

Inputs come from VQC's bundle: lookthrough_holdings.csv (ETF, Date, Symbol, Sector,
Weight in %) and lookthrough_returns.csv (Date x Symbol daily total returns).
"""
from __future__ import annotations

import io
from dataclasses import dataclass, replace
from typing import Dict, List

import numpy as np
import pandas as pd

from .engine import BacktestResult


@dataclass
class LookThrough:
    holdings: pd.DataFrame      # ETF, Date, Symbol, Sector, Weight (fraction of the fund)
    returns: pd.DataFrame       # date x symbol, fractions

    @property
    def funds(self) -> List[str]:
        return sorted(self.holdings["ETF"].unique())

    def sectors(self) -> Dict[str, str]:
        h = self.holdings.sort_values("Date")
        return h.groupby("Symbol")["Sector"].last().to_dict()


def parse(holdings_csv: bytes, returns_csv: bytes) -> LookThrough:
    """Reads the bundle's two files. Raises ValueError with a readable message."""
    h = pd.read_csv(io.BytesIO(holdings_csv), parse_dates=["Date"])
    missing = {"ETF", "Date", "Symbol", "Weight"} - set(h.columns)
    if missing:
        raise ValueError(f"lookthrough_holdings.csv lacks {', '.join(sorted(missing))}")
    if "Sector" not in h:
        h["Sector"] = "Unclassified"
    h["Sector"] = h["Sector"].fillna("Unclassified")
    h["Weight"] = h["Weight"].astype(float) / 100.0
    if h.duplicated(["ETF", "Date", "Symbol"]).any():
        raise ValueError("lookthrough_holdings.csv lists a holding twice on one date")
    sums = h.groupby(["ETF", "Date"])["Weight"].sum()
    if not sums.between(0.98, 1.02).all():
        raise ValueError(f"lookthrough_holdings.csv: weights sum to {sums.min():.1%} to {sums.max():.1%} "
                         "of the fund, not 100%")
    r = pd.read_csv(io.BytesIO(returns_csv), index_col=0, parse_dates=True).astype(float).sort_index()
    return LookThrough(h, r)


def rest_label(fund: str) -> str:
    return f"{fund} (fees, cash & timing)"


def fund_weights(look: LookThrough, fund: str, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Start-of-day weight of each constituent inside the fund. Zero before the first
    known month-end, and a stock without a return that day counts as flat."""
    h = look.holdings[look.holdings["ETF"] == fund]
    wide = h.pivot(index="Date", columns="Symbol", values="Weight").fillna(0.0).sort_index()
    # every session from the first month-end on, so the drift is right on any calendar
    days = look.returns.index.union(index)
    # plain arrays, and only the names held that month: a composite fund has hundreds
    ret = look.returns.reindex(index=days, columns=wide.columns).fillna(0.0).to_numpy()
    held = wide.to_numpy()
    out = np.zeros((len(days), wide.shape[1]))
    edges = days.searchsorted(wide.index, side="right").tolist() + [len(days)]
    for k, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        cols = np.flatnonzero(held[k])
        if a == b or not len(cols):
            continue
        growth = np.vstack([np.ones(len(cols)), np.cumprod(1.0 + ret[a:b - 1][:, cols], axis=0)])
        w = growth * held[k, cols]
        out[np.ix_(range(a, b), cols)] = w / w.sum(axis=1, keepdims=True)
    out = pd.DataFrame(out, index=days, columns=wide.columns)
    return out.reindex(index)


def decompose(res: BacktestResult, look: LookThrough, fund: str) -> pd.DataFrame:
    """Daily contribution of each constituent through the fund, plus the rest line.
    The columns add up to the fund's own contribution on every day."""
    idx = res.contributions.index
    exposure = res.weights[fund].reindex(idx).shift(1).fillna(0.0)
    w = fund_weights(look, fund, idx)
    ret = look.returns.reindex(index=idx, columns=w.columns).fillna(0.0)
    c = (w * ret).mul(exposure, axis=0)
    c = c.loc[:, (c.abs() > 0).any()]
    c[rest_label(fund)] = res.contributions[fund] - c.sum(axis=1)
    return c


def look_through(res: BacktestResult, look: LookThrough, funds: List[str]) -> BacktestResult:
    """The same result with each fund's column replaced by its constituents, added to
    what is held directly. Only the ledger and the weights change: equity, returns and
    trades are untouched, so every attribution table still ties to the same total."""
    contrib, weights = res.contributions, res.weights
    for f in funds:
        c = decompose(res, look, f)
        # end-of-day weights inside the fund: tomorrow's start-of-day ones
        idx = weights.index
        nxt = pd.bdate_range(idx[-1], periods=2)[-1:]
        w = fund_weights(look, f, idx.append(nxt)).shift(-1).loc[idx]
        w = w.mul(weights[f], axis=0)[[x for x in w.columns if x in c.columns]]
        w[rest_label(f)] = weights[f] - w.sum(axis=1)
        contrib = _merge(contrib.drop(columns=f), c)
        weights = _merge(weights.drop(columns=f), w)
    return replace(res, contributions=contrib, weights=weights)


def _merge(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    """Column sum on shared names; `a`'s columns stay first."""
    out = a.copy()
    new = {}
    for col in b.columns:
        if col in out.columns:
            out[col] = out[col].fillna(0.0) + b[col]
        else:
            new[col] = b[col]
    return pd.concat([out, pd.DataFrame(new, index=a.index)], axis=1) if new else out


def fund_check(look: LookThrough, fund: str, fund_returns: pd.Series) -> Dict[str, float]:
    """How well the holdings explain the fund's own total return, held or not:
    months compared, correlation, average yearly gap, tracking error, worst month."""
    r = fund_returns.dropna()
    w = fund_weights(look, fund, r.index)
    model = (w * look.returns.reindex(index=r.index, columns=w.columns).fillna(0.0)).sum(axis=1)
    live = w.sum(axis=1) > 0
    m = pd.DataFrame({"fund": r[live], "model": model[live]})
    m = (1.0 + m).resample("ME").prod() - 1.0
    gap = m["fund"] - m["model"]
    return {"months": len(m), "correlation": float(m["fund"].corr(m["model"])),
            "gap_pa": float(gap.mean() * 12), "te_pa": float(gap.std(ddof=1) * np.sqrt(12)),
            "worst": float(gap.abs().max()) if len(m) else np.nan}


def split_table(res: BacktestResult, view: BacktestResult, look: LookThrough,
                funds: List[str], sectors: Dict[str, str] | None = None) -> pd.DataFrame:
    """Per name in the looked-through view: contribution held directly, through the
    funds, and in total, as shares of starting capital. `sectors` are the portfolio's own;
    they cover the names the funds do not hold, and win over the funds' where both exist."""
    from . import attribution as ATTR
    pv, pr = ATTR._pnl(view).sum(), ATTR._pnl(res).sum()
    skip = set(ATTR.NON_ASSET_LINES)
    names = [c for c in view.contributions.columns if c not in skip]
    sec = {**look.sectors(), **(sectors or {})}
    rests = {rest_label(f) for f in funds}
    t = pd.DataFrame({"Name": names, "Sector": ["" if n in rests else sec.get(n, "") for n in names],
                      "Average weight": [float(view.weights[n].mean()) for n in names],
                      "Direct": [float(pr.get(n, 0.0)) if n not in funds else 0.0 for n in names],
                      "Total": [float(pv[n]) for n in names]})
    t.insert(4, "Through the fund", t["Total"] - t["Direct"])
    return t[["Name", "Sector", "Average weight", "Direct", "Through the fund", "Total"]]
