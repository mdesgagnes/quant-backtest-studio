"""A fund split into its constituents. Synthetic numbers only."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from qbt import attribution as ATTR                          # noqa: E402
from qbt import lookthrough as LT                            # noqa: E402
from qbt.config import CostConfig, EngineConfig              # noqa: E402
from qbt.engine import run_backtest                          # noqa: E402

IDX = pd.bdate_range("2020-01-31", "2020-06-30")
FEE = 0.00001


def _world():
    """Fund = 60% A + 40% B at each month-end, drifting between, less a daily fee."""
    rng = np.random.default_rng(3)
    ret = pd.DataFrame(rng.normal(0.0003, 0.01, (len(IDX), 3)), IDX, ["A", "B", "C"])
    ends = pd.date_range("2020-01-31", "2020-05-31", freq="ME")
    h = pd.DataFrame([("F", d, s, k, w) for d in ends for s, k, w in
                      (("A", "Tech", 60.0), ("B", "Energy", 40.0))],
                     columns=["ETF", "Date", "Symbol", "Sector", "Weight"])
    look = LT.parse(h.to_csv(index=False).encode(), ret[["A", "B"]].to_csv().encode())
    w = LT.fund_weights(look, "F", IDX)
    ret["F"] = (w * ret[["A", "B"]]).sum(axis=1) - FEE
    return (1 + ret).cumprod() * 100, look


def _run(prices, weights):
    tw = pd.DataFrame([weights], index=[IDX[0]]).reindex(columns=prices.columns).fillna(0.0)
    return run_backtest(prices, tw,
                        engine=EngineConfig(execution_lag=0, whole_shares=False), costs=CostConfig(),
                        rebalance_dates=pd.DatetimeIndex([IDX[0]]))


def test_the_split_adds_up_every_day_and_changes_nothing_else():
    px, look = _world()
    res = _run(px, {"A": 0.3, "C": 0.3, "F": 0.4})
    view = LT.look_through(res, look, ["F"])
    assert "F" not in view.contributions and "F" not in view.weights
    np.testing.assert_allclose(view.contributions.sum(axis=1), res.returns, atol=1e-12)
    np.testing.assert_allclose(view.weights.sum(axis=1), res.weights.sum(axis=1), atol=1e-12)
    assert view.equity is res.equity
    assert ATTR.by_period(view, "Month")["Total"].values == pytest.approx(
        ATTR.by_period(res, "Month")["Total"].values)


def test_only_the_fee_is_left_unexplained():
    px, look = _world()
    res = _run(px, {"C": 0.5, "F": 0.5})
    c = LT.decompose(res, look, "F")
    exposure = res.weights["F"].shift(1).fillna(0)
    np.testing.assert_allclose(c[LT.rest_label("F")].iloc[2:], -FEE * exposure.iloc[2:], atol=1e-10)


def test_direct_and_through_the_fund_are_separate_and_sum():
    px, look = _world()
    res = _run(px, {"A": 0.3, "F": 0.7})
    t = LT.split_table(res, LT.look_through(res, look, ["F"]), look, ["F"]).set_index("Name")
    assert t.loc["A", "Direct"] == pytest.approx(ATTR._pnl(res)["A"].sum())
    assert t.loc["B", "Direct"] == 0
    assert t["Total"].sum() == pytest.approx(ATTR._pnl(res)[["A", "F"]].sum().sum())
    assert t.loc["B", "Sector"] == "Energy"


def test_a_stock_the_fund_does_not_hold_keeps_the_portfolio_sector():
    px, look = _world()
    res = _run(px, {"C": 0.5, "F": 0.5})
    view = LT.look_through(res, look, ["F"])
    t = LT.split_table(res, view, look, ["F"], {"C": "Utilities"}).set_index("Name")["Sector"]
    assert (t["A"], t["C"]) == ("Tech", "Utilities")


def test_a_month_end_file_is_used_only_from_the_next_session():
    px, look = _world()
    look.holdings.loc[look.holdings["Date"] == "2020-03-31", "Weight"] = [1.0, 0.0]
    w = LT.fund_weights(look, "F", IDX)
    assert w.loc["2020-03-31", "B"] > 0.3
    assert w.loc["2020-04-01", "B"] == 0
    assert w.loc["2020-01-31"].sum() == 0              # nothing known before the first file


def test_check_and_bad_files():
    px, look = _world()
    ck = LT.fund_check(look, "F", px["F"].pct_change())
    assert ck["correlation"] > 0.99999 and ck["gap_pa"] == pytest.approx(-FEE * 252, rel=.2)
    bad = b"ETF,Date,Symbol,Weight\nF,2020-01-31,A,60\n"
    with pytest.raises(ValueError, match="sum to"):
        LT.parse(bad, b"Date,A\n2020-01-31,0\n")
