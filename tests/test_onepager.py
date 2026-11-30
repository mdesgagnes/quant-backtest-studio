"""One-page verdict: same-exposure mix, value added, verdict rule, scenario
grid, PDF and workbook. Offline, on the synthetic world of the security
review tests."""
from __future__ import annotations

import io
import re

import numpy as np
import pandas as pd
import pytest

from qbt.security_review import config as CF
from qbt.security_review import engine as E
from qbt.security_review import onepager as OP
from qbt.security_review.bundle import load_bundle, with_streams

from test_security_review import AS_OF, _fake_world


def _m(vals, start="2015-01-31"):
    return pd.Series(vals, index=pd.date_range(start, periods=len(vals), freq="ME"), dtype=float)


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    frames = _fake_world()

    def downloader(tickers, start):
        return {t: frames[t] for t in tickers if t in frames}
    cfg = CF.load_all()
    b = load_bundle(cfg, ["USMV", "SPYCLONE"], downloader=downloader, cache_dir=str(tmp_path_factory.mktemp("c")),
                    as_of=AS_OF, macro=False, info_fetcher=lambda t: {"expense_ratio": 0.001})
    return cfg, b, E.regime_labels(cfg, b)


# ----------------------------------------------------------------------
def test_style_mix_recovers_known_weights():
    rng = np.random.default_rng(3)
    n = 120
    eq = _m(rng.normal(0.007, 0.04, n))
    bd = _m(rng.normal(0.002, 0.01, n))
    rf = _m(np.full(n, 0.002))
    cand = (0.4 * eq + 0.6 * rf + rng.normal(0, 0.0005, n)).rename("C")
    mix = OP.style_mix(cand, pd.DataFrame({"EQ": eq, "BD": bd}), rf, {"EQ": "equity", "BD": "bond"})
    assert sum(mix.weights.values()) == pytest.approx(1.0)
    assert mix.weights.get("EQ", 0) == pytest.approx(0.4, abs=0.02)
    assert mix.weights.get(OP.TBILL, 0) == pytest.approx(0.6, abs=0.03)
    assert mix.equity_share == pytest.approx(0.4, abs=0.02)
    assert mix.r2 > 0.95


def test_style_mix_needs_enough_history():
    x = _m(np.zeros(12))
    with pytest.raises(CF.ConfigError):
        OP.style_mix(x.rename("C"), pd.DataFrame({"A": x}), x, {"A": "equity"})


def test_value_added_and_verdict_rule():
    rng = np.random.default_rng(4)
    mix = _m(rng.normal(0.005, 0.03, 120))
    good = mix + 0.002 + rng.normal(0, 0.002, 120)          # +2.4% a year, very clear
    va = OP.value_added(good, mix)
    assert va["alpha"] == pytest.approx(0.024, abs=0.004)
    assert va["t"] > 5 and OP.decide(va) == "add"
    noise = mix + rng.normal(0, 0.004, 120) - 0.001      # -1.2% a year
    assert OP.decide(OP.value_added(noise, mix)) == "not"
    # positive but not proven -> consider; strong but fading lately -> consider
    assert OP.decide({"alpha": 0.01, "t": 1.4, "t_recent": 0.5}) == "consider"
    assert OP.decide({"alpha": 0.02, "t": 2.5, "t_recent": -1.5}) == "consider"
    assert OP.decide({"alpha": -0.01, "t": -3.0, "t_recent": 0.0}) == "not"


def test_newey_west_t_matches_plain_t_without_autocorrelation():
    rng = np.random.default_rng(5)
    d = rng.normal(0.001, 0.01, 5000)
    plain = d.mean() / (d.std(ddof=0) / np.sqrt(len(d)))
    assert OP._nw_t(d, lags=0) == pytest.approx(plain, rel=1e-9)
    assert OP._nw_t(d) == pytest.approx(plain, rel=0.1)


# ----------------------------------------------------------------------
def test_scenario_grid_shape_and_feasibility(world):
    cfg, b, reg = world
    cv = OP.verdict_for(cfg, b, "balanced", "USMV")
    g = OP.scenario_grid(cfg, b, reg, "balanced", "USMV", cv.mix, sizes=(0.05, 0.10))
    assert len(g) == 2 * len(OP.SPLITS) and g["feasible"].all()
    # the mix is in the same run, so the gap is the fund's own contribution
    assert np.allclose(g["edge_cagr"], g["d_cagr"] - g["mix_d_cagr"])
    # all from bonds raises equity exposure, all from equities lowers it, beta keeps it
    r = g[g["size"] == 0.10].set_index("split")
    assert r.loc["100/0", "d_equity"] > 0 > r.loc["0/100", "d_equity"]
    assert r.loc["beta", "d_equity"] == pytest.approx(0.0, abs=1e-12)
    # 100% equities has no bonds: every bond-financed cell is not feasible
    g2 = OP.scenario_grid(cfg, b, reg, "equities_100", "USMV", cv.mix, sizes=(0.10,))
    assert not g2.set_index("split").loc["100/0", "feasible"]
    assert g2.set_index("split").loc["0/100", "feasible"]


@pytest.mark.parametrize("split, share", [("50/50", 0.5), ("100/0", 1.0), ("0/100", 0.0)])
def test_grid_cell_matches_the_engine(world, split, share):
    """The fast grid uses the engine's arithmetic: same changes as E.run."""
    cfg, b, reg = world
    cv = OP.verdict_for(cfg, b, "balanced", "USMV")
    g = OP.scenario_grid(cfg, b, reg, "balanced", "USMV", cv.mix, sizes=(0.10,),
                         splits=((split, share),))
    row = g.iloc[0]
    mname = OP.mix_name("USMV")
    bb = with_streams(b, {mname: cv.mix.series}, "CAD")
    ff = {k: v for k, v in (("bonds", share * 100), ("equities", (1 - share) * 100)) if v > 0}
    rv = E.run(E.Request("balanced", None, ["USMV", mname], weight=0.10, fund_from=ff,
                         robustness=False), cfg, bb, reg)
    m, mm = rv.results["USMV"].metrics, rv.results[mname].metrics
    assert row["months"] == rv.results["USMV"].months
    for k in ("d_cagr", "d_sharpe", "d_mdd", "d_vol"):
        assert row[k] == pytest.approx(m[k], abs=1e-12), k
    assert row["mix_d_cagr"] == pytest.approx(mm["d_cagr"], abs=1e-12)


def test_a_clone_of_the_mix_is_not_warranted(world):
    """A security that is exactly its holdings' mix adds nothing."""
    cfg, b, reg = world
    p = cfg.profiles.profiles["balanced"]
    H, _ = E.holding_returns(cfg, b, p.weights)
    clone = (0.5 * H["VFV.TO"] + 0.5 * b.rf.reindex(H.index).fillna(0)).dropna()
    bb = with_streams(b, {"CLONE": clone.iloc[-120:]}, "CAD")
    cv = OP.verdict_for(cfg, bb, "balanced", "CLONE")
    assert cv.verdict == "not"
    assert abs(cv.va["alpha"]) < 0.002


def _pages(pdf: bytes) -> int:
    return len(re.findall(rb"/Type\s*/Page(?!s)", pdf))


@pytest.mark.parametrize("lang", ["fr", "en"])
def test_pdf_is_one_page_in_both_languages(world, lang):
    cfg, b, reg = world
    op = OP.build(cfg, b, reg, "balanced", ["USMV", "SPYCLONE"], sizes=(0.05, 0.10, 0.15),
                  mer={"USMV": 0.0015})
    assert [cv.ticker for cv in op.candidates] == ["USMV", "SPYCLONE"]
    out = OP.pdf(op, lang)
    assert out[:4] == b"%PDF" and _pages(out) == 1


def test_build_reports_unusable_securities(world):
    cfg, b, reg = world
    op = OP.build(cfg, b, reg, "balanced", ["USMV", "NOSUCH"], sizes=(0.10,))
    assert [cv.ticker for cv in op.candidates] == ["USMV"]
    assert any("NOSUCH" in n for n in op.notes)


def test_workbook_has_verdict_and_grids(world):
    from openpyxl import load_workbook
    cfg, b, reg = world
    op = OP.build(cfg, b, reg, "balanced", ["USMV"], sizes=(0.10,))
    wb = load_workbook(io.BytesIO(OP.workbook(op)))
    assert wb.sheetnames[0] == "Verdict" and "USMV grid" in wb.sheetnames


def test_french_number_format():
    assert OP._pct(0.0123, 1, True, "fr") == "+1,2 %"
    assert OP._pct(-0.0123, 1, True, "en") == "−1.2%"
    assert OP._num(0.00001, 2, True, "fr") == "0,00"


# ----------------------------------------------------------------------
# Sensitivity table (desk layout) and the PowerPoint deck
# ----------------------------------------------------------------------
def _op(world, cands=("USMV", "SPYCLONE")):
    cfg, b, reg = world
    return OP.build(cfg, b, reg, "balanced", list(cands), sizes=(0.05, 0.10, 0.15))


def test_sensitivity_layout_and_colours(world):
    op = _op(world, ("USMV",))
    rows = OP.sensitivity(op.candidates[0], "fr")
    assert len(rows) == 4 * 3                                   # 4 statistics x 3 sizes
    assert [r["stat"] for r in rows[::3]] == ["d_cagr", "d_sharpe", "d_mdd", "d_vol"]
    assert sum(r["first"] for r in rows) == 4 and sum(r["last"] for r in rows) == 4
    assert list(rows[0]["cells"]) == list(OP.SENS_SPLITS)
    # colour direction: a fall in volatility is good (green), a rise in return is good
    assert OP._scale(-0.01, 0.01, True) == OP._scale(0.01, 0.01, False)
    assert OP._scale(0.01, 0.01, True) == OP._scale(-0.01, 0.01, False)
    assert OP._scale(0.0, 0.01, False) == "#FFFFFF"
    pts = OP.reference_points(op.candidates[0], "fr")
    assert len(pts) == 5 and all(isinstance(p, str) and p for p in pts)


def test_deck_has_ten_slides_with_native_tables(world):
    from pptx import Presentation
    from qbt.security_review import onepager_pptx as PX
    op = _op(world)
    for lang in ("fr", "en"):
        prs = Presentation(io.BytesIO(PX.pptx(op, lang)))
        assert len(prs.slides) == 10
        tables = [sh for s in prs.slides for sh in s.shapes if sh.has_table]
        assert len(tables) == 4                                 # holdings, two sensitivity, drivers
        sens = tables[1].table
        assert len(sens.rows) == 2 + 12 and len(sens.columns) == 2 + len(OP.SENS_SPLITS)
        for s in prs.slides:                                    # nothing off the slide
            for sh in s.shapes:
                assert sh.left >= 0 and sh.top >= 0
                assert sh.left + sh.width <= prs.slide_width and sh.top + sh.height <= prs.slide_height


def test_workbook_has_sensitivity_sheets(world):
    from openpyxl import load_workbook
    op = _op(world)
    wb = load_workbook(io.BytesIO(OP.workbook(op, "fr")))
    assert wb.sheetnames[0] == "Verdict"
    assert "USMV sensitivity" in wb.sheetnames and "SPYCLONE sensitivity" in wb.sheetnames
