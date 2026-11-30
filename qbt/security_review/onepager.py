"""The final verdict on one page.

The Security review measures everything; this module answers one question
quickly: is the security worth adding to the model, or can the same result
be had more cheaply?

Three steps, all on monthly CAD returns:

1. Same-exposure mix (returns-based style analysis, Sharpe 1992). The
   security's returns are regressed on the portfolio's own holdings, the
   firm's building blocks (config/profiles.yaml: Canadian, US, international
   and EM equity, Canadian bonds) and Canadian T-bills, with weights >= 0
   that sum to 1. Below R2 0.5 the page says the mix explains too little. The fitted mix is what
   an investor could hold instead with low-cost ETFs ("the mix").
2. Value added. The monthly difference between the security and the mix,
   annualised, with a Newey-West (3 lags) t-statistic, over the full
   history and the last 36 months.
3. Scenario grid. The security, and separately the mix, is added at each
   size (5/10/15%) and each bond/equity financing split, with the engine's
   own portfolio arithmetic (a few milliseconds a cell). The grid shows the change in
   return, Sharpe and max drawdown, and how much of it the security itself
   adds beyond the mix.

Verdict rule (VERDICT_RULE below): Add needs value added that is positive
and statistically clear (t >= 2); Consider needs it positive with t >= 1;
anything else is Not warranted, because the mix delivers the same portfolio
effect. A clearly negative last 36 months (t <= -1) lowers Add to Consider.
"""
from __future__ import annotations

import io
import os
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from . import engine as E
from . import stats as S
from .bundle import Bundle
from .config import AllConfig, ConfigError, Profile

TBILL = "T-bills"
SIZES = (0.05, 0.10, 0.15)
SPLITS: Tuple[Tuple[str, Optional[float]], ...] = (
    ("100/0", 1.0), ("75/25", 0.75), ("50/50", 0.50), ("25/75", 0.25), ("0/100", 0.0), ("beta", None))
MIN_MONTHS = 24
MIN_R2 = 0.5          # below this the mix explains too little of the security to replace it
RECENT_MONTHS = 36
VERDICT_RULE = {"add_t": 2.0, "consider_t": 1.0, "recent_drag_t": -1.0}
VERDICTS = ("add", "consider", "not")


# ----------------------------------------------------------------------
# 1. Same-exposure mix
# ----------------------------------------------------------------------
@dataclass
class Mix:
    weights: Dict[str, float]          # holding -> weight, TBILL included; sums to 1
    series: pd.Series                  # monthly returns of the mix
    r2: float
    tracking_error: float              # annualised
    equity_share: float                # weight in equity holdings
    months: int


def style_mix(cand: pd.Series, holdings: pd.DataFrame, rf: pd.Series,
              classes: Dict[str, Optional[str]]) -> Mix:
    """Weights >= 0 summing to 1 on the holdings and T-bills that track
    `cand` most closely (least squares on monthly returns)."""
    from scipy.optimize import minimize

    X = pd.concat([holdings, rf.rename(TBILL)], axis=1, sort=True)
    df = pd.concat([cand.rename("_c"), X], axis=1, sort=True).dropna()
    if len(df) < MIN_MONTHS:
        raise ConfigError(f"{cand.name}: only {len(df)} months overlap the portfolio's holdings "
                          f"(at least {MIN_MONTHS} are needed).")
    y = df["_c"].to_numpy()
    A = df[X.columns].to_numpy()
    k = A.shape[1]

    def loss(w):
        e = y - A @ w
        return float(e @ e)

    def grad(w):
        return -2.0 * A.T @ (y - A @ w)
    res = minimize(loss, np.full(k, 1.0 / k), jac=grad, method="SLSQP", bounds=[(0.0, 1.0)] * k,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0, "jac": lambda w: np.ones(k)}],
                   options={"ftol": 1e-12, "maxiter": 500})
    w = np.clip(res.x, 0.0, None)
    w[w < 0.005] = 0.0                 # drop crumbs, then renormalise
    w = w / w.sum()
    weights = {c: float(v) for c, v in zip(X.columns, w) if v > 0}
    full = X.reindex(cand.dropna().index).dropna()
    series = (full[list(weights)] * pd.Series(weights)).sum(axis=1).rename("mix")
    fit = df[list(weights)].to_numpy() @ np.array(list(weights.values()))
    resid = y - fit
    tss = float(((y - y.mean()) ** 2).sum())
    eq = sum(v for t, v in weights.items() if classes.get(t) == "equity")
    return Mix(weights, series, 1 - float(resid @ resid) / tss if tss > 0 else np.nan,
               float(resid.std(ddof=1) * np.sqrt(12)), float(eq), len(df))


def _nw_t(d: np.ndarray, lags: int = 3) -> float:
    """t-statistic of the mean with Newey-West standard errors."""
    n = len(d)
    if n < 6:
        return np.nan
    e = d - d.mean()
    s = float(e @ e) / n
    for l in range(1, lags + 1):
        s += 2 * (1 - l / (lags + 1)) * float(e[l:] @ e[:-l]) / n
    se = np.sqrt(max(s, 1e-18) / n)
    return float(d.mean() / se)


def value_added(cand: pd.Series, mix: pd.Series, recent: int = RECENT_MONTHS) -> Dict[str, Any]:
    d = (cand - mix).dropna()
    out = {"months": len(d), "start": d.index[0], "end": d.index[-1],
           "alpha": float(d.mean() * 12), "t": _nw_t(d.to_numpy())}
    tail = d.iloc[-recent:] if len(d) >= recent else d.iloc[0:0]
    out.update({"alpha_recent": float(tail.mean() * 12) if len(tail) else np.nan,
                "t_recent": _nw_t(tail.to_numpy()) if len(tail) else np.nan,
                "recent_months": len(tail),
                "cum_excess": float((1 + cand.reindex(d.index)).prod() / (1 + mix.reindex(d.index)).prod() - 1)})
    return out


def decide(va: Dict[str, Any]) -> str:
    a, t, tr = va["alpha"], va["t"], va.get("t_recent", np.nan)
    if a > 0 and t >= VERDICT_RULE["add_t"]:
        return "consider" if tr == tr and tr <= VERDICT_RULE["recent_drag_t"] else "add"
    if a > 0 and t >= VERDICT_RULE["consider_t"]:
        return "consider"
    return "not"


# ----------------------------------------------------------------------
# 2. Scenario grid
# ----------------------------------------------------------------------
def mix_name(c: str) -> str:
    return f"{c} MIX"


def scenario_grid(cfg: AllConfig, b: Bundle, regimes, profile, cand: str, mix: Mix,
                  sizes: Sequence[float] = SIZES, splits=SPLITS,
                  rebalance: Optional[str] = None) -> pd.DataFrame:
    """The portfolio with the security, and with its mix, at each (size,
    split), on the months common to both (the engine's "common" alignment).

    Same portfolio arithmetic and statistics as `engine.run` (holding
    returns, `portfolio_returns`, `stats.standalone`, geometric excess
    return) without the stress, regime, factor and bootstrap work the grid
    does not show: about 5 ms a cell instead of 2-3 s."""
    from .impact import geo_excess
    from .portfolio import portfolio_returns, split_fund_weights
    prof = E.resolve_profile(cfg, profile)
    reb = rebalance or prof.rebalance
    mname = mix_name(cand)
    H, _ = E.holding_returns(cfg, b, prof.weights)
    P = E._period([b.monthly[cand], mix.series, pd.Series(1.0, index=H.dropna().index)])
    R = H.reindex(P).copy()
    R[cand] = b.monthly[cand].reindex(P)
    R[mname] = mix.series.reindex(P)
    rf = b.rf
    base = portfolio_returns(R, prof.weights, reb)
    sb = S.standalone(base, rf)

    def stats_with(w):
        return S.standalone(portfolio_returns(R, w, reb), rf)

    rows = []
    for size in sizes:
        for lab, bond_share in splits:
            share = (1.0 - mix.equity_share) if bond_share is None else bond_share
            row = {"size": size, "split": lab, "bond_share": share, "feasible": False}
            ff = {k: v for k, v in (("bonds", share * 100), ("equities", (1 - share) * 100)) if v > 1e-9}
            if len(P) < MIN_MONTHS:
                row["note"] = f"only {len(P)} common months"
                rows.append(row)
                continue
            try:
                plan = E.funding_plan(cfg, prof, ff)
                for part in plan:
                    avail = sum(prof.weights[t] for t in part["holdings"])
                    if not part["holdings"] or part["share"] * size > avail + 1e-12:
                        raise ConfigError(f"{prof.describe()} holds only {avail:.1%} in {part['name']}: "
                                          f"it cannot pay {part['share'] * size:.1%}.")
            except ConfigError as exc:
                row["note"] = str(exc)
                rows.append(row)
                continue
            parts = [(pp["holdings"], pp["share"]) for pp in plan]
            sn = stats_with(split_fund_weights(prof.weights, cand, size, parts))
            sm = stats_with(split_fund_weights(prof.weights, mname, size, parts))
            d = {k: sn.get(n, np.nan) - sb.get(n, np.nan) for k, n in
                 (("d_sharpe", "Sharpe"), ("d_mdd", "Max drawdown"), ("d_vol", "Volatility"))}
            dm = {k: sm.get(n, np.nan) - sb.get(n, np.nan) for k, n in
                  (("d_sharpe", "Sharpe"), ("d_mdd", "Max drawdown"))}
            d_cagr = geo_excess(sn.get("CAGR", np.nan), sb.get("CAGR", np.nan))
            m_cagr = geo_excess(sm.get("CAGR", np.nan), sb.get("CAGR", np.nan))
            row.update({"feasible": True, "months": len(P),
                        "base_cagr": sb.get("CAGR"), "base_sharpe": sb.get("Sharpe"),
                        "base_mdd": sb.get("Max drawdown"),
                        "d_cagr": d_cagr, **d,
                        "mix_d_cagr": m_cagr, "mix_d_sharpe": dm["d_sharpe"], "mix_d_mdd": dm["d_mdd"],
                        "edge_cagr": d_cagr - m_cagr, "edge_sharpe": d["d_sharpe"] - dm["d_sharpe"],
                        "d_equity": size * (mix.equity_share - (1 - share))})
            rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------
# 3. Everything the page needs
# ----------------------------------------------------------------------
@dataclass
class CandidateVerdict:
    ticker: str
    name: str
    mix: Mix
    va: Dict[str, Any]
    verdict: str
    stats: Dict[str, float]            # standalone, the security
    mix_stats: Dict[str, float]        # standalone, the mix, same months
    mer: Optional[float] = None
    mix_mer: Optional[float] = None
    dist_yield: Optional[float] = None
    grid: Optional[pd.DataFrame] = None
    grid_period: str = ""
    series: Optional[pd.Series] = None  # the security's monthly returns (CAD)


@dataclass
class OnePager:
    profile_label: str
    profile_mix: str                   # "60/40"
    base: Dict[str, float]             # CAGR, Sharpe, Max drawdown of the profile (grid months)
    period: str
    candidates: List[CandidateVerdict]
    rebalance: str
    rf_label: str
    as_of: Optional[pd.Timestamp]
    notes: List[str] = field(default_factory=list)


def _classes(cfg: AllConfig, prof: Profile) -> Dict[str, Optional[str]]:
    return {t: E.asset_class(cfg, t) for t in prof.weights}


def profile_split(cfg: AllConfig, prof: Profile) -> str:
    eq = sum(w for t, w in prof.weights.items() if E.asset_class(cfg, t) == "equity")
    return f"{eq * 100:.0f}/{(1 - eq) * 100:.0f}"


def _mix_mer(b: Bundle, weights: Dict[str, float]) -> Optional[float]:
    tot = n = 0.0
    for t, w in weights.items():
        if t == TBILL:
            continue
        er = (b.info(t) or {}).get("expense_ratio")
        if er is None or er != er:
            return None
        tot += w * er
        n += w
    return tot if n else 0.0


def verdict_for(cfg: AllConfig, b: Bundle, profile, cand: str,
                mer: Optional[float] = None, dist_yield: Optional[float] = None,
                name: Optional[str] = None) -> CandidateVerdict:
    """The same-exposure mix and value added for one security (no grid)."""
    prof = E.resolve_profile(cfg, profile)
    H, _ = E.holding_returns(cfg, b, prof.weights)
    cols, classes = dict(H), _classes(cfg, prof)
    for blk in cfg.profiles.blocks.values():          # the cheap ETFs an adviser could use instead
        if blk.ticker in cols or blk.ticker == cand:
            continue
        if b.has(blk.ticker) or (blk.proxy and b.has(blk.proxy)):
            cols[blk.ticker] = b.block_monthly(blk.ticker, blk.proxy)[0]
            classes[blk.ticker] = blk.asset_class
    c = b.monthly[cand].dropna().rename(cand)
    mix = style_mix(c, pd.DataFrame(cols), b.rf, classes)
    va = value_added(c, mix.series)
    idx = c.index.intersection(mix.series.index)
    st = S.standalone(c.reindex(idx), b.rf.reindex(idx).fillna(0.0))
    ms = S.standalone(mix.series.reindex(idx), b.rf.reindex(idx).fillna(0.0))
    if mer is None and cand not in b.streams:
        mer = (b.info(cand) or {}).get("expense_ratio")
    if dist_yield is None:
        dy = (b.yields.get(cand) or {}).get("dist_yield")
        dist_yield = dy if dy == dy else None
    return CandidateVerdict(cand, name or cand, mix, va, decide(va), st, ms, mer,
                            _mix_mer(b, mix.weights), dist_yield, series=c)


def build(cfg: AllConfig, b: Bundle, regimes, profile, candidates: Sequence[str],
          sizes: Sequence[float] = SIZES, rebalance: Optional[str] = None,
          mer: Optional[Dict[str, float]] = None, dist_yield: Optional[Dict[str, float]] = None,
          names: Optional[Dict[str, str]] = None) -> OnePager:
    prof = E.resolve_profile(cfg, profile)
    out: List[CandidateVerdict] = []
    notes: List[str] = []
    for c in candidates:
        try:
            cv = verdict_for(cfg, b, profile, c, (mer or {}).get(c), (dist_yield or {}).get(c),
                             (names or {}).get(c))
        except (ConfigError, KeyError, ValueError) as exc:
            notes.append(f"{c}: {exc}")
            continue
        cv.grid = scenario_grid(cfg, b, regimes, profile, c, cv.mix, sizes, rebalance=rebalance)
        cv.grid_period = f"{cv.va['start']:%Y-%m} – {cv.va['end']:%Y-%m}"
        out.append(cv)
    base: Dict[str, float] = {}
    for cv in out:
        g = cv.grid[cv.grid["feasible"]] if cv.grid is not None and len(cv.grid) else pd.DataFrame()
        if len(g):
            r = g.iloc[0]
            base = {"CAGR": r["base_cagr"], "Sharpe": r["base_sharpe"], "Max drawdown": r["base_mdd"]}
            break
    va0 = out[0].va if out else None
    period = (f"{va0['start']:%Y-%m} – {va0['end']:%Y-%m}" if va0 else "")
    return OnePager(prof.label, profile_split(cfg, prof), base, period, out,
                    rebalance or prof.rebalance, b.rf_label, b.as_of, notes)


# ----------------------------------------------------------------------
# Words (French and English)
# ----------------------------------------------------------------------
TXT = {
    "fr": {
        "verdict": {"add": "Ajouter", "consider": "À considérer", "not": "Non justifié"},
        "s_cagr": "Δ Rendement (pts/an)", "s_sharpe": "Δ Sharpe",
        "s_mdd": "Δ Perte max. (pts, + = moins profonde)", "s_vol": "Δ Volatilité (pts)",
        "s_stat": "Statistique", "s_size": "Ajout", "s_fin": "Répartition du financement (obligations / actions)",
        "s_title": "Analyse de sensibilité – ajout de {name} au profil {p}",
        "s_ref": "Encadré : scénario de référence, 10 % financé 50/50.",
        "rp_cagr_up": "Augmente le rendement de {v} pt par an", "rp_cagr_down": "Réduit le rendement de {v} pt par an",
        "rp_sharpe_up": "Augmente le Sharpe de {v}", "rp_sharpe_down": "Réduit le Sharpe de {v}",
        "rp_mdd_up": "Réduit la perte maximale de {v} pt", "rp_mdd_down": "Aggrave la perte maximale de {v} pt",
        "rp_vol_down": "Réduit la volatilité de {v} pt", "rp_vol_up": "Augmente la volatilité de {v} pt",
        "rp_edge": "Dont attribuable au fonds lui-même (par rapport au mélange équivalent) : {v} pt par an",
        "en_gros": "En gros",
        "eyebrow": "Contrôle diligent · portefeuilles modèles · {d}",
        "title_not": "{names} : ne pas {pron} ajouter au portefeuille {p}",
        "title_add": "{names} : ajout justifié au portefeuille {p}",
        "title_mixed": "{names} : verdicts différents pour le portefeuille {p}",
        "sub": "Données mensuelles en $ CA, {period} · rééquilibrage {reb}",
        "banner_not": "<b>Recommandation : ne pas ajouter{which}.</b> Le même effet sur le portefeuille s’obtient avec un mélange de FNB à faible coût ayant la même exposition.",
        "banner_consider": "<b>Recommandation : à considérer avec prudence{which}.</b> La valeur ajoutée est positive mais pas encore démontrée statistiquement ; position modeste et suivi trimestriel.",
        "banner_add": "<b>Recommandation : ajout justifié{which}.</b> La valeur ajoutée par rapport au mélange équivalent est positive et statistiquement claire.",
        "why": "Pourquoi", "numbers": "En chiffres", "impact": "Impact sur le portefeuille {p} {mix}",
        "impact_base": " (sans le fonds : rendement {cagr}, Sharpe {sh}, perte maximale {mdd})",
        "grid_intro": "Un bloc par statistique ; lignes : poids ajouté ; colonnes : provenance des fonds (% obligations / % actions). Variation par rapport au portefeuille sans le fonds.",
        "size": "Poids", "beta": "β {b}/{e}",
        "grid_base": "Sans le fonds ({period}) : rendement {cagr}, Sharpe {sh}, perte max. {mdd}",
        "legend_pos": "Favorable au client", "legend_neg": "Défavorable", "legend_zero": "Effet négligeable",
        "legend_beta": "· β : financé selon l’exposition actions du fonds, le risque actions reste inchangé.",
        "b_mix": "<b>Se comporte comme {mix}.</b> Par rapport à ce mélange : {a} par an (t = {t} ; environ 2 est requis pour parler de valeur ajoutée).",
        "b_recent": "Sur les {n} derniers mois : {a} par an (t = {t}).",
        "b_risk": "<b>Risque et frais :</b> perte maximale {m1} contre {m2} pour le mélange ; volatilité {v1} contre {v2}.",
        "b_cost": "RFG {m1} contre environ {m2} pour le mélange.",
        "b_lowr2": "<b>Prudence :</b> le mélange n’explique que {r2} des variations du fonds ; la valeur ajoutée inclut des expositions que les FNB de base ne couvrent pas. Consulter la revue complète.",
        "k_alpha": "Valeur ajoutée annuelle par rapport au mélange équivalent", "k_t": "t = {t}",
        "k_recent": "Valeur ajoutée annuelle, {n} derniers mois",
        "k_mer": "RFG, contre environ {m} pour le mélange",
        "k_mdd": "Perte maximale, contre {m} pour le mélange",
        "read": "Comment lire le tableau.",
        "read_txt": "Le signe du résultat dépend surtout de ce que l’on vend. Financé entièrement par les obligations, l’ajout de 10 % change le rendement de {fi} pt par an ; entièrement par les actions, de {eq} pt. Dans chaque case, remplacer le fonds par le mélange équivalent donne presque le même résultat : l’écart n’est que de {lo} à {hi} pt par an.",
        "next": "Prochaines étapes",
        "n_not": ["<b>Nouveaux placements :</b> obtenir l’exposition voulue directement avec le mélange de FNB ({mix}).",
                  "<b>Détenteurs actuels :</b> aucune vente forcée qui déclencherait du gain en capital ; compter le fonds comme {eq} % actions dans les rapports de risque."],
        "n_consider": ["<b>Si ajouté :</b> position modeste (5 % au plus), financée selon l’exposition actions du fonds (colonne β).",
                       "<b>Suivi :</b> refaire cette analyse chaque trimestre ; viser une valeur ajoutée avec t ≥ 2."],
        "n_add": ["<b>Mise en œuvre :</b> commencer par la taille et le financement qui améliorent le Sharpe sans hausser le risque actions (colonne β).",
                  "<b>Suivi :</b> refaire cette analyse chaque trimestre ; revoir si la valeur ajoutée sur 36 mois devient négative."],
        "foot": "Simulations historiques sur données mensuelles, nettes des frais des fonds, avant frais de plateforme et impôts ; ne sont pas des résultats de clients. Mélange équivalent : analyse de style (Sharpe, 1992) sur les placements du portefeuille et les bons du Trésor, poids positifs totalisant 100 %. Valeur ajoutée : écart mensuel annualisé, t de Newey-West (3 retards). Taux sans risque : {rf}. Généré par Quant Backtest Studio le {d}.",
        "tbill": "bons du Trésor", "and": " et ", "pron_one": "l’", "pron_many": "les",
        "na": "n.d.", "pts": "pts",
    },
    "en": {
        "verdict": {"add": "Add", "consider": "Consider", "not": "Not warranted"},
        "s_cagr": "Δ Return (pts/yr)", "s_sharpe": "Δ Sharpe",
        "s_mdd": "Δ Max drawdown (pts, + = shallower)", "s_vol": "Δ Volatility (pts)",
        "s_stat": "Statistic", "s_size": "Add", "s_fin": "Financing split (bonds / equities)",
        "s_title": "Sensitivity analysis – adding {name} to the {p} profile",
        "s_ref": "Boxed: reference scenario, 10% financed 50/50.",
        "rp_cagr_up": "Raises return by {v} pts a year", "rp_cagr_down": "Lowers return by {v} pts a year",
        "rp_sharpe_up": "Raises Sharpe by {v}", "rp_sharpe_down": "Lowers Sharpe by {v}",
        "rp_mdd_up": "Makes the max drawdown {v} pts shallower", "rp_mdd_down": "Makes the max drawdown {v} pts deeper",
        "rp_vol_down": "Lowers volatility by {v} pts", "rp_vol_up": "Raises volatility by {v} pts",
        "rp_edge": "Of which the fund itself (against the same-exposure mix): {v} pts a year",
        "en_gros": "In short",
        "eyebrow": "Due diligence · model portfolios · {d}",
        "title_not": "{names}: do not add to the {p} portfolio",
        "title_add": "{names}: addition to the {p} portfolio is warranted",
        "title_mixed": "{names}: different verdicts for the {p} portfolio",
        "sub": "Monthly data in CAD, {period} · {reb} rebalancing",
        "banner_not": "<b>Recommendation: do not add{which}.</b> The same portfolio effect is available from a low-cost ETF mix with the same exposure.",
        "banner_consider": "<b>Recommendation: consider with caution{which}.</b> Value added is positive but not yet statistically clear; keep the position small and review quarterly.",
        "banner_add": "<b>Recommendation: addition warranted{which}.</b> Value added against the same-exposure mix is positive and statistically clear.",
        "why": "Why", "numbers": "In numbers", "impact": "Impact on the {p} {mix} portfolio",
        "impact_base": " (without the fund: return {cagr}, Sharpe {sh}, max drawdown {mdd})",
        "grid_intro": "One block per statistic; rows: weight added; columns: where the money comes from (% bonds / % equities). Change against the portfolio without the fund.",
        "size": "Weight", "beta": "β {b}/{e}",
        "grid_base": "Without the fund ({period}): return {cagr}, Sharpe {sh}, max DD {mdd}",
        "legend_pos": "Good for the client", "legend_neg": "Bad for the client", "legend_zero": "Negligible",
        "legend_beta": "· β: financed in line with the fund's equity exposure, so equity risk is unchanged.",
        "b_mix": "<b>Behaves like {mix}.</b> Against that mix: {a} a year (t = {t}; about 2 is needed to call it value added).",
        "b_recent": "Last {n} months: {a} a year (t = {t}).",
        "b_risk": "<b>Risk and fees:</b> max drawdown {m1} against {m2} for the mix; volatility {v1} against {v2}.",
        "b_cost": "MER {m1} against about {m2} for the mix.",
        "b_lowr2": "<b>Caution:</b> the mix explains only {r2} of the fund's moves; value added includes exposures the basic ETFs do not cover. See the full review.",
        "k_alpha": "Annual value added against the same-exposure mix", "k_t": "t = {t}",
        "k_recent": "Annual value added, last {n} months",
        "k_mer": "MER, against about {m} for the mix",
        "k_mdd": "Max drawdown, against {m} for the mix",
        "read": "How to read the grid.",
        "read_txt": "The sign of the result depends mostly on what is sold. Financed entirely from bonds, a 10% addition changes return by {fi} pts a year; entirely from equities, by {eq} pts. In every cell, replacing the fund with the same-exposure mix gives nearly the same result: the gap is only {lo} to {hi} pts a year.",
        "next": "Next steps",
        "n_not": ["<b>New money:</b> get the exposure directly with the ETF mix ({mix}).",
                  "<b>Existing holders:</b> no forced sale that would realise gains; count the fund as {eq}% equity in risk reports."],
        "n_consider": ["<b>If added:</b> keep it small (5% at most), financed in line with its equity exposure (β column).",
                       "<b>Monitoring:</b> rerun quarterly; look for value added with t ≥ 2."],
        "n_add": ["<b>Implementation:</b> start with the size and financing that improve Sharpe without raising equity risk (β column).",
                  "<b>Monitoring:</b> rerun quarterly; review if 36-month value added turns negative."],
        "foot": "Historical simulations on monthly data, net of fund fees, before platform fees and taxes; not client results. Same-exposure mix: returns-based style analysis (Sharpe, 1992) on the portfolio's holdings and T-bills, weights positive and summing to 100%. Value added: monthly difference, annualised, Newey-West t (3 lags). Risk-free: {rf}. Generated by Quant Backtest Studio on {d}.",
        "tbill": "T-bills", "and": " and ", "pron_one": "", "pron_many": "",
        "na": "n/a", "pts": "pts",
    },
}
MONTHS_FR = ["janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août", "septembre",
             "octobre", "novembre", "décembre"]
PROFILE_FR = {"Balanced": "équilibré", "Growth": "croissance", "Max Growth": "croissance maximale",
              "Conservative": "prudent", "Income": "revenu", "100% Equities": "100 % actions",
              "100% Bonds": "100 % obligations"}
REB_FR = {"monthly": "mensuel", "quarterly": "trimestriel", "annual": "annuel", "semiannual": "semestriel",
          "none": "aucun", "never": "aucun"}


def _num(x, dp=2, sign=True, lang="fr"):
    if x is None or x != x:
        return TXT[lang]["na"]
    v = round(float(x), dp)
    s = f"{0:.{dp}f}" if v == 0 else (f"{v:+.{dp}f}" if sign else f"{v:.{dp}f}")
    s = s.replace("-", "−")
    return s.replace(".", ",") if lang == "fr" else s


def _pct(x, dp=1, sign=False, lang="fr"):
    if x is None or x != x:
        return TXT[lang]["na"]
    return _num(x * 100, dp, sign, lang) + (" %" if lang == "fr" else "%")


def mix_text(mix: Mix, lang="fr", top=3) -> str:
    items = sorted(mix.weights.items(), key=lambda kv: -kv[1])
    parts = []
    for t, w in items[:top]:
        lab = TXT[lang]["tbill"] if t == TBILL else t
        parts.append(f"{_num(w * 100, 0, False, lang)}{chr(160) if lang == 'fr' else ''}% {lab}")
    rest = sum(w for _, w in items[top:])
    if rest > 0.005:
        parts.append(f"{_num(rest * 100, 0, False, lang)}{chr(160) if lang == 'fr' else ''}% " +
                     ("autres" if lang == "fr" else "other"))
    return ", ".join(parts[:-1]) + TXT[lang]["and"] + parts[-1] if len(parts) > 1 else parts[0]


def overall(op: OnePager) -> str:
    vs = {cv.verdict for cv in op.candidates}
    if vs == {"not"}:
        return "not"
    if vs == {"add"}:
        return "add"
    return "mixed" if len(vs) > 1 else vs.pop()


def split_label(lab: str, cv: CandidateVerdict, lang="fr") -> str:
    if lab != "beta":
        return lab
    b = (1 - cv.mix.equity_share) * 100
    return TXT[lang]["beta"].format(b=f"{b:.0f}", e=f"{100 - b:.0f}")


# ----------------------------------------------------------------------
# Sensitivity table: one statistic per block, size x financing split
# (the layout the desk uses: Δ CAGR, Δ Sharpe, Δ max drawdown, Δ volatility)
# ----------------------------------------------------------------------
SENS_SPLITS = ("100/0", "75/25", "50/50", "25/75", "0/100")
REF_SIZE, REF_SPLIT = 0.10, "50/50"     # the reference cell, boxed
# key, label key, multiplier, decimals, lower is better
SENS_STATS = (("d_cagr", "s_cagr", 100, 2, False), ("d_sharpe", "s_sharpe", 1, 3, False),
              ("d_mdd", "s_mdd", 100, 2, False), ("d_vol", "s_vol", 100, 2, True))
SCALE_GOOD, SCALE_BAD, SCALE_ZERO = (0x63, 0xBE, 0x7B), (0xF8, 0x69, 0x6B), (0xFF, 0xFF, 0xFF)


def _scale(v: float, top: float, lower_better: bool) -> str:
    """Excel-style two-colour scale around zero, per statistic block."""
    if v is None or v != v or top <= 0:
        return "#FFFFFF"
    t = min(abs(v) / top, 1.0) * 0.9
    good = (v < 0) if lower_better else (v > 0)
    end = SCALE_GOOD if good else SCALE_BAD
    return "#%02X%02X%02X" % tuple(int(a + (b - a) * t) for a, b in zip(SCALE_ZERO, end))


def sensitivity(cv: "CandidateVerdict", lang: str = "fr") -> List[Dict[str, Any]]:
    """Rows of the sensitivity table: one per (statistic, size), with the
    formatted value, raw value and fill colour of each financing split."""
    g = cv.grid if cv.grid is not None else pd.DataFrame()
    if g.empty:
        return []
    T = TXT[lang]
    sizes = list(dict.fromkeys(g["size"]))
    rows = []
    for key, lab, mult, dp, lower in SENS_STATS:
        block = g[g["feasible"] & g["split"].isin(SENS_SPLITS)]
        top = float(block[key].abs().max()) if len(block) else 0.0
        for size in sizes:
            cells = {}
            for sp in SENS_SPLITS:
                r = g[(abs(g["size"] - size) < 1e-9) & (g["split"] == sp)]
                if r.empty or not bool(r.iloc[0]["feasible"]):
                    cells[sp] = {"text": T["na"], "value": None, "fill": "#E9E2D4"}
                    continue
                v = float(r.iloc[0][key])
                cells[sp] = {"text": _num(v * mult, dp, True, lang), "value": v,
                             "fill": _scale(v, top, lower)}
            rows.append({"stat": key, "label": T[lab], "size": size,
                         "size_text": _num(size * 100, 0, False, lang) + (" %" if lang == "fr" else "%"),
                         "cells": cells, "first": size == sizes[0], "last": size == sizes[-1],
                         "ref_row": abs(size - REF_SIZE) < 1e-9})
    return rows


def reference_points(cv: "CandidateVerdict", lang: str = "fr") -> List[str]:
    """The reference cell (10% at 50/50) in four plain sentences."""
    g = cv.grid
    if g is None or g.empty:
        return []
    r = g[(abs(g["size"] - REF_SIZE) < 1e-9) & (g["split"] == REF_SPLIT) & g["feasible"]]
    if r.empty:
        return []
    r = r.iloc[0]
    T = TXT[lang]
    up = lambda v: v > 0
    pts = lambda v, dp=2: _num(abs(v) * 100, dp, False, lang)
    return [T["rp_cagr_up" if up(r["d_cagr"]) else "rp_cagr_down"].format(v=pts(r["d_cagr"])),
            T["rp_sharpe_up" if up(r["d_sharpe"]) else "rp_sharpe_down"].format(
                v=_num(abs(r["d_sharpe"]), 3, False, lang)),
            T["rp_mdd_up" if up(r["d_mdd"]) else "rp_mdd_down"].format(v=pts(r["d_mdd"])),
            T["rp_vol_down" if r["d_vol"] < 0 else "rp_vol_up"].format(v=pts(r["d_vol"])),
            T["rp_edge"].format(v=_num(r["edge_cagr"] * 100, 2, True, lang))]


# ----------------------------------------------------------------------
# PDF (reportlab, one Letter page)
# ----------------------------------------------------------------------
INK, RED, SAND, MUTED, CHAR, RULE = "#1A1A1A", "#E41C23", "#F5F0E7", "#6B655C", "#3F3A34", "#DED8CC"
GOOD, BAD = (0xBF, 0xDD, 0xD0), (0xF1, 0xC2, 0xBC)


def tint(ds: float) -> str:
    if ds is None or ds != ds or abs(ds) < 0.0025:
        return "#FFFDF8"
    t = min(abs(ds) / 0.06, 1.0)
    a = (0xFF, 0xFD, 0xF8)
    b = GOOD if ds > 0 else BAD
    return "#%02X%02X%02X" % tuple(int(x + (y - x) * t) for x, y in zip(a, b))


def _fonts() -> Tuple[str, str]:
    """DejaVu Sans (shipped with matplotlib) covers − ≈ β → and French
    accents; Helvetica is the fallback."""
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    try:
        import matplotlib
        d = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf")
        if "QBS-Sans" not in pdfmetrics.getRegisteredFontNames():
            pdfmetrics.registerFont(TTFont("QBS-Sans", os.path.join(d, "DejaVuSans.ttf")))
            pdfmetrics.registerFont(TTFont("QBS-Sans-Bold", os.path.join(d, "DejaVuSans-Bold.ttf")))
            from reportlab.lib.fonts import addMapping
            addMapping("QBS-Sans", 0, 0, "QBS-Sans")
            addMapping("QBS-Sans", 1, 0, "QBS-Sans-Bold")
            addMapping("QBS-Sans", 0, 1, "QBS-Sans")
            addMapping("QBS-Sans", 1, 1, "QBS-Sans-Bold")
        return "QBS-Sans", "QBS-Sans-Bold"
    except Exception:
        return "Helvetica", "Helvetica-Bold"


def _today(lang: str) -> str:
    d = date.today()
    return f"{MONTHS_FR[d.month - 1]} {d.year}" if lang == "fr" else f"{d:%B %Y}"


def _sens_table(cv: "CandidateVerdict", gw: float, lang: str, st: Dict[str, Any], narrow: bool):
    """The desk's sensitivity layout as a reportlab table."""
    from reportlab.lib import colors
    from reportlab.lib.units import inch
    from reportlab.platypus import Paragraph, Table, TableStyle
    T = TXT[lang]
    rows_ = sensitivity(cv, lang)
    lab_w = (0.84 if narrow else 2.3) * inch
    size_w = (0.42 if narrow else 0.6) * inch
    sw = (gw - lab_w - size_w) / len(SENS_SPLITS)
    from reportlab.lib.styles import ParagraphStyle
    hd = ParagraphStyle("sh", parent=st["th"], textColor=colors.HexColor("#F5F0E7"))
    lab_st = ParagraphStyle("sl", parent=st["cell"], alignment=0, fontSize=6.6 if narrow else 7.6,
                            leading=7.8 if narrow else 9)
    cell = ParagraphStyle("sc", parent=st["cell"], fontSize=6.8 if narrow else 7.6)
    data = [[Paragraph(T["s_stat"], hd), Paragraph(T["s_size"], hd), Paragraph(T["s_fin"], hd)] + [""] * 4,
            ["", ""] + [Paragraph(sp, hd) for sp in SENS_SPLITS]]
    sty = [("BACKGROUND", (0, 0), (-1, 1), colors.HexColor(INK)), ("SPAN", (0, 0), (0, 1)),
           ("SPAN", (1, 0), (1, 1)), ("SPAN", (2, 0), (-1, 0)), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
           ("TOPPADDING", (0, 0), (-1, -1), 1.6), ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
           ("LEFTPADDING", (0, 0), (-1, -1), 2), ("RIGHTPADDING", (0, 0), (-1, -1), 2)]
    for k, r in enumerate(rows_):
        ri = k + 2
        line = [Paragraph(f"<b>{r['label']}</b>", lab_st) if r["first"] else "", Paragraph(r["size_text"], cell)]
        for ci, sp in enumerate(SENS_SPLITS, 2):
            c = r["cells"][sp]
            ref = r["ref_row"] and sp == REF_SPLIT
            line.append(Paragraph(f"<b>{c['text']}</b>" if ref else c["text"], cell))
            sty.append(("BACKGROUND", (ci, ri), (ci, ri), colors.HexColor(c["fill"])))
            if ref:
                sty.append(("BOX", (ci, ri), (ci, ri), 1.1, colors.HexColor(INK)))
        data.append(line)
        if r["first"]:
            n_rows = sum(1 for x in rows_ if x["stat"] == r["stat"])
            sty.append(("SPAN", (0, ri), (0, ri + n_rows - 1)))
        if r["last"]:
            sty.append(("LINEBELOW", (0, ri), (-1, ri), 0.8, colors.HexColor(INK)))
    t = Table(data, colWidths=[lab_w, size_w] + [sw] * len(SENS_SPLITS))
    t.setStyle(TableStyle(sty))
    return t


def pdf(op: OnePager, lang: str = "fr") -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.platypus import (KeepInFrame, Paragraph, SimpleDocTemplate, Spacer, Table,
                                    TableStyle)
    T = TXT[lang]
    reg, bold = _fonts()
    st = {
        "eye": ParagraphStyle("eye", fontName=bold, fontSize=7.2, leading=9, textColor=colors.HexColor(RED)),
        "h1": ParagraphStyle("h1", fontName=bold, fontSize=15.5, leading=18.5, textColor=colors.HexColor(INK)),
        "sub": ParagraphStyle("sub", fontName=reg, fontSize=7.8, leading=10, textColor=colors.HexColor(MUTED)),
        "banner": ParagraphStyle("banner", fontName=reg, fontSize=9, leading=12, textColor=colors.HexColor(SAND)),
        "h2": ParagraphStyle("h2", fontName=bold, fontSize=9.6, leading=12, textColor=colors.HexColor(INK),
                             spaceBefore=6, spaceAfter=3),
        "body": ParagraphStyle("body", fontName=reg, fontSize=8.3, leading=10.8, textColor=colors.HexColor(INK)),
        "bul": ParagraphStyle("bul", fontName=reg, fontSize=8.3, leading=10.8, textColor=colors.HexColor(INK),
                              leftIndent=9, bulletIndent=0, spaceAfter=2),
        "small": ParagraphStyle("small", fontName=reg, fontSize=7.6, leading=9.6, textColor=colors.HexColor(CHAR)),
        "kv": ParagraphStyle("kv", fontName=bold, fontSize=12.5, leading=14.5, textColor=colors.HexColor(INK)),
        "kvr": ParagraphStyle("kvr", fontName=bold, fontSize=12.5, leading=14.5, textColor=colors.HexColor(RED)),
        "kl": ParagraphStyle("kl", fontName=reg, fontSize=7, leading=8.6, textColor=colors.HexColor(MUTED)),
        "cell": ParagraphStyle("cell", fontName=reg, fontSize=7.3, leading=8.8, alignment=TA_CENTER,
                               textColor=colors.HexColor(INK)),
        "th": ParagraphStyle("th", fontName=bold, fontSize=7, leading=8.4, alignment=TA_CENTER,
                             textColor=colors.HexColor(MUTED)),
        "gt": ParagraphStyle("gt", fontName=bold, fontSize=8.2, leading=10),
        "foot": ParagraphStyle("foot", fontName=reg, fontSize=6.4, leading=8, textColor=colors.HexColor(MUTED)),
    }
    cvs = op.candidates[:2]
    names = T["and"].join(cv.name for cv in cvs) if cvs else "—"
    ov = overall(op)
    p = PROFILE_FR.get(op.profile_label, op.profile_label).lower() if lang == "fr" else op.profile_label
    key = {"not": "title_not", "add": "title_add"}.get(ov, "title_mixed")
    pron = T["pron_many"] if len(cvs) > 1 else T["pron_one"]
    title = T[key].format(names=names, p=f"{p} {op.profile_mix}", pron=pron)
    title = title.replace("ne pas l’ ajouter", "ne pas l’ajouter").replace("ne pas  ajouter", "ne pas ajouter")
    reb = REB_FR.get(str(op.rebalance).lower(), op.rebalance) if lang == "fr" else op.rebalance
    flow: List[Any] = []
    head = [Paragraph(T["eyebrow"].format(d=_today(lang)).upper(), st["eye"]), Spacer(1, 2),
            Paragraph(title, st["h1"]), Spacer(1, 2),
            Paragraph(T["sub"].format(period=op.period, reb=reb), st["sub"])]
    ht = Table([[head]], colWidths=[7.5 * inch])
    ht.setStyle(TableStyle([("LINEBEFORE", (0, 0), (0, 0), 4, colors.HexColor(RED)),
                            ("LEFTPADDING", (0, 0), (-1, -1), 9), ("TOPPADDING", (0, 0), (-1, -1), 0),
                            ("BOTTOMPADDING", (0, 0), (-1, -1), 0)]))
    flow += [ht, Spacer(1, 7)]

    # banner
    if ov in ("not", "add"):
        bk = "banner_" + ov
        which = ""
    else:
        bk = "banner_consider" if any(cv.verdict == "consider" for cv in cvs) else "banner_not"
        which = " (" + ", ".join(f"{cv.name} : {T['verdict'][cv.verdict].lower()}" if lang == "fr"
                                 else f"{cv.name}: {T['verdict'][cv.verdict].lower()}" for cv in cvs) + ")"
    bt = Table([[Paragraph(T[bk].format(which=which), st["banner"])]], colWidths=[7.5 * inch])
    bt.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(INK)),
                            ("LINEBEFORE", (0, 0), (0, 0), 5, colors.HexColor(RED)),
                            ("LEFTPADDING", (0, 0), (-1, -1), 10), ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                            ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 7)]))
    flow += [bt, Spacer(1, 4)]

    # why + numbers
    bullets = []
    for cv in cvs:
        pre = f"{cv.name} — " if len(cvs) > 1 else ""
        bullets.append(Paragraph(pre + T["b_mix"].format(mix=mix_text(cv.mix, lang),
                                                         a=_pct(cv.va["alpha"], 1, True, lang),
                                                         t=_num(cv.va["t"], 2, False, lang)), st["bul"], bulletText="•"))
        if cv.va.get("recent_months"):
            bullets[-1] = Paragraph(bullets[-1].text + " " + T["b_recent"].format(
                n=cv.va["recent_months"], a=_pct(cv.va["alpha_recent"], 1, True, lang),
                t=_num(cv.va["t_recent"], 2, False, lang)), st["bul"], bulletText="•")
        risk = T["b_risk"].format(m1=_pct(cv.stats.get("Max drawdown"), 1, False, lang),
                                  m2=_pct(cv.mix_stats.get("Max drawdown"), 1, False, lang),
                                  v1=_pct(cv.stats.get("Volatility"), 1, False, lang),
                                  v2=_pct(cv.mix_stats.get("Volatility"), 1, False, lang))
        if cv.mer is not None:
            risk += " " + T["b_cost"].format(
                m1=_pct(cv.mer, 2, False, lang),
                m2=_pct(cv.mix_mer if cv.mix_mer is not None else 0.001, 2, False, lang))
        bullets.append(Paragraph(pre + risk, st["bul"], bulletText="•"))
        if cv.mix.r2 == cv.mix.r2 and cv.mix.r2 < MIN_R2:
            bullets.append(Paragraph(pre + T["b_lowr2"].format(r2=_pct(cv.mix.r2, 0, False, lang)),
                                     st["bul"], bulletText="•"))
    left = [Paragraph(f'<font color="{RED}">1.</font> {T["why"]}', st["h2"])] + bullets
    kpis = []
    for cv in cvs:
        pre = f"{cv.name} · " if len(cvs) > 1 else ""
        kpis.append((_pct(cv.va["alpha"], 1, True, lang), pre + T["k_alpha"] + " (" + T["k_t"].format(
            t=_num(cv.va["t"], 2, False, lang)) + ")", cv.va["alpha"] < 0))
    cv0 = cvs[0] if cvs else None
    if cv0 is not None and cv0.va.get("recent_months"):
        kpis.append((_pct(cv0.va["alpha_recent"], 1, True, lang),
                     (f"{cv0.name} · " if len(cvs) > 1 else "") + T["k_recent"].format(n=cv0.va["recent_months"]),
                     cv0.va["alpha_recent"] < 0))
    if cv0 is not None and cv0.mer is not None and len(kpis) < 3:
        kpis.append((_pct(cv0.mer, 2, False, lang), T["k_mer"].format(
            m=_pct(cv0.mix_mer if cv0.mix_mer is not None else 0.001, 2, False, lang)), False))
    if cv0 is not None and len(kpis) < 3:
        kpis.append((_pct(cv0.stats.get("Max drawdown"), 1, False, lang),
                     T["k_mdd"].format(m=_pct(cv0.mix_stats.get("Max drawdown"), 1, False, lang)), True))
    krows = [[[Paragraph(v, st["kvr"] if red else st["kv"]), Paragraph(l, st["kl"])]] for v, l, red in kpis[:3]]
    kt = Table(krows, colWidths=[1.75 * inch])
    kt.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(SAND)),
                            ("LINEABOVE", (0, 0), (-1, -1), 2, colors.HexColor(CHAR)),
                            ("LEFTPADDING", (0, 0), (-1, -1), 7), ("TOPPADDING", (0, 0), (-1, -1), 3),
                            ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
    right = [Paragraph(f'<font color="{RED}">2.</font> {T["numbers"]}', st["h2"]), kt]
    two = Table([[left, right]], colWidths=[5.6 * inch, 1.9 * inch])
    two.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0),
                             ("RIGHTPADDING", (0, 0), (0, 0), 12)]))
    flow += [two]

    # grids
    base = op.base
    ib = T["impact_base"].format(cagr=_pct(base.get("CAGR"), 1, False, lang), sh=_num(base.get("Sharpe"), 2, False, lang),
                                 mdd=_pct(base.get("Max drawdown"), 1, False, lang)) if base else ""
    if len(cvs) > 1:
        ib = ""
    flow += [Paragraph(f'<font color="{RED}">3.</font> ' + T["impact"].format(p=p, mix=op.profile_mix) + ib, st["h2"]),
             Paragraph(T["grid_intro"], st["small"]), Spacer(1, 3)]
    gw = 7.5 * inch if len(cvs) == 1 else 3.68 * inch
    grids = []
    for i, cv in enumerate(cvs):
        g = cv.grid if cv.grid is not None else pd.DataFrame()
        col = CHAR if i == 0 else RED
        gt_ = ParagraphStyle("gt%d" % i, parent=st["gt"], textColor=colors.HexColor(col))
        lab = f"{cv.name} · " + (f"actions {_num(cv.mix.equity_share * 100, 0, False, lang)} %"
                                  if lang == "fr" else f"equity {cv.mix.equity_share * 100:.0f}%")
        f0 = g[g["feasible"]] if len(g) else g
        if len(f0):
            r0 = f0.iloc[0]
            lab += f'<br/><font name="{reg}" size="6.8" color="{MUTED}">' + T["grid_base"].format(
                period=cv.grid_period, cagr=_pct(r0["base_cagr"], 1, False, lang),
                sh=_num(r0["base_sharpe"], 2, False, lang), mdd=_pct(r0["base_mdd"], 1, False, lang)) + "</font>"
        cap = Table([[Paragraph(lab, gt_)]], colWidths=[gw])
        cap.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, -1), 1.5, colors.HexColor(col)),
                                 ("LEFTPADDING", (0, 0), (-1, -1), 0), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]))
        grids.append([cap, Spacer(1, 2), _sens_table(cv, gw, lang, st, len(cvs) > 1)])
    if grids:
        gt = Table([grids], colWidths=[gw + (0.14 * inch if len(grids) > 1 else 0)] * len(grids))
        gt.setStyle(TableStyle([("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                                ("VALIGN", (0, 0), (-1, -1), "TOP")]))
        flow.append(gt)
    leg = (f'<font color="#63BE7B">■</font> {T["legend_pos"]}   <font color="#F8696B">■</font> {T["legend_neg"]}   '
           f'· {T["s_ref"]}')
    flow += [Spacer(1, 3), Paragraph(leg, st["small"])]

    # how to read
    if cvs and cvs[0].grid is not None:
        g = pd.concat([cv.grid for cv in cvs if cv.grid is not None])
        g = g[g["feasible"]]
        g10 = g[(g["size"] - 0.10).abs() < 1e-9]
        fi = g10[g10["split"] == "100/0"]["d_cagr"]
        eq = g10[g10["split"] == "0/100"]["d_cagr"]
        rng_ = lambda s: (_num(s.min() * 100, 2, True, lang) + (" à " if lang == "fr" else " to ")
                          + _num(s.max() * 100, 2, True, lang)) if len(s) > 1 and s.min() != s.max() \
            else _num(s.iloc[0] * 100, 2, True, lang) if len(s) else T["na"]
        if len(g):
            txt = T["read_txt"].format(fi=rng_(fi), eq=rng_(eq), lo=_num(g["edge_cagr"].min() * 100, 2, True, lang),
                                       hi=_num(g["edge_cagr"].max() * 100, 2, True, lang))
            rt = Table([[Paragraph(f"<b>{T['read']}</b> " + txt, st["body"])]], colWidths=[7.5 * inch])
            rt.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(SAND)),
                                    ("LEFTPADDING", (0, 0), (-1, -1), 9), ("RIGHTPADDING", (0, 0), (-1, -1), 9),
                                    ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
            flow += [Spacer(1, 5), rt]

    # next steps
    if cvs:
        vk = "n_" + ("not" if ov == "not" else "add" if ov == "add" else
                     "consider" if any(cv.verdict == "consider" for cv in cvs) else "not")
        eqs = "/".join(f"{cv.mix.equity_share * 100:.0f}" for cv in cvs)
        flow.append(Paragraph(f'<font color="{RED}">4.</font> {T["next"]}', st["h2"]))
        for s_ in T[vk]:
            flow.append(Paragraph(s_.format(mix=mix_text(cvs[0].mix, lang), eq=eqs), st["bul"], bulletText="•"))

    notes = " ".join(op.notes)
    flow += [Spacer(1, 5), Paragraph(T["foot"].format(rf=op.rf_label, d=date.today().isoformat())
                                     + (" " + notes if notes else ""), st["foot"])]

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=letter, leftMargin=0.5 * inch, rightMargin=0.5 * inch,
                            topMargin=0.45 * inch, bottomMargin=0.45 * inch,
                            title=title, author="Quant Backtest Studio")
    frame_h = letter[1] - 0.9 * inch
    doc.build([KeepInFrame(7.5 * inch, frame_h, flow, mode="shrink")])
    return buf.getvalue()


# ----------------------------------------------------------------------
# Excel (the grid behind the page)
# ----------------------------------------------------------------------
def workbook(op: OnePager, lang: str = "fr") -> bytes:
    T = TXT[lang]
    buf = io.BytesIO()
    summ = []
    for cv in op.candidates:
        summ.append({"Security": cv.name, "Verdict": T["verdict"][cv.verdict],
                     "Same-exposure mix": mix_text(cv.mix, "en"),
                     "Mix equity share": cv.mix.equity_share, "Mix R²": cv.mix.r2,
                     "Value added a year": cv.va["alpha"], "t-stat": cv.va["t"],
                     f"Value added a year, last {RECENT_MONTHS}m": cv.va["alpha_recent"],
                     f"t-stat, last {RECENT_MONTHS}m": cv.va["t_recent"],
                     "Months": cv.va["months"], "MER": cv.mer, "Mix MER": cv.mix_mer,
                     "Max drawdown": cv.stats.get("Max drawdown"), "Mix max drawdown": cv.mix_stats.get("Max drawdown")})
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        pd.DataFrame(summ).to_excel(xw, sheet_name="Verdict", index=False)
        for cv in op.candidates:
            if cv.grid is None:
                continue
            g = cv.grid.copy()
            g.insert(0, "security", cv.name)
            g["split"] = [split_label(s, cv, "en") for s in g["split"]]
            g.to_excel(xw, sheet_name=f"{cv.ticker[:20]} grid", index=False)
        ws = xw.book["Verdict"]
        for col in ws.columns:
            ws.column_dimensions[col[0].column_letter].width = 18
        for cv in op.candidates:
            _sens_sheet(xw.book, cv, op, lang)
        xw.book.move_sheet("Verdict", offset=-len(xw.book.sheetnames))
    return buf.getvalue()


def _sens_sheet(wb, cv: CandidateVerdict, op: OnePager, lang: str) -> None:
    """The sensitivity table on its own sheet, in the desk's layout."""
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    rows = sensitivity(cv, lang)
    if not rows:
        return
    T = TXT[lang]
    ws = wb.create_sheet(f"{cv.ticker[:18]} sensitivity", 1)
    p = PROFILE_FR.get(op.profile_label, op.profile_label) if lang == "fr" else op.profile_label
    ws["A1"] = T["s_title"].format(name=cv.name, p=f"{p} {op.profile_mix}")
    ws["A1"].font = Font(bold=True, size=14, color=RED[1:])
    ws["A2"] = T["grid_intro"] + " " + T["s_ref"]
    ws["A2"].font = Font(italic=True, color=MUTED[1:])
    dark = PatternFill("solid", fgColor=INK[1:])
    white = Font(bold=True, color="F5F0E7")
    ws.cell(4, 1, T["s_stat"]); ws.cell(4, 2, T["s_size"]); ws.cell(4, 3, T["s_fin"])
    ws.merge_cells(start_row=4, start_column=3, end_row=4, end_column=2 + len(SENS_SPLITS))
    for j, sp in enumerate(SENS_SPLITS, 3):
        ws.cell(5, j, sp)
    for r in (4, 5):
        for j in range(1, 3 + len(SENS_SPLITS)):
            c = ws.cell(r, j)
            c.fill, c.font = dark, white
            c.alignment = Alignment(horizontal="center" if j > 1 else "left")
    thin, thick = Side(style="thin", color=INK[1:]), Side(style="medium", color=INK[1:])
    for k, r in enumerate(rows):
        ri = 6 + k
        ws.cell(ri, 1, r["label"]).font = Font(bold=r["first"])
        ws.cell(ri, 2, r["size_text"]).alignment = Alignment(horizontal="center")
        for j, sp in enumerate(SENS_SPLITS, 3):
            c = r["cells"][sp]
            cell = ws.cell(ri, j, c["text"])
            cell.fill = PatternFill("solid", fgColor=c["fill"][1:])
            cell.alignment = Alignment(horizontal="center")
            if r["ref_row"] and sp == REF_SPLIT:
                cell.font = Font(bold=True, italic=True)
                cell.border = Border(left=thick, right=thick, top=thick, bottom=thick)
        if r["last"]:
            for j in range(1, 3 + len(SENS_SPLITS)):
                b = ws.cell(ri, j).border
                ws.cell(ri, j).border = Border(left=b.left, right=b.right, top=b.top, bottom=thin)
    pts = reference_points(cv, lang)
    ri = 7 + len(rows)
    ws.cell(ri, 1, T["en_gros"] + " (10 %, 50/50)" if lang == "fr" else T["en_gros"] + " (10%, 50/50)").font = Font(bold=True)
    for i, t in enumerate(pts, 1):
        ws.cell(ri + i, 1, f"{i}. {t}")
    ws.column_dimensions["A"].width = 40
    ws.column_dimensions["B"].width = 8
    for j in range(3, 3 + len(SENS_SPLITS)):
        ws.column_dimensions[chr(64 + j)].width = 11
