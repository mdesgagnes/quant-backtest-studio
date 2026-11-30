"""The one-page verdict as a PowerPoint deck (python-pptx), French or English.

Ten 16:9 slides built from the same `OnePager` as the PDF: verdict, what the
funds really hold, value added against the same-exposure mix, the desk's
sensitivity table for each fund (size x financing, one block per
statistic), what drives the result, next steps and method. Tables are
native PowerPoint tables (editable); charts are images.
"""
from __future__ import annotations

import io
import re
from typing import Optional


from . import onepager as OP

W, H = 13.333, 7.5
INK, RED, SAND, MUTED, CHAR, RULE, DARK = "1A1A1A", "E41C23", "F5F0E7", "6B655C", "3F3A34", "DED8CC", "161513"
GREEN = "1F6F5C"
FONT = "Calibri"

PPT = {
    "fr": {
        "deck_eye": "Contrôle diligent · portefeuilles modèles · {d}",
        "cover_sub": "Profil {p} {mix} · données mensuelles en $ CA · {period}",
        "verdict_word": "Verdict",
        "s2_eye": "Sommaire", "s2_title": "Le verdict en une page",
        "s3_eye": "Ce que détiennent vraiment les fonds", "s3_title": "Chaque fonds se comporte comme un mélange de FNB à faible coût",
        "s4_eye": "Valeur ajoutée", "s4_title": "Le fonds contre son mélange équivalent",
        "s4_note": "Croissance de 100 $ ; trait plein : le fonds ; pointillé : le mélange de même exposition.",
        "s5_eye": "Persistance", "s5_title": "L’écart cumulatif par rapport au mélange",
        "s5_note": "Rendement cumulatif du fonds au-dessus (ou au-dessous) de son mélange équivalent.",
        "s6_eye": "Analyse de sensibilité · {name}", "s6_title": "Ajout de {name} au profil {p} {mix}",
        "s8_eye": "Ce qui explique le résultat · ajout de 10 %", "s8_title": "Le financement explique l’impact ; le fonds ajoute peu",
        "s9_eye": "Recommandation", "s9_title": "Prochaines étapes",
        "s10_eye": "Méthodologie", "s10_title": "Comment les chiffres ont été calculés",
        "measure": "Mesure", "mix_row": "Mélange équivalent", "eq_row": "Part actions du mélange",
        "r2_row": "R² (part des variations expliquée)", "va_row": "Valeur ajoutée par an (t)",
        "recent_row": "Valeur ajoutée, 36 derniers mois (t)", "mdd_row": "Perte maximale : fonds / mélange",
        "vol_row": "Volatilité : fonds / mélange", "mer_row": "RFG : fonds / mélange",
        "split": "Obligations / actions", "fund_d": "{n} : Δ rendement", "mix_d": "Mélange : Δ rendement",
        "edge": "Écart dû au fonds", "deq": "Δ part actions",
        "s8_notes": ["Financé par les obligations, l’ajout augmente le rendement parce que les obligations ont rapporté moins que l’encaisse sur la période, mais il augmente aussi le risque actions.",
                     "Financé par les actions, il réduit le risque actions et coûte du rendement.",
                     "Dans chaque scénario, le mélange équivalent donne presque le même résultat que le fonds."],
        "source": "Source : Quant Backtest Studio · rendements totaux mensuels en $ CA · {period}",
        "method": ["Mélange équivalent : analyse de style (Sharpe, 1992) sur les placements du portefeuille, les FNB de base de la firme et les bons du Trésor ; poids positifs totalisant 100 %.",
                   "Valeur ajoutée : écart mensuel entre le fonds et le mélange, annualisé ; statistique t de Newey-West (3 retards). Environ 2 est requis pour conclure à une valeur ajoutée.",
                   "Règle : Ajouter si valeur ajoutée positive avec t ≥ 2 (À considérer si les 36 derniers mois sont nettement négatifs) ; À considérer si t ≥ 1 ; sinon Non justifié.",
                   "Scénarios : ajout de 5, 10 et 15 % financé selon cinq répartitions obligations / actions, rééquilibrage {reb}, mêmes calculs que la revue de titres.",
                   "Limites : simulations historiques nettes des frais des fonds, avant frais de plateforme et impôts ; résultats non garantis ; périodes courtes pour les fonds récents."],
        "kpi_t": "t = {t}",
    },
    "en": {
        "deck_eye": "Due diligence · model portfolios · {d}",
        "cover_sub": "{p} {mix} profile · monthly data in CAD · {period}",
        "verdict_word": "Verdict",
        "s2_eye": "Summary", "s2_title": "The verdict on one page",
        "s3_eye": "What the funds really hold", "s3_title": "Each fund behaves like a low-cost ETF mix",
        "s4_eye": "Value added", "s4_title": "The fund against its same-exposure mix",
        "s4_note": "Growth of $100; solid: the fund; dashed: the same-exposure mix.",
        "s5_eye": "Persistence", "s5_title": "The cumulative gap to the mix",
        "s5_note": "The fund's cumulative return above (or below) its same-exposure mix.",
        "s6_eye": "Sensitivity analysis · {name}", "s6_title": "Adding {name} to the {p} {mix} profile",
        "s8_eye": "What drives the result · 10% addition", "s8_title": "Financing explains the impact; the fund adds little",
        "s9_eye": "Recommendation", "s9_title": "Next steps",
        "s10_eye": "Method", "s10_title": "How the numbers were built",
        "measure": "Measure", "mix_row": "Same-exposure mix", "eq_row": "Mix equity share",
        "r2_row": "R² (share of moves explained)", "va_row": "Value added a year (t)",
        "recent_row": "Value added, last 36 months (t)", "mdd_row": "Max drawdown: fund / mix",
        "vol_row": "Volatility: fund / mix", "mer_row": "MER: fund / mix",
        "split": "Bonds / equities", "fund_d": "{n}: Δ return", "mix_d": "Mix: Δ return",
        "edge": "Gap due to the fund", "deq": "Δ equity share",
        "s8_notes": ["Financed from bonds, the addition raises return because bonds earned less than cash over the period, but it also raises equity risk.",
                     "Financed from equities, it lowers equity risk and costs return.",
                     "In every scenario the same-exposure mix gives nearly the same result as the fund."],
        "source": "Source: Quant Backtest Studio · monthly total returns in CAD · {period}",
        "method": ["Same-exposure mix: returns-based style analysis (Sharpe, 1992) on the portfolio's holdings, the firm's building-block ETFs and T-bills; weights positive and summing to 100%.",
                   "Value added: monthly gap between the fund and the mix, annualised; Newey-West t-statistic (3 lags). About 2 is needed to call it value added.",
                   "Rule: Add if value added is positive with t ≥ 2 (Consider if the last 36 months are clearly negative); Consider if t ≥ 1; otherwise Not warranted.",
                   "Scenarios: 5, 10 and 15% added with five bond / equity financing splits, {reb} rebalancing, the same arithmetic as the Security review.",
                   "Limits: historical simulations net of fund fees, before platform fees and taxes; not guaranteed; short histories for recent funds."],
        "kpi_t": "t = {t}",
    },
}


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------
def _rgb(h):
    from pptx.dml.color import RGBColor
    return RGBColor.from_string(h.lstrip("#"))


def _runs(p, text: str, size: float, color: str, bold: bool = False, italic: bool = False):
    """Add `text` to paragraph `p`, honouring <b>...</b>; other tags dropped."""
    from pptx.util import Pt
    parts = re.split(r"(<b>.*?</b>)", text)
    for part in parts:
        if not part:
            continue
        b = part.startswith("<b>")
        t = re.sub(r"<[^>]+>", "", part)
        if not t:
            continue
        r = p.add_run()
        r.text = t
        f = r.font
        f.name, f.size, f.bold, f.italic = FONT, Pt(size), bold or b, italic
        f.color.rgb = _rgb(color)


def _box(slide, x, y, w, h, fill: Optional[str] = None, line: Optional[str] = None):
    from pptx.enum.shapes import MSO_SHAPE
    from pptx.util import Inches
    s = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    if fill:
        s.fill.solid()
        s.fill.fore_color.rgb = _rgb(fill)
    else:
        s.fill.background()
    if line:
        s.line.color.rgb = _rgb(line)
    else:
        s.line.fill.background()
    s.shadow.inherit = False
    return s


def _text(slide, x, y, w, h, lines, size=14, color=INK, bold=False, bullets=False, numbered=False,
          space=6, anchor="top", align="left", italic=False):
    from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
    from pptx.util import Inches, Pt
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.02)
    tf.margin_top = tf.margin_bottom = Inches(0.02)
    tf.vertical_anchor = {"top": MSO_ANCHOR.TOP, "middle": MSO_ANCHOR.MIDDLE, "bottom": MSO_ANCHOR.BOTTOM}[anchor]
    lines = lines if isinstance(lines, list) else [lines]
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = {"left": PP_ALIGN.LEFT, "center": PP_ALIGN.CENTER, "right": PP_ALIGN.RIGHT}[align]
        p.space_after = Pt(space)
        pre = f"{i + 1}.  " if numbered else ("•  " if bullets else "")
        _runs(p, pre + line, size, color, bold, italic)
    return tb


def _cell(cell, text, size=12, color=INK, bold=False, fill: Optional[str] = None, align="center",
          italic=False):
    from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
    from pptx.util import Inches
    cell.text = ""
    tf = cell.text_frame
    tf.word_wrap = True
    cell.margin_left = cell.margin_right = Inches(0.05)
    cell.margin_top = cell.margin_bottom = Inches(0.02)
    cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = {"left": PP_ALIGN.LEFT, "center": PP_ALIGN.CENTER, "right": PP_ALIGN.RIGHT}[align]
    _runs(p, str(text), size, color, bold, italic)
    if fill:
        cell.fill.solid()
        cell.fill.fore_color.rgb = _rgb(fill)
    else:
        cell.fill.background()


def _border(cell, sides="LRTB", color=INK, width_pt=2.0):
    """Cell borders (python-pptx has no API for them)."""
    from pptx.oxml.ns import qn
    from lxml import etree
    tcPr = cell._tc.get_or_add_tcPr()
    for s in sides:
        tag = qn(f"a:ln{s}")
        for old in tcPr.findall(tag):
            tcPr.remove(old)
        ln = etree.SubElement(tcPr, tag, w=str(int(width_pt * 12700)), cap="flat", cmpd="sng", algn="ctr")
        sf = etree.SubElement(ln, qn("a:solidFill"))
        etree.SubElement(sf, qn("a:srgbClr"), val=color)
        etree.SubElement(ln, qn("a:prstDash"), val="solid")


def _table(slide, x, y, w, rows, cols, row_h=0.32):
    from pptx.util import Inches
    gf = slide.shapes.add_table(rows, cols, Inches(x), Inches(y), Inches(w), Inches(row_h * rows))
    t = gf.table
    t.first_row = t.horz_banding = t.first_col = t.last_row = t.last_col = t.vert_banding = False
    for r in t.rows:
        r.height = Inches(row_h)
    return t


def _png(fig) -> bytes:
    import matplotlib.pyplot as plt
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return buf.getvalue()


def _growth_chart(op: OP.OnePager, lang: str) -> bytes:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cvs = op.candidates[:2]
    fig, axes = plt.subplots(1, len(cvs), figsize=(12.0, 4.3), squeeze=False)
    for ax, (i, cv) in zip(axes[0], enumerate(cvs)):
        col = "#" + (CHAR if i == 0 else RED)
        idx = cv.series.dropna().index.intersection(cv.mix.series.index)
        f = 100 * (1 + cv.series.reindex(idx)).cumprod()
        m = 100 * (1 + cv.mix.series.reindex(idx)).cumprod()
        ax.plot(f.index, f, color=col, lw=2.2, label=cv.name)
        ax.plot(m.index, m, color=col, lw=1.8, ls="--", label=("Mélange équivalent" if lang == "fr" else "Same-exposure mix"))
        ax.set_title(f"{cv.name} · {OP.mix_text(cv.mix, lang)}", fontsize=10.5, loc="left", color="#" + INK)
        _style_ax(ax)
        ax.legend(frameon=False, fontsize=9, loc="upper left")
        ax.annotate(f"{f.iloc[-1]:.0f}", (f.index[-1], f.iloc[-1]), textcoords="offset points", xytext=(4, 0),
                    fontsize=9, color=col, va="center")
        ax.annotate(f"{m.iloc[-1]:.0f}", (m.index[-1], m.iloc[-1]), textcoords="offset points", xytext=(4, 0),
                    fontsize=9, color=col, va="center", alpha=.8)
    fig.tight_layout()
    return _png(fig)


def _edge_chart(op: OP.OnePager, lang: str) -> bytes:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8.2, 4.3))
    for i, cv in enumerate(op.candidates[:2]):
        col = "#" + (CHAR if i == 0 else RED)
        idx = cv.series.dropna().index.intersection(cv.mix.series.index)
        e = (1 + cv.series.reindex(idx)).cumprod() / (1 + cv.mix.series.reindex(idx)).cumprod() - 1
        ax.plot(e.index, e * 100, color=col, lw=2.2, label=cv.name)
    ax.axhline(0, color="#B9B0A0", lw=1.2)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda v, _: (f"{v:+.0f} %".replace("-", "−") if lang == "fr" else f"{v:+.0f}%".replace("-", "−")) if v else "0"))
    _style_ax(ax)
    ax.legend(frameon=False, fontsize=10, loc="upper left")
    fig.tight_layout()
    return _png(fig)


def _style_ax(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#" + RULE)
    ax.tick_params(colors="#" + MUTED, labelsize=9)
    ax.grid(axis="y", color="#" + RULE, lw=0.8)
    ax.set_axisbelow(True)


# ----------------------------------------------------------------------
# the deck
# ----------------------------------------------------------------------
def pptx(op: OP.OnePager, lang: str = "fr") -> bytes:
    from pptx import Presentation
    from pptx.enum.shapes import MSO_SHAPE
    from pptx.util import Inches
    T, P_ = OP.TXT[lang], PPT[lang]
    cvs = op.candidates[:2]
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(W), Inches(H)
    blank = prs.slide_layouts[6]
    pname = (OP.PROFILE_FR.get(op.profile_label, op.profile_label).lower() if lang == "fr"
             else op.profile_label)
    names = T["and"].join(cv.name for cv in cvs) if cvs else "—"
    ov = OP.overall(op)
    period = op.period
    counter = [0]

    def bg(s, colour):
        f = s.background.fill
        f.solid()
        f.fore_color.rgb = _rgb(colour)

    def content(eye, title, notes="", source=None):
        s = prs.slides.add_slide(blank)
        counter[0] += 1
        bg(s, SAND)
        _box(s, 0.6, 0.42, 0.07, 0.95, fill=RED)
        _text(s, 0.8, 0.38, 11.8, 0.35, eye.upper(), 12, RED, bold=True)
        _text(s, 0.8, 0.7, 11.9, 0.75, title, 28, INK, bold=True)
        _box(s, 0.6, 6.92, 12.13, 0.012, fill=RULE)
        _text(s, 0.6, 6.98, 10.8, 0.3, source or P_["source"].format(period=period), 10, MUTED)
        _text(s, 11.9, 6.98, 0.83, 0.3, f"{counter[0] + 1}", 10, MUTED, bold=True, align="right")
        if notes:
            s.notes_slide.notes_text_frame.text = notes
        return s

    # 1. cover ---------------------------------------------------------
    s = prs.slides.add_slide(blank)
    bg(s, DARK)
    _box(s, 0.8, 1.7, 1.4, 0.09, fill=RED)
    _text(s, 0.8, 2.0, 11.5, 0.4, P_["deck_eye"].format(d=OP._today(lang)).upper(), 14, "FF6A6F", bold=True)
    _text(s, 0.8, 2.45, 11.7, 1.3, names, 54, SAND, bold=True)
    _text(s, 0.8, 3.75, 11.5, 0.9, P_["cover_sub"].format(p=pname, mix=op.profile_mix, period=period), 20, "CFC7B8")
    pill = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.8), Inches(5.0), Inches(6.8), Inches(0.62))
    pill.fill.solid()
    pill.fill.fore_color.rgb = _rgb(RED if ov == "not" else GREEN if ov == "add" else "C9B896")
    pill.line.fill.background()
    pill.shadow.inherit = False
    tf = pill.text_frame
    tf.margin_left = Inches(0.25)
    verdicts = " · ".join(f"{cv.name} : {T['verdict'][cv.verdict]}" if lang == "fr"
                          else f"{cv.name}: {T['verdict'][cv.verdict]}" for cv in cvs)
    _runs(tf.paragraphs[0], f"{P_['verdict_word']} — {verdicts}", 18, "FFF8F0", bold=True)
    s.notes_slide.notes_text_frame.text = (T["banner_" + ("not" if ov == "not" else "add" if ov == "add" else "consider")]
                                           .format(which="").replace("<b>", "").replace("</b>", ""))

    # 2. summary --------------------------------------------------------
    s = content(P_["s2_eye"], P_["s2_title"])
    bk = "banner_" + ov if ov in ("not", "add") else (
        "banner_consider" if any(cv.verdict == "consider" for cv in cvs) else "banner_not")
    _box(s, 0.6, 1.6, 12.13, 0.85, fill=INK)
    _box(s, 0.6, 1.6, 0.08, 0.85, fill=RED)
    _text(s, 0.85, 1.66, 11.7, 0.75, T[bk].format(which=""), 16, SAND, anchor="middle")
    lines = []
    for cv in cvs:
        pre = f"<b>{cv.name}</b> — " if len(cvs) > 1 else ""
        lines.append(pre + T["b_mix"].format(mix=OP.mix_text(cv.mix, lang), a=OP._pct(cv.va["alpha"], 1, True, lang),
                                             t=OP._num(cv.va["t"], 2, False, lang)))
        if cv.va.get("recent_months"):
            lines[-1] += " " + T["b_recent"].format(n=cv.va["recent_months"],
                                                    a=OP._pct(cv.va["alpha_recent"], 1, True, lang),
                                                    t=OP._num(cv.va["t_recent"], 2, False, lang))
    _text(s, 0.6, 2.7, 8.4, 4.1, lines, 15, INK, bullets=True, space=10)
    y = 2.7
    for cv in cvs:
        col = RED if cv.va["alpha"] < 0 else CHAR
        _box(s, 9.3, y, 3.43, 1.85, fill="FFFDF8")
        _box(s, 9.3, y, 3.43, 0.05, fill=CHAR)
        _text(s, 9.45, y + 0.12, 3.2, 0.35, cv.name, 13, MUTED, bold=True)
        _text(s, 9.45, y + 0.45, 3.2, 0.55, T["verdict"][cv.verdict], 24,
              RED if cv.verdict == "not" else GREEN if cv.verdict == "add" else CHAR, bold=True)
        _text(s, 9.45, y + 1.05, 3.2, 0.75,
              [f"{T['k_alpha']} : {OP._pct(cv.va['alpha'], 1, True, lang)} ({P_['kpi_t'].format(t=OP._num(cv.va['t'], 2, False, lang))})"
               if lang == "fr" else
               f"{T['k_alpha']}: {OP._pct(cv.va['alpha'], 1, True, lang)} ({P_['kpi_t'].format(t=OP._num(cv.va['t'], 2, False, lang))})"],
              11, col)
        y += 2.05

    # 3. what they hold -------------------------------------------------
    s = content(P_["s3_eye"], P_["s3_title"])
    rows = [("mix_row", lambda cv: OP.mix_text(cv.mix, lang)),
            ("eq_row", lambda cv: OP._pct(cv.mix.equity_share, 0, False, lang)),
            ("r2_row", lambda cv: OP._num(cv.mix.r2, 2, False, lang)),
            ("va_row", lambda cv: f"{OP._pct(cv.va['alpha'], 1, True, lang)} ({OP._num(cv.va['t'], 2, False, lang)})"),
            ("recent_row", lambda cv: f"{OP._pct(cv.va['alpha_recent'], 1, True, lang)} ({OP._num(cv.va['t_recent'], 2, False, lang)})"),
            ("mdd_row", lambda cv: f"{OP._pct(cv.stats.get('Max drawdown'), 1, False, lang)} / {OP._pct(cv.mix_stats.get('Max drawdown'), 1, False, lang)}"),
            ("vol_row", lambda cv: f"{OP._pct(cv.stats.get('Volatility'), 1, False, lang)} / {OP._pct(cv.mix_stats.get('Volatility'), 1, False, lang)}"),
            ("mer_row", lambda cv: (f"{OP._pct(cv.mer, 2, False, lang)} / {OP._pct(cv.mix_mer if cv.mix_mer is not None else 0.001, 2, False, lang)}"
                                    if cv.mer is not None else T["na"]))]
    t = _table(s, 0.6, 1.75, 12.13, len(rows) + 1, 1 + len(cvs), row_h=0.52)
    t.columns[0].width = Inches(4.3)
    for j in range(len(cvs)):
        t.columns[1 + j].width = Inches((12.13 - 4.3) / len(cvs))
    _cell(t.cell(0, 0), P_["measure"], 14, SAND, True, INK, "left")
    for j, cv in enumerate(cvs, 1):
        _cell(t.cell(0, j), f"{cv.name} · {T['verdict'][cv.verdict]}", 14, SAND, True, INK)
    for i, (k, fn) in enumerate(rows, 1):
        _cell(t.cell(i, 0), P_[k], 13, INK, False, "FFFDF8" if i % 2 else "F1EBDF", "left")
        for j, cv in enumerate(cvs, 1):
            _cell(t.cell(i, j), fn(cv), 13, INK, k == "va_row", "FFFDF8" if i % 2 else "F1EBDF")

    # 4. growth chart ---------------------------------------------------
    s = content(P_["s4_eye"], P_["s4_title"])
    pic = s.shapes.add_picture(io.BytesIO(_growth_chart(op, lang)), Inches(0.6), Inches(1.65), width=Inches(12.13))
    if pic.height > Inches(4.75):
        r = Inches(4.75) / pic.height
        pic.height, pic.width = Inches(4.75), int(pic.width * r)
    _text(s, 0.6, 6.45, 12.1, 0.4, P_["s4_note"], 12, MUTED, italic=True)

    # 5. persistence ----------------------------------------------------
    s = content(P_["s5_eye"], P_["s5_title"])
    pic = s.shapes.add_picture(io.BytesIO(_edge_chart(op, lang)), Inches(0.6), Inches(1.65), height=Inches(4.6))
    if pic.width > Inches(8.4):
        r = Inches(8.4) / pic.width
        pic.width, pic.height = Inches(8.4), int(pic.height * r)
    y = 1.75
    for cv in cvs:
        _box(s, 9.3, y, 3.43, 2.0, fill="FFFDF8")
        _box(s, 9.3, y, 3.43, 0.05, fill=CHAR)
        _text(s, 9.45, y + 0.12, 3.2, 0.35, cv.name, 13, MUTED, bold=True)
        _text(s, 9.45, y + 0.45, 3.2, 0.55, OP._pct(cv.va["cum_excess"], 1, True, lang), 24, INK, bold=True)
        _text(s, 9.45, y + 0.95, 3.2, 0.3, "écart cumulatif total" if lang == "fr" else "total cumulative gap",
              10, MUTED)
        rec = cv.va.get("alpha_recent")
        _text(s, 9.45, y + 1.3, 3.2, 0.6,
              [(f"{cv.va.get('recent_months') or 0} derniers mois : " if lang == "fr"
                else f"Last {cv.va.get('recent_months') or 0} months: ") + OP._pct(rec, 1, True, lang)
               + (" par an" if lang == "fr" else " a year")], 12, RED if rec == rec and rec < 0 else INK)
        y += 2.2
    _text(s, 0.6, 6.45, 8.4, 0.4, P_["s5_note"], 12, MUTED, italic=True)

    # 6-7. sensitivity tables -------------------------------------------
    for cv in cvs:
        s = content(P_["s6_eye"].format(name=cv.name),
                    P_["s6_title"].format(name=cv.name, p=pname, mix=op.profile_mix),
                    notes=" ".join(OP.reference_points(cv, lang)))
        srows = OP.sensitivity(cv, lang)
        nsp = len(OP.SENS_SPLITS)
        t = _table(s, 0.6, 1.62, 8.75, len(srows) + 2, 2 + nsp, row_h=0.345)
        t.columns[0].width, t.columns[1].width = Inches(2.85), Inches(0.75)
        for j in range(nsp):
            t.columns[2 + j].width = Inches((8.75 - 3.6) / nsp)
        _cell(t.cell(0, 0), T["s_stat"], 12, SAND, True, INK, "left")
        _cell(t.cell(0, 1), T["s_size"], 12, SAND, True, INK)
        _cell(t.cell(0, 2), T["s_fin"], 12, SAND, True, INK)
        t.cell(0, 2).merge(t.cell(0, 1 + nsp))
        t.cell(0, 0).merge(t.cell(1, 0))
        t.cell(0, 1).merge(t.cell(1, 1))
        for j, sp in enumerate(OP.SENS_SPLITS, 2):
            _cell(t.cell(1, j), sp, 12, SAND, True, INK)
        start = None
        for k, r in enumerate(srows):
            ri = k + 2
            if r["first"]:
                start = ri
            _cell(t.cell(ri, 0), r["label"] if r["first"] else "", 12, INK, True, "FFFFFF", "left")
            _cell(t.cell(ri, 1), r["size_text"], 12, INK, False, "FFFFFF")
            for j, sp in enumerate(OP.SENS_SPLITS, 2):
                c = r["cells"][sp]
                ref = r["ref_row"] and sp == OP.REF_SPLIT
                _cell(t.cell(ri, j), c["text"], 12, INK, ref, c["fill"], italic=ref)
                if ref:
                    _border(t.cell(ri, j), "LRTB", INK, 2.25)
            if r["last"]:
                if start is not None and ri > start:
                    t.cell(start, 0).merge(t.cell(ri, 0))
                for j in range(2 + nsp):
                    _border(t.cell(ri, j), "B", INK, 1.25)
        # right column: in short
        _box(s, 9.6, 1.62, 3.13, 4.85, fill="FFFDF8")
        _box(s, 9.6, 1.62, 3.13, 0.05, fill=RED)
        _text(s, 9.75, 1.75, 2.9, 0.4, f"{T['en_gros']} · 10 %, 50/50" if lang == "fr" else f"{T['en_gros']} · 10%, 50/50",
              14, RED, bold=True)
        _text(s, 9.75, 2.2, 2.9, 4.2, OP.reference_points(cv, lang), 12, INK, numbered=True, space=8)
        _text(s, 0.6, 6.5, 8.75, 0.35, T["s_ref"] + " " + T["grid_intro"], 10, MUTED, italic=True)

    # 8. drivers ----------------------------------------------------------
    s = content(P_["s8_eye"], P_["s8_title"])
    cols = 1 + 4 * len(cvs)
    t = _table(s, 0.6, 1.7, 12.13, 2 + len(OP.SENS_SPLITS), cols, row_h=0.42)
    t.columns[0].width = Inches(2.2)
    for j in range(1, cols):
        t.columns[j].width = Inches((12.13 - 2.2) / (cols - 1))
    _cell(t.cell(0, 0), "", 12, SAND, True, INK)
    _cell(t.cell(1, 0), P_["split"], 12, SAND, True, INK, "left")
    for i, cv in enumerate(cvs):
        c0 = 1 + 4 * i
        _cell(t.cell(0, c0), cv.name, 13, SAND, True, CHAR if i == 0 else RED)
        t.cell(0, c0).merge(t.cell(0, c0 + 3))
        for j, h in enumerate((P_["fund_d"].format(n=cv.name), P_["mix_d"], P_["edge"], P_["deq"])):
            _cell(t.cell(1, c0 + j), h, 11, SAND, True, INK)
        g = cv.grid
        for ri, sp in enumerate(OP.SENS_SPLITS, 2):
            r = g[(abs(g["size"] - OP.REF_SIZE) < 1e-9) & (g["split"] == sp)]
            fill = "FFFDF8" if ri % 2 else "F1EBDF"
            if r.empty or not bool(r.iloc[0]["feasible"]):
                for j in range(4):
                    _cell(t.cell(ri, c0 + j), T["na"], 12, MUTED, False, fill)
                continue
            r = r.iloc[0]
            vals = [OP._num(r["d_cagr"] * 100, 2, True, lang), OP._num(r["mix_d_cagr"] * 100, 2, True, lang),
                    OP._num(r["edge_cagr"] * 100, 2, True, lang), OP._num(r["d_equity"] * 100, 1, True, lang)]
            for j, v in enumerate(vals):
                colr = (GREEN if r["d_cagr"] > 0 else RED) if j == 0 else INK
                _cell(t.cell(ri, c0 + j), v, 12, colr, j == 2, fill)
    for ri, sp in enumerate(OP.SENS_SPLITS, 2):
        _cell(t.cell(ri, 0), sp, 12, INK, True, "FFFDF8" if ri % 2 else "F1EBDF", "left")
    _text(s, 0.6, 4.95, 12.1, 1.8, P_["s8_notes"], 14, INK, bullets=True, space=6)

    # 9. next steps -------------------------------------------------------
    s = content(P_["s9_eye"], P_["s9_title"])
    vk = "n_" + ("not" if ov == "not" else "add" if ov == "add" else
                 "consider" if any(cv.verdict == "consider" for cv in cvs) else "not")
    eqs = "/".join(f"{cv.mix.equity_share * 100:.0f}" for cv in cvs)
    steps = [x.format(mix=OP.mix_text(cvs[0].mix, lang), eq=eqs) for x in T[vk]] if cvs else []
    _box(s, 0.6, 1.65, 12.13, 0.85, fill=INK)
    _box(s, 0.6, 1.65, 0.08, 0.85, fill=RED)
    _text(s, 0.85, 1.7, 11.7, 0.75, T[bk].format(which=""), 16, SAND, anchor="middle")
    _text(s, 0.6, 2.85, 12.1, 3.8, steps, 18, INK, numbered=True, space=14)

    # 10. method ----------------------------------------------------------
    s = content(P_["s10_eye"], P_["s10_title"])
    reb = OP.REB_FR.get(str(op.rebalance).lower(), op.rebalance) if lang == "fr" else op.rebalance
    rf = ("Taux sans risque : " if lang == "fr" else "Risk-free rate: ") + op.rf_label
    _text(s, 0.6, 1.7, 12.1, 5.0, [m.format(reb=reb) for m in P_["method"]] + [rf], 15, INK,
          bullets=True, space=10)

    buf = io.BytesIO()
    prs.save(buf)
    return buf.getvalue()
