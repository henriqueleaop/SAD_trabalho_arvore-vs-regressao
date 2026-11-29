"""Geração, com ReportLab, do caderno de casos manuais (experiments/casos_manuais.pdf).

O caderno lista os 13 atributos de cada caso oficial para digitação manual na interface.
Não contém rótulos nem previsões.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from src.schema import FEATURES

NAVY = colors.HexColor("#0F172A")
TEAL = colors.HexColor("#0D9488")
MUTED = colors.HexColor("#64748B")
BORDER = colors.HexColor("#E2E8F0")
LIGHT = colors.HexColor("#F8FAFC")

# ---------------------------------------------------------------- fontes (Unicode)
_FONT = "Helvetica"
_FONT_BOLD = "Helvetica-Bold"


def _register_fonts() -> None:
    """Registra DejaVu Sans (distribuída com o Matplotlib) para suporte completo a Unicode."""
    global _FONT, _FONT_BOLD
    if _FONT == "DejaVuSans":
        return
    ttf_dir = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    regular, bold = ttf_dir / "DejaVuSans.ttf", ttf_dir / "DejaVuSans-Bold.ttf"
    if regular.exists() and bold.exists():
        pdfmetrics.registerFont(TTFont("DejaVuSans", str(regular)))
        pdfmetrics.registerFont(TTFont("DejaVuSans-Bold", str(bold)))
        pdfmetrics.registerFontFamily(
            "DejaVuSans",
            normal="DejaVuSans",
            bold="DejaVuSans-Bold",
            italic="DejaVuSans",
            boldItalic="DejaVuSans-Bold",
        )
        _FONT, _FONT_BOLD = "DejaVuSans", "DejaVuSans-Bold"


def _styles() -> dict[str, ParagraphStyle]:
    _register_fonts()
    base = getSampleStyleSheet()
    s = {
        "body": ParagraphStyle(
            "body",
            parent=base["BodyText"],
            fontName=_FONT,
            fontSize=10,
            leading=14.5,
            alignment=TA_JUSTIFY,
            spaceAfter=6,
        ),
        "small": ParagraphStyle(
            "small",
            parent=base["BodyText"],
            fontName=_FONT,
            fontSize=8.5,
            leading=11,
            textColor=MUTED,
        ),
        "cell": ParagraphStyle("cell", fontName=_FONT, fontSize=8.5, leading=10.5),
        "cellb": ParagraphStyle(
            "cellb", fontName=_FONT_BOLD, fontSize=8.5, leading=10.5, textColor=colors.white
        ),
        "h1": ParagraphStyle(
            "h1",
            fontName=_FONT_BOLD,
            fontSize=15,
            leading=19,
            textColor=NAVY,
            spaceBefore=10,
            spaceAfter=8,
            keepWithNext=True,
        ),
        "h2": ParagraphStyle(
            "h2",
            fontName=_FONT_BOLD,
            fontSize=11.5,
            leading=15,
            textColor=TEAL,
            spaceBefore=8,
            spaceAfter=5,
        ),
    }
    return s


def _esc(text: str) -> str:
    return str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _table(
    rows: list[list], col_widths: list[float], styles: dict, header: bool = True, zebra: bool = True
) -> Table:
    data = []
    for i, row in enumerate(rows):
        style = styles["cellb"] if (header and i == 0) else styles["cell"]
        data.append([c if isinstance(c, Paragraph) else Paragraph(_esc(c), style) for c in row])
    t = Table(data, colWidths=col_widths, repeatRows=1 if header else 0)
    cmds = [
        ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]
    if header:
        cmds.append(("BACKGROUND", (0, 0), (-1, 0), NAVY))
    if zebra:
        for r in range(1 if header else 0, len(rows)):
            if r % 2 == 0:
                cmds.append(("BACKGROUND", (0, r), (-1, r), LIGHT))
    t.setStyle(TableStyle(cmds))
    return t


def _page_decorator(title: str):
    def draw(canvas, doc):
        canvas.saveState()
        w, h = A4
        canvas.setFont(_FONT, 8)
        canvas.setFillColor(MUTED)
        if doc.page > 1:
            canvas.drawString(2 * cm, h - 1.2 * cm, title)
            canvas.setStrokeColor(BORDER)
            canvas.line(2 * cm, h - 1.35 * cm, w - 2 * cm, h - 1.35 * cm)
        canvas.drawRightString(w - 2 * cm, 1.2 * cm, f"Página {doc.page}")
        canvas.drawString(2 * cm, 1.2 * cm, "Uso exclusivamente acadêmico")
        canvas.restoreState()

    return draw


# ================================================================= Caderno de casos
def build_casebook_pdf(cases: pd.DataFrame, output: Path, training_version: str) -> Path:
    """Caderno para digitação manual. NÃO contém rótulos nem previsões."""
    if {"target", "true_class", "num"} & set(cases.columns):
        raise ValueError("O caderno não pode conter rótulos.")
    st = _styles()
    output.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(output),
        pagesize=A4,
        leftMargin=2 * cm,
        rightMargin=2 * cm,
        topMargin=1.8 * cm,
        bottomMargin=1.8 * cm,
        title="Cardio Decision — Caderno de casos manuais",
    )
    story: list = [
        Paragraph("Cardio Decision — Caderno de casos para os experimentos manuais", st["h1"]),
        Paragraph(
            f"Versão do treinamento: <b>{_esc(training_version)}</b>. Este caderno contém os "
            "13 atributos de cada um dos 12 casos oficiais (C01 a C12), selecionados do "
            "conjunto de teste. Ele <b>não</b> contém a classe verdadeira nem previsões.",
            st["body"],
        ),
        Paragraph(
            "Procedimento: na página <b>Classificação</b>, selecione <b>Experimento oficial</b> "
            "e o identificador do caso; digite manualmente cada valor da coluna “Valor a "
            "informar”; escolha o método e clique em <b>Realizar classificação</b>. Repita com "
            "o outro método sem redigitar os dados. Marque as caixas abaixo a cada registro.",
            st["body"],
        ),
        Spacer(1, 6),
    ]
    for _, row in cases.iterrows():
        rows = [["Atributo", "Código", "Valor a informar", "Unidade / significado"]]
        for feat in FEATURES:
            v = row[feat.name]
            if feat.is_numeric:
                shown = f"{float(v):.{feat.decimals}f}".replace(".", ",")
                meaning = feat.unit
            else:
                shown = str(int(v))
                meaning = feat.categories[int(v)]
            rows.append([feat.label, feat.name, shown, meaning])
        block = [
            Paragraph(f"Caso {row['case_id']}", st["h2"]),
            _table(rows, [5.4 * cm, 2.0 * cm, 3.0 * cm, 6.6 * cm], st),
            Spacer(1, 4),
            Paragraph(
                "☐ Árvore de Decisão registrada &nbsp;&nbsp;&nbsp; ☐ Regressão Logística "
                "registrada &nbsp;&nbsp;&nbsp; Conferido por: ____________________",
                st["small"],
            ),
            Spacer(1, 10),
        ]
        story.append(KeepTogether(block))
    deco = _page_decorator("Cardio Decision — Caderno de casos manuais")
    doc.build(story, onFirstPage=deco, onLaterPages=deco)
    return output
