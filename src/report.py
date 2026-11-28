"""Geração de PDFs com ReportLab: caderno de casos manuais e relatório acadêmico.

O relatório é montado apenas com dados reais: metadados do treinamento, registros do
banco e screenshots fornecidos pelos integrantes. Seções sem dados ficam marcadas como
pendentes no relatório preliminar; o relatório final é bloqueado até que todos os
requisitos sejam atendidos.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from datetime import datetime
from html import escape
from pathlib import Path
from urllib.parse import urlparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet  # noqa: E402
from reportlab.lib.units import cm  # noqa: E402
from reportlab.pdfbase import pdfmetrics  # noqa: E402
from reportlab.pdfbase.ttfonts import TTFont  # noqa: E402
from reportlab.platypus import (  # noqa: E402
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from src import config  # noqa: E402
from src.analysis import comparative_analysis  # noqa: E402
from src.experiments import comparison_by_case  # noqa: E402
from src.exports import metrics_table  # noqa: E402
from src.metrics import Evaluation, Metrics, evaluate_records, format_prob  # noqa: E402
from src.schema import FEATURES  # noqa: E402

log = logging.getLogger(__name__)

NAVY = colors.HexColor("#0F172A")
TEAL = colors.HexColor("#0D9488")
MUTED = colors.HexColor("#64748B")
BORDER = colors.HexColor("#E2E8F0")
LIGHT = colors.HexColor("#F8FAFC")

# ---------------------------------------------------------------- fontes (Unicode)
_FONT = "Helvetica"
_FONT_BOLD = "Helvetica-Bold"
_FONT_MONO = "Courier"


def _register_fonts() -> None:
    """Registra DejaVu Sans (distribuída com o Matplotlib) para suporte completo a Unicode."""
    global _FONT, _FONT_BOLD, _FONT_MONO
    if _FONT == "DejaVuSans":
        return
    ttf_dir = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    regular, bold = ttf_dir / "DejaVuSans.ttf", ttf_dir / "DejaVuSans-Bold.ttf"
    mono = ttf_dir / "DejaVuSansMono.ttf"
    if mono.exists():
        pdfmetrics.registerFont(TTFont("DejaVuSansMono", str(mono)))
        _FONT_MONO = "DejaVuSansMono"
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
        "caption": ParagraphStyle(
            "caption",
            fontName=_FONT,
            fontSize=8.5,
            leading=11,
            textColor=MUTED,
            alignment=TA_CENTER,
            spaceAfter=10,
        ),
        "title": ParagraphStyle(
            "title",
            fontName=_FONT_BOLD,
            fontSize=22,
            leading=28,
            textColor=NAVY,
            alignment=TA_CENTER,
        ),
        "subtitle": ParagraphStyle(
            "subtitle", fontName=_FONT, fontSize=13, leading=18, textColor=TEAL, alignment=TA_CENTER
        ),
        "center": ParagraphStyle(
            "center", fontName=_FONT, fontSize=11, leading=16, alignment=TA_CENTER
        ),
        "warn": ParagraphStyle(
            "warn",
            fontName=_FONT_BOLD,
            fontSize=10,
            leading=14,
            textColor=colors.HexColor("#B45309"),
            spaceAfter=6,
        ),
    }
    return s


def _esc(text: str) -> str:
    return str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _pdf_link(url: str, label: str | None = None) -> str:
    return f'<link href="{escape(url)}" color="#0D9488"><u>{_esc(label or url)}</u></link>'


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


def _scaled_image(path: Path, max_width: float, max_height: float) -> Image:
    from reportlab.lib.utils import ImageReader

    iw, ih = ImageReader(str(path)).getSize()
    scale = min(max_width / iw, max_height / ih)  # preserva a proporção
    return Image(str(path), width=iw * scale, height=ih * scale)


def _page_decorator(title: str, watermark: str | None):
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
        if watermark:
            canvas.setFont(_FONT_BOLD, 9)
            canvas.setFillColor(colors.HexColor("#B45309"))
            canvas.drawCentredString(w / 2, h - 0.75 * cm, watermark)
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
        title="CardioDecision — Caderno de casos manuais",
    )
    story: list = [
        Paragraph("CardioDecision — Caderno de casos para os experimentos manuais", st["h1"]),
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
    deco = _page_decorator("CardioDecision — Caderno de casos manuais", None)
    doc.build(story, onFirstPage=deco, onLaterPages=deco)
    return output


# ================================================================= Dados acadêmicos
@dataclass
class ReportInfo:
    institution: str = ""
    members: list[str] = field(default_factory=list)
    professor: str = ""
    repository_url: str = ""

    @classmethod
    def load(cls, path: Path = config.REPORT_INFO_FILE) -> ReportInfo:
        if not path.exists():
            return cls()
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            institution=data.get("institution", ""),
            members=list(data.get("members", [])),
            professor=data.get("professor", ""),
            repository_url=data.get("repository_url", ""),
        )

    def save(self, path: Path = config.REPORT_INFO_FILE) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2, ensure_ascii=False), encoding="utf-8")

    def missing_fields(self) -> list[str]:
        missing = []
        if not self.institution.strip():
            missing.append("Instituição")
        if len([m for m in self.members if m.strip()]) < 1:
            missing.append("Integrantes")
        if not self.professor.strip():
            missing.append("Professor")
        if not is_valid_url(self.repository_url):
            missing.append("Link do repositório (URL http/https válida)")
        return missing


def is_valid_url(url: str) -> bool:
    try:
        parsed = urlparse(url.strip())
    except ValueError:
        return False
    return parsed.scheme in ("http", "https") and bool(parsed.netloc)


def missing_screenshots(screenshots_dir: Path = config.SCREENSHOTS_DIR) -> list[str]:
    return [name for name in config.SCREENSHOTS if not (screenshots_dir / name).is_file()]


def final_requirements(
    info: ReportInfo, evaluation: Evaluation, screenshots_dir: Path = config.SCREENSHOTS_DIR
) -> list[str]:
    """Lista de pendências que bloqueiam a versão final (vazia = pode gerar)."""
    pending: list[str] = []
    if not evaluation.is_complete:
        pending.append(
            f"Experimentos: {evaluation.total} de {2 * config.N_CASES} "
            "classificações oficiais válidas."
        )
        pending.extend(f"Experimentos — {i}" for i in evaluation.issues)
    pending.extend(f"Dados acadêmicos: {m}" for m in info.missing_fields())
    pending.extend(
        f"Screenshot ausente: docs/screenshots/{s}" for s in missing_screenshots(screenshots_dir)
    )
    return pending


# ================================================================= Figuras
def confusion_figure(metrics: dict[str, Metrics], output: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.9), dpi=160)
    labels = [["VN", "FP"], ["FN", "VP"]]
    for ax, (method, label) in zip(axes, config.METHODS.items(), strict=False):
        m = metrics[method].matrix
        vmax = max(1, config.N_CASES_PER_CLASS)
        ax.imshow(m, cmap="GnBu", vmin=0, vmax=vmax * 1.6)
        for r in range(2):
            for c in range(2):
                ax.text(
                    c,
                    r,
                    f"{labels[r][c]}\n{m[r][c]}",
                    ha="center",
                    va="center",
                    fontsize=13,
                    color="#0F172A",
                    fontweight="bold",
                )
        ax.set_xticks([0, 1], ["Negativa (0)", "Positiva (1)"])
        ax.set_yticks([0, 1], ["Negativa (0)", "Positiva (1)"])
        ax.set_xlabel("Classe prevista")
        ax.set_ylabel("Classe real")
        ax.set_title(label, fontsize=11)
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output)
    plt.close(fig)
    return output


def metrics_bar_figure(metrics: dict[str, Metrics], output: Path) -> Path:
    names = [
        ("Precisão", "precision"),
        ("Recall", "recall"),
        ("F-Score", "f1"),
        ("Acurácia", "accuracy"),
        ("Especificidade", "specificity"),
    ]
    fig, ax = plt.subplots(figsize=(9, 3.6), dpi=160)
    width = 0.38
    palette = {config.DECISION_TREE: "#0D9488", config.LOGISTIC_REGRESSION: "#0F172A"}
    for k, (method, label) in enumerate(config.METHODS.items()):
        vals = [getattr(metrics[method], key) for _, key in names]
        xs = [i + (k - 0.5) * width for i in range(len(names))]
        heights = [v * 100 if v is not None else 0 for v in vals]
        bars = ax.bar(xs, heights, width, label=label, color=palette[method])
        for b, v in zip(bars, vals, strict=False):
            ax.text(
                b.get_x() + b.get_width() / 2,
                b.get_height() + 1.5,
                "n/d" if v is None else f"{v * 100:.1f}%".replace(".", ","),
                ha="center",
                fontsize=8,
            )
    ax.set_xticks(range(len(names)), [n for n, _ in names])
    ax.set_ylim(0, 112)
    ax.set_ylabel("%")
    ax.legend(frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.15))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(output)
    plt.close(fig)
    return output


# ================================================================= Relatório
class ReportBlockedError(RuntimeError):
    def __init__(self, pending: list[str]):
        self.pending = pending
        super().__init__("Relatório final bloqueado:\n" + "\n".join(pending))


def build_report(
    *,
    final: bool,
    info: ReportInfo,
    metadata: dict,
    records_active: pd.DataFrame,
    output: Path,
    screenshots_dir: Path = config.SCREENSHOTS_DIR,
    tree_pipeline=None,
) -> Path:
    """Gera o relatório. Em modo final, exige todos os requisitos (ReportBlockedError)."""
    evaluation = evaluate_records(records_active)
    pending = final_requirements(info, evaluation, screenshots_dir)
    if final and pending:
        raise ReportBlockedError(pending)

    st = _styles()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig_dir = output.parent / f"_figuras_{output.stem}"
    fig_dir.mkdir(parents=True, exist_ok=True)
    kind = "Relatório final" if final else "Relatório preliminar (INCOMPLETO)"
    doc = SimpleDocTemplate(
        str(output),
        pagesize=A4,
        leftMargin=2.2 * cm,
        rightMargin=2.2 * cm,
        topMargin=2 * cm,
        bottomMargin=2 * cm,
        title=f"CardioDecision — {kind}",
        author=", ".join(info.members),
    )
    width = A4[0] - 4.4 * cm
    fig_counter = [0]
    tab_counter = [0]

    def P(text: str, style: str = "body") -> Paragraph:
        return Paragraph(text, st[style])

    def figure(path: Path, caption: str, max_h: float = 11 * cm) -> list:
        fig_counter[0] += 1
        img = _scaled_image(path, width, max_h)
        img.keepWithNext = True
        return [img, P(f"Figura {fig_counter[0]} — {_esc(caption)}", "caption")]

    def table_caption(caption: str) -> Paragraph:
        tab_counter[0] += 1
        return P(f"Tabela {tab_counter[0]} — {_esc(caption)}", "caption")

    def pending_note(text: str) -> Paragraph:
        return P(f"PENDENTE: {_esc(text)}", "warn")

    data = metadata["data"]
    dt_info = metadata["models"][config.DECISION_TREE]
    lr_info = metadata["models"][config.LOGISTIC_REGRESSION]
    story: list = []

    # ---------------- Capa
    story += [Spacer(1, 2.2 * cm)]
    if not final:
        story += [
            P(
                '<font color="#B45309"><b>VERSÃO PRELIMINAR — DOCUMENTO INCOMPLETO</b></font>',
                "center",
            ),
            Spacer(1, 0.4 * cm),
        ]
    story += [
        P(_esc(info.institution) or "[Instituição não informada]", "center"),
        P("Disciplina: Sistemas de Apoio à Decisão", "center"),
        Spacer(1, 2.5 * cm),
        P("CardioDecision", "title"),
        Spacer(1, 0.3 * cm),
        P(
            "Sistema de Apoio à Decisão para Classificação Preliminar de Doenças Cardíacas",
            "subtitle",
        ),
        Spacer(1, 2.5 * cm),
        P(
            "<b>Integrantes:</b> "
            + (_esc(", ".join(m for m in info.members if m.strip())) or "[não informados]"),
            "center",
        ),
        P("<b>Professor:</b> " + (_esc(info.professor) or "[não informado]"), "center"),
        Spacer(1, 3 * cm),
        P("2026", "center"),
        PageBreak(),
    ]

    if not final:
        story += [
            P("Requisitos pendentes para a versão final", "h1"),
            P(
                "Este documento foi gerado antes da conclusão de todos os requisitos e não "
                "deve ser entregue como versão final.",
                "body",
            ),
        ]
        story += [P(f"• {_esc(p)}", "body") for p in pending] or [P("Nenhuma pendência.")]
        story.append(PageBreak())

    # ---------------- 1. Introdução
    story += [
        P("1. Introdução", "h1"),
        P(
            "Sistemas de Apoio à Decisão (SAD) são sistemas computacionais que organizam dados, "
            "modelos e interfaces para auxiliar pessoas na análise de problemas e na tomada de "
            "decisões, sem substituir o julgamento humano. Técnicas de classificação supervisionada "
            "aprendem, a partir de exemplos rotulados, uma função que associa atributos de entrada "
            "a uma classe, e são frequentemente estudadas na análise de dados clínicos."
        ),
        P(
            "Este trabalho aborda a triagem preliminar de doença cardíaca: a partir de 13 atributos "
            "clínicos e de exames de um paciente, o sistema estima se o registro pertence à classe "
            "“presença de doença cardíaca” ou “ausência de doença cardíaca”, comparando duas "
            "técnicas vistas em aula: Árvore de Decisão e Regressão Logística."
        ),
        P(f"<b>Aviso:</b> {_esc(config.DISCLAIMER)}", "small"),
    ]

    # ---------------- 2. Objetivos
    story += [
        P("2. Objetivos", "h1"),
        P(
            "<b>Objetivo geral.</b> Desenvolver um Sistema de Apoio à Decisão capaz de classificar "
            "registros de pacientes quanto à presença ou ausência de doença cardíaca, utilizando "
            "informações clínicas e resultados de exames, e comparar o desempenho da Árvore de "
            "Decisão e da Regressão Logística."
        ),
        P(
            "<b>Objetivos específicos.</b> (i) utilizar uma base pública de instituição reconhecida; "
            "(ii) pré-processar os dados; (iii) treinar os dois modelos com os mesmos registros; "
            "(iv) desenvolver uma interface gráfica com escolha do método; (v) apresentar a classe "
            "prevista, a probabilidade estimada e os fatores considerados; (vi) realizar 24 "
            "experimentos pela interface (12 casos × 2 métodos); (vii) comparar precisão, recall, F-Score "
            "e matrizes de confusão."
        ),
        P(
            "<b>O que o sistema classifica.</b> Cada registro é classificado na classe 0 (ausência "
            "de doença cardíaca, num = 0) ou 1 (presença, num de 1 a 4). Os atributos utilizados "
            "são: " + _esc(", ".join(f"{f.label} ({f.name})" for f in FEATURES)) + "."
        ),
        P(
            "<b>Questão de pesquisa.</b> Qual dos dois algoritmos apresenta melhor desempenho na "
            "classificação, especialmente na identificação dos casos positivos e na redução dos "
            "falsos negativos? A finalidade é exclusivamente acadêmica."
        ),
    ]

    # ---------------- 3. Base de dados
    dist = data["class_distribution"]["total"]
    data_rows = [
        ["Item", "Valor"],
        ["Registros originais", str(data["n_original"])],
        ["Registros removidos (ausentes)", str(data["n_missing_removed"])],
        [
            "Registros removidos (duplicidades)",
            str(data["n_duplicates_removed"] + data["n_conflicting_removed"]),
        ],
        ["Registros após limpeza", str(data["n_final"])],
        ["Atributos de entrada", str(len(metadata["features"]))],
        ["Classe 0 — ausência", str(dist.get("0", 0))],
        ["Classe 1 — presença", str(dist.get("1", 0))],
        ["Treinamento / teste", f"{data['n_train']} / {data['n_test']}"],
        ["SHA-256 do arquivo", metadata["dataset"]["sha256"]],
    ]
    story += [
        P("3. Base de dados", "h1"),
        P(
            f"Foi utilizada a base <b>{_esc(config.DATASET_NAME)}</b>, do "
            f"{_esc(config.DATASET_REPOSITORY)}. Consulte a "
            f"{_pdf_link(config.DATASET_PAGE_URL, 'página oficial da base')} e o "
            f"{_pdf_link(config.DATASET_FILE_URL, 'arquivo Cleveland utilizado')}. "
            f"DOI {_pdf_link(config.DATASET_DOI_URL, '10.24432/C52P4X')}. "
            f"Licença {_esc(config.DATASET_LICENSE)}. Criadores: {_esc(config.DATASET_CREATORS)}."
        ),
        KeepTogether(
            [
                _table(data_rows, [6 * cm, width - 6 * cm], st),
                table_caption(
                    "Resumo da base após o processamento (valores gerados pelo treinamento)."
                ),
            ]
        ),
        P(
            "Definição das classes: o atributo original num (0 a 4) foi convertido em target = 0 "
            "quando num = 0 e target = 1 quando num está entre 1 e 4."
        ),
    ]

    # ---------------- 4. Metodologia
    story += [
        P("4. Metodologia", "h1"),
        P(
            "<b>Pré-processamento.</b> O arquivo sem cabeçalho recebeu os nomes oficiais das 14 "
            "colunas; cada linha recebeu um identificador estável (CLE-NNN, número da linha). "
            f"Valores “?” foram convertidos em ausentes, e os {data['n_missing_removed']} registros "
            f"incompletos foram removidos (ausências por coluna: "
            f"{_esc(json.dumps(data['missing_by_column']))}). {_esc(data['duplicate_policy'])} "
            f"Foram removidos {data['n_duplicates_removed']} duplicados e "
            f"{data['n_conflicting_removed']} conflitantes."
        ),
        P(
            f"<b>Divisão.</b> Divisão estratificada 80/20 (random_state = {config.RANDOM_STATE}), "
            "antes de qualquer ajuste de transformadores. Os identificadores de cada conjunto foram "
            "persistidos e verificou-se a ausência de interseção."
        ),
        P(
            "<b>Transformações.</b> One-Hot Encoding (handle_unknown='ignore') nas 8 variáveis "
            "categóricas para ambos os métodos, pois os códigos não possuem relação de ordem "
            "métrica. Padronização (StandardScaler) das 5 variáveis numéricas apenas na Regressão "
            "Logística, cujo ajuste e regularização são sensíveis à escala; a Árvore de Decisão "
            "dispensa padronização, pois suas divisões dependem apenas da ordem dos valores. "
            "Todos os transformadores foram ajustados somente com o conjunto de treinamento."
        ),
        P(
            f"<b>Árvore de Decisão.</b> {_esc(json.dumps(dt_info['hyperparameters']))}. "
            f"Profundidade obtida: {dt_info['depth']}; folhas: {dt_info['n_leaves']}."
        ),
        P(
            f"<b>Regressão Logística.</b> {_esc(json.dumps(lr_info['hyperparameters']))} "
            f"({_esc(lr_info.get('hyperparameters_note', ''))}). A probabilidade da classe positiva "
            "é P(y=1|x) = 1 / (1 + exp(−z)), com z = β0 + β1x1 + … + βnxn."
        ),
        P(
            f"<b>Limiar.</b> Para ambos os métodos, classe 1 quando a probabilidade estimada da "
            f"classe positiva é ≥ {config.THRESHOLD:.1f}; caso contrário, classe 0. O limiar foi "
            "fixado antes dos experimentos."
        ),
        P("<b>Seleção dos casos experimentais.</b> " + _esc(metadata["cases"]["selection"])),
        P(
            "<b>Procedimento experimental.</b> Para cada caso, os 13 atributos foram informados na "
            "interface a partir do caderno de casos, a classificação foi executada com um método e, "
            "mantendo os mesmos dados, repetida com o outro método — uma classificação por vez, "
            "pelo botão Realizar classificação. O sistema valida a transcrição em relação ao "
            "caderno antes de registrar e não revela o rótulo verdadeiro na tela de classificação."
        ),
        P(
            "<b>Prevenção de vazamento.</b> Divisão antes do ajuste; transformadores ajustados só no "
            "treinamento; identificadores e alvo não usados como atributos; casos oficiais "
            "exclusivamente do conjunto de teste; hiperparâmetros e limiar fixados previamente; "
            "validação cruzada complementar restrita ao treinamento."
        ),
    ]
    if tree_pipeline is not None:
        from src.explainability import tree_rules

        mono = ParagraphStyle("mono", fontName=_FONT_MONO, fontSize=7.6, leading=9.6)
        rules = "\n".join(tree_rules(tree_pipeline))
        story += [
            Spacer(1, 4),
            Preformatted(rules, mono),
            table_caption(
                "Regras da Árvore de Decisão efetivamente treinada, extraídas da estrutura do "
                "modelo (n = registros de treinamento na folha). A probabilidade estimada pela "
                "árvore é a fração positiva da folha alcançada."
            ),
        ]

    # ---------------- 5. Utilização do sistema
    story += [
        PageBreak(),
        P("5. Utilização do sistema", "h1"),
        P(
            "O sistema é executado localmente com Streamlit (python -m streamlit run app.py). "
            "As figuras a seguir são capturas reais do sistema em execução. As telas de "
            "formulário e de resultado usam um caso sintético de demonstração no modo "
            "Classificação livre (não é paciente nem um dos 12 casos oficiais)."
        ),
    ]
    steps = {
        "01_visao_geral.png": "Visão geral do sistema antes do registro dos experimentos.",
        "02_formulario_preenchido.png": "Seleção do método e preenchimento dos 13 "
        "atributos, organizados em três grupos.",
        "03_resultado_arvore.png": "Execução e interpretação do resultado com a Árvore de "
        "Decisão (classe prevista, probabilidade e caminho de decisão).",
        "04_resultado_regressao.png": "Resultado com a Regressão Logística para os mesmos "
        "dados (contribuições e reconstrução do logit).",
        "05_experimentos_concluidos.png": "Registro dos experimentos: acompanhamento por caso e "
        "método e histórico oficial.",
        "06_matrizes_confusao.png": "Consulta ao painel comparativo: matrizes de confusão.",
        "07_comparacao_modelos.png": "Indicadores dos dois métodos no painel comparativo.",
    }
    for name, caption in steps.items():
        path = screenshots_dir / name
        if path.is_file():
            story += figure(path, caption, 9.5 * cm)
        else:
            story.append(pending_note(f"screenshot docs/screenshots/{name} ausente ({caption})"))

    # ---------------- 6. Experimentos
    story.append(P("6. Experimentos realizados", "h1"))
    analysis = comparative_analysis(evaluation)
    story.append(P(_esc(analysis["status"])))
    if evaluation.is_complete:
        story.append(P(f"Foram registradas {evaluation.total} classificações pela interface."))
    by_case = comparison_by_case(records_active)
    if by_case.empty:
        story.append(pending_note("nenhuma classificação oficial registrada no banco."))
    else:
        dt_l, lr_l = (
            config.METHODS[config.DECISION_TREE],
            config.METHODS[config.LOGISTIC_REGRESSION],
        )
        rows = [
            [
                "Caso",
                "Classe real",
                "Previsão Árvore",
                "P(1) Árvore",
                "Previsão Regressão",
                "P(1) Regressão",
            ]
        ]
        for _, r in by_case.iterrows():
            rows.append(
                [
                    r["Caso"],
                    r["Classe real"],
                    r[f"Previsão — {dt_l}"],
                    format_prob(r[f"Probabilidade — {dt_l}"]),
                    r[f"Previsão — {lr_l}"],
                    format_prob(r[f"Probabilidade — {lr_l}"]),
                ]
            )
        story += [
            _table(rows, [1.6 * cm, 2.4 * cm, 2.9 * cm, 2.6 * cm, 3.2 * cm, width - 12.7 * cm], st),
            table_caption(
                "Resultados por caso, recuperados do banco de experimentos "
                "(P(1) = probabilidade estimada da classe positiva)."
            ),
        ]

    # ---------------- 7. Resultados
    story += [P("7. Resultados", "h1")]
    metrics_for_report = evaluation.metrics_all
    if evaluation.total == 0:
        story.append(pending_note("métricas serão calculadas após os experimentos oficiais."))
    else:
        if not evaluation.is_complete:
            story.append(
                P(
                    "Os valores abaixo são PARCIAIS e consideram todos os registros "
                    "existentes de cada método.",
                    "warn",
                )
            )
        story += figure(
            confusion_figure(metrics_for_report, fig_dir / "matrizes.png"),
            "Matrizes de confusão (linhas: classe real; colunas: classe prevista; ordem [0, 1]).",
            7.5 * cm,
        )
        mt = metrics_table(metrics_for_report)
        rows = [list(mt.columns)] + [[str(v) for v in row] for row in mt.values.tolist()]
        story.append(
            KeepTogether(
                [
                    _table(rows, [5.5 * cm, (width - 5.5 * cm) / 2, (width - 5.5 * cm) / 2], st),
                    table_caption(
                        "Comparação das métricas (classe positiva = 1). “não definida” "
                        "indica divisão por zero."
                    ),
                ]
            )
        )
        story += figure(
            metrics_bar_figure(metrics_for_report, fig_dir / "metricas.png"),
            "Comparação gráfica das métricas.",
            7 * cm,
        )

    # ---------------- 8. Discussão
    story += [P("8. Discussão", "h1")]
    if evaluation.total == 0:
        story.append(pending_note("discussão depende dos resultados reais dos experimentos."))
    else:
        story += [P(f"• {_esc(f)}") for f in analysis["findings"]]
    story += [P(_esc(analysis["context"])), P("<b>Limitações.</b>")]
    story += [P(f"• {_esc(lim)}") for lim in analysis["limitations"]]

    # ---------------- 9. Conclusão
    story += [P("9. Conclusão", "h1")]
    if evaluation.is_complete:
        story.append(P(_esc(analysis["conclusion"])))
    else:
        story.append(
            pending_note("a conclusão só será apresentada após a conclusão dos 24 experimentos.")
        )

    # ---------------- Referências e código
    story += [
        P("Referências", "h1"),
        P(_esc(config.DATASET_CITATION)),
        P(
            "Detrano, R. et al. (1989). International application of a new probability algorithm "
            "for the diagnosis of coronary artery disease. American Journal of Cardiology, 64(5), "
            "304–310. (artigo introdutório indicado na página da base)"
        ),
        P(
            "Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. Journal of "
            "Machine Learning Research, 12, 2825–2830."
        ),
        P(
            "scikit-learn. "
            + _pdf_link("https://scikit-learn.org/stable/modules/tree.html", "Decision Trees")
            + "."
        ),
        P(
            "scikit-learn. "
            + _pdf_link(
                "https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression",
                "Logistic Regression",
            )
            + "."
        ),
        P(
            "scikit-learn. "
            + _pdf_link(
                "https://scikit-learn.org/stable/modules/model_evaluation.html",
                "Metrics and scoring",
            )
            + "."
        ),
        P("Código-fonte", "h1"),
        P(
            _pdf_link(info.repository_url.strip())
            if is_valid_url(info.repository_url)
            else "PENDENTE: link do repositório não informado.",
            "body" if is_valid_url(info.repository_url) else "warn",
        ),
        Spacer(1, 6),
        P(
            f"Versão do treinamento: {_esc(metadata['training_version'])} · Gerado em "
            f"{datetime.now().strftime('%d/%m/%Y %H:%M')}",
            "small",
        ),
    ]

    title = f"CardioDecision — {kind}"
    deco = _page_decorator(title, None if final else "VERSÃO PRELIMINAR — INCOMPLETA")
    doc.build(story, onFirstPage=deco, onLaterPages=deco)
    return output


# ================================================================= Fluxo do projeto
def export_project_csvs(
    metadata: dict, db_path: Path | None = None, reports_dir: Path = config.REPORTS_DIR
) -> list[Path]:
    """Grava os CSVs a partir dos registros reais (mesmos dados da interface e do PDF)."""
    from src.database import official_runs_df
    from src.exports import (
        cases_export,
        experiments_export,
        metadata_export,
        metrics_export,
        write_csv,
    )

    version = metadata["training_version"]
    active = official_runs_df(version, db_path=db_path)
    every = official_runs_df(version, include_superseded=True, db_path=db_path)
    written = [write_csv(metadata_export(metadata), reports_dir / "metadados_treinamento.csv")]
    if every.empty:
        return written  # sem resultados: nenhum CSV de resultados é criado
    written += [
        write_csv(experiments_export(every), reports_dir / "experimentos.csv"),
        write_csv(cases_export(active), reports_dir / "comparacao_casos.csv"),
        write_csv(metrics_export(evaluate_records(active)), reports_dir / "metricas.csv"),
    ]
    return written


def generate_project_report(
    final: bool, info: ReportInfo | None = None, db_path: Path | None = None
) -> Path:
    """Gera o relatório oficial do projeto (interface e linha de comando usam esta função)."""
    from src.database import official_runs_df
    from src.prediction import load_metadata, load_model

    metadata = load_metadata()
    info = info or ReportInfo.load()
    active = official_runs_df(metadata["training_version"], db_path=db_path)
    tree = load_model(config.DECISION_TREE, metadata)
    output = config.FINAL_REPORT_FILE if final else config.PRELIMINARY_REPORT_FILE
    path = build_report(
        final=final,
        info=info,
        metadata=metadata,
        records_active=active,
        output=output,
        tree_pipeline=tree,
    )
    export_project_csvs(metadata, db_path=db_path)
    return path
