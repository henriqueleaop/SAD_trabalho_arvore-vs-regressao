"""Análise comparativa textual determinística, baseada nos registros efetivos."""

from __future__ import annotations

from src import config
from src.metrics import Metrics, PairedEvaluation, format_pct

DT = config.DECISION_TREE
LR = config.LOGISTIC_REGRESSION
NAMES = config.METHODS


def _cmp(a: float | None, b: float | None, name: str, higher_better: bool = True) -> str | None:
    if a is None or b is None:
        return (
            f"{name}: não é possível comparar, pois a métrica não está definida para "
            f"pelo menos um dos métodos."
        )
    if abs(a - b) < 1e-12:
        return f"{name}: os dois métodos obtiveram o mesmo valor ({format_pct(a)})."
    best = DT if (a > b) == higher_better else LR
    return (
        f"{name}: {NAMES[best]} obteve valor {'maior' if higher_better else 'menor'} "
        f"({format_pct(a)} na Árvore de Decisão; {format_pct(b)} na Regressão Logística)."
    )


def _cmp_count(a: int, b: int, name: str) -> str:
    if a == b:
        return f"{name}: ambos os métodos produziram {a}."
    fewer = DT if a < b else LR
    more = LR if fewer == DT else DT
    return (
        f"{name}: {NAMES[fewer]} produziu menos ({min(a, b)}) do que a {NAMES[more]} ({max(a, b)})."
    )


def comparative_analysis(evaluation: PairedEvaluation) -> tuple[list[str], str]:
    """Retorna (constatações, conclusão) sobre os pares completos."""
    a: Metrics = evaluation.metrics[DT]
    b: Metrics = evaluation.metrics[LR]
    findings = [
        _cmp(a.recall, b.recall, "Recall (sensibilidade)"),
        _cmp_count(a.fn, b.fn, "Falsos negativos"),
        _cmp(a.f1, b.f1, "F-Score"),
        _cmp(a.precision, b.precision, "Precisão"),
        _cmp(a.accuracy, b.accuracy, "Acurácia"),
        _cmp(a.specificity, b.specificity, "Especificidade"),
        _cmp_count(a.fp, b.fp, "Falsos positivos"),
    ]
    has_trade_off = False
    if None not in (a.precision, b.precision, a.recall, b.recall):
        for x, y, name in ((a, b, NAMES[DT]), (b, a, NAMES[LR])):
            if x.precision > y.precision and x.recall < y.recall:
                findings.append(f"{name} obteve maior precisão, mas menor recall.")
                has_trade_off = True
    return [f for f in findings if f], _conclusion(a, b, has_trade_off)


def _conclusion(a: Metrics, b: Metrics, has_trade_off: bool) -> str:
    scope = f"Vale apenas para os {a.n} registros comparados."
    same = (a.tp, a.fp, a.tn, a.fn) == (b.tp, b.fp, b.tn, b.fn)
    if same:
        return (
            "Os dois métodos apresentaram resultados equivalentes em todas as métricas "
            "observadas (mesmas contagens de VP, FP, VN e FN). " + scope
        )
    if a.fn != b.fn:
        fewer = DT if a.fn < b.fn else LR
        other = LR if fewer == DT else DT
        text = (
            f"{NAMES[fewer]} produziu menos falsos negativos "
            f"({min(a.fn, b.fn)} contra {max(a.fn, b.fn)}) e, portanto, maior recall, "
            f"identificando mais casos positivos que a {NAMES[other]}. "
        )
        fa, fb = (a.f1, b.f1) if fewer == DT else (b.f1, a.f1)
        if fa is not None and fb is not None and fa < fb:
            text += (
                "Entretanto, seu F-Score foi menor, o que caracteriza um trade-off entre "
                "identificação de positivos e equilíbrio geral. "
            )
        elif has_trade_off:
            text += "Há trade-offs entre precisão e recall que devem ser considerados. "
        return text + scope
    text = (
        f"Os dois métodos produziram a mesma quantidade de falsos negativos ({a.fn}) e o "
        "mesmo recall. "
    )
    if a.f1 is not None and b.f1 is not None and abs(a.f1 - b.f1) > 1e-12:
        best = DT if a.f1 > b.f1 else LR
        text += (
            f"{NAMES[best]} obteve F-Score maior ({format_pct(max(a.f1, b.f1))} contra "
            f"{format_pct(min(a.f1, b.f1))}), associado a menos falsos positivos. "
        )
    else:
        text += "As diferenças restantes não permitem apontar um método preferível. "
    return text + scope
