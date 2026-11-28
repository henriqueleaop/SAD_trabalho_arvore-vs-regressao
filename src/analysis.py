"""Análise comparativa textual determinística, baseada nos registros efetivos."""

from __future__ import annotations

from src import config
from src.metrics import Evaluation, Metrics, format_pct

DT = config.DECISION_TREE
LR = config.LOGISTIC_REGRESSION
NAMES = config.METHODS

LIMITATIONS: tuple[str, ...] = (
    "A base de dados é relativamente pequena (Cleveland, 303 registros originais).",
    "Os dados são históricos (coletados no fim da década de 1980) e não refletem a prática "
    "clínica contemporânea.",
    "Não houve validação clínica contemporânea nem validação externa em outra população.",
    "O experimento pela interface contém apenas 12 casos por método.",
    "A seleção dos casos é balanceada (6 positivos e 6 negativos) e não representa a "
    "prevalência real da doença.",
    "Pode haver vieses de amostragem e de registro na base original, limitando a generalização.",
    "As probabilidades estimadas não estão necessariamente calibradas para uso clínico.",
    "Não há evidências suficientes para afirmar superioridade estatística ou clínica de um "
    "algoritmo sobre o outro.",
)

INTERPRETABILITY = (
    "Quanto à interpretabilidade, a Árvore de Decisão expõe regras explícitas e o caminho "
    "percorrido em cada classificação, enquanto a Regressão Logística permite decompor o logit "
    "em contribuições aditivas dos atributos transformados. Ambas são interpretáveis, porém de "
    "formas diferentes; os coeficientes indicam associações estatísticas, não causalidade."
)

CONTEXT = (
    "Em aplicações de triagem, falsos negativos (casos com doença classificados como ausência) "
    "costumam representar uma preocupação importante, pois podem atrasar investigações; falsos "
    "positivos também têm consequências, como exames adicionais e ansiedade desnecessária."
)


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


def comparative_analysis(evaluation: Evaluation) -> dict[str, list[str] | str]:
    """Retorna {'status', 'findings', 'context', 'limitations', 'conclusion'}."""
    if evaluation.total == 0:
        return {
            "status": "Nenhum experimento oficial registrado. A análise será gerada a partir "
            "dos registros efetivos.",
            "findings": [],
            "context": CONTEXT,
            "limitations": list(LIMITATIONS),
            "conclusion": "Sem resultados; nenhuma conclusão pode ser apresentada.",
        }
    complete = evaluation.is_complete
    metrics = evaluation.metrics_all if complete else evaluation.metrics_common
    a: Metrics = metrics[DT]
    b: Metrics = metrics[LR]
    if complete:
        status = (
            "Experimento concluído: os dois métodos foram avaliados nos mesmos "
            f"{config.N_CASES} casos."
        )
    else:
        status = (
            f"Resultados PARCIAIS ({evaluation.total} de {2 * config.N_CASES} "
            f"classificações). A comparação abaixo considera apenas os "
            f"{len(evaluation.common_cases)} casos avaliados pelos dois métodos. "
            "Nenhuma conclusão definitiva é apresentada."
        )
    if a.n == 0:
        return {
            "status": status,
            "findings": [
                "Ainda não há casos avaliados pelos dois métodos para comparação pareada."
            ],
            "context": CONTEXT,
            "limitations": list(LIMITATIONS),
            "conclusion": "Conclusão pendente até a realização dos 24 experimentos.",
        }

    findings = [
        _cmp(a.recall, b.recall, "Recall (sensibilidade)"),
        _cmp_count(a.fn, b.fn, "Falsos negativos"),
        _cmp(a.f1, b.f1, "F-Score"),
        _cmp(a.precision, b.precision, "Precisão"),
        _cmp(a.accuracy, b.accuracy, "Acurácia"),
        _cmp(a.specificity, b.specificity, "Especificidade"),
        _cmp_count(a.fp, b.fp, "Falsos positivos"),
    ]
    findings = [f for f in findings if f]

    trade_offs: list[str] = []
    if None not in (a.precision, b.precision, a.recall, b.recall):
        if a.precision > b.precision and a.recall < b.recall:
            trade_offs.append(f"{NAMES[DT]} obteve maior precisão, mas menor recall.")
        if b.precision > a.precision and b.recall < a.recall:
            trade_offs.append(f"{NAMES[LR]} obteve maior precisão, mas menor recall.")
    findings.extend(trade_offs)
    findings.append(INTERPRETABILITY)

    if not complete:
        conclusion = "Conclusão pendente até a realização e validação dos 24 experimentos."
    else:
        conclusion = _conclusion(a, b, bool(trade_offs))
    return {
        "status": status,
        "findings": findings,
        "context": CONTEXT,
        "limitations": list(LIMITATIONS),
        "conclusion": conclusion,
    }


def _conclusion(a: Metrics, b: Metrics, has_trade_off: bool) -> str:
    scope = (
        "Esta conclusão restringe-se ao desempenho observado nos 12 casos do experimento "
        "acadêmico e não permite generalização clínica ou estatística."
    )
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
            f"No experimento, {NAMES[fewer]} produziu menos falsos negativos "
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
