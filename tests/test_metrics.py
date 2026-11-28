"""Métricas com exemplos SINTÉTICOS de valores conhecidos."""

import math

from src import config
from src.metrics import (
    STATE_COMPLETE,
    STATE_EMPTY,
    STATE_PARTIAL,
    compute_metrics,
    evaluate_records,
    format_pct,
    validate_final,
)
from tests.conftest import make_records

DT, LR = config.DECISION_TREE, config.LOGISTIC_REGRESSION


def test_known_example():
    y_true = [1, 1, 1, 1, 0, 0, 0, 0, 1, 0]
    y_pred = [1, 1, 1, 0, 0, 0, 1, 0, 0, 0]
    m = compute_metrics(y_true, y_pred)
    assert (m.tp, m.fp, m.tn, m.fn) == (3, 1, 4, 2)
    assert m.matrix == [[4, 1], [2, 3]]
    assert math.isclose(m.precision, 3 / 4)
    assert math.isclose(m.recall, 3 / 5)
    assert math.isclose(m.f1, 2 * 0.75 * 0.6 / (0.75 + 0.6))
    assert math.isclose(m.accuracy, 7 / 10)
    assert math.isclose(m.specificity, 4 / 5)


def test_zero_division_is_undefined_not_zero():
    m = compute_metrics([1, 0, 1], [0, 0, 0])  # nenhuma previsão positiva
    assert m.precision is None and m.f1 is None
    assert m.recall == 0.0
    assert format_pct(m.precision) == "não definida"


def test_missing_class_still_2x2():
    m = compute_metrics([0, 0, 0], [0, 1, 0])
    assert m.matrix == [[2, 1], [0, 0]]
    assert m.recall is None  # sem positivos reais
    assert math.isclose(m.specificity, 2 / 3)


def test_empty():
    m = compute_metrics([], [])
    assert m.n == 0 and m.precision is None and m.accuracy is None


def test_format_pct_two_decimals():
    assert format_pct(2 / 3) == "66,67%"


def _complete_records(dt_preds, lr_preds):
    truths = [0] * 6 + [1] * 6
    rows = []
    for i, case in enumerate(config.CASE_IDS):
        rows.append((case, DT, truths[i], dt_preds[i]))
        rows.append((case, LR, truths[i], lr_preds[i]))
    return make_records(rows)


def test_evaluation_states():
    assert evaluate_records(make_records([])).state == STATE_EMPTY
    partial = make_records([("C01", DT, 1, 1), ("C01", LR, 1, 0), ("C02", DT, 0, 0)])
    ev = evaluate_records(partial)
    assert ev.state == STATE_PARTIAL
    assert ev.common_cases == ["C01"]
    assert ev.metrics_common[DT].n == 1 and ev.metrics_all[DT].n == 2
    full = _complete_records([0] * 6 + [1] * 6, [0] * 5 + [1] + [1] * 5 + [0])
    ev = evaluate_records(full)
    assert ev.state == STATE_COMPLETE and ev.total == 24
    assert ev.metrics_all[LR].fn == 1 and ev.metrics_all[LR].fp == 1


def test_final_validation_detects_problems():
    full = _complete_records([0] * 12, [1] * 12)
    assert validate_final(full) == []
    broken = full[~((full["case_id"] == "C12") & (full["method"] == LR))]
    assert validate_final(broken)
    swapped = full.copy()
    swapped.loc[swapped.index[0], "case_id"] = "C99"
    assert validate_final(swapped)
