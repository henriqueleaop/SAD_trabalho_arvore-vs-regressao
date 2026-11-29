"""Métricas de classificação calculadas exclusivamente a partir de registros efetivos.

Matriz de confusão com labels=[0, 1]: linhas = classe real, colunas = classe prevista.
    [[VN, FP],
     [FN, VP]]
Métricas indefinidas (divisão por zero) são representadas por None — nunca por 0%.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src import config

STATE_EMPTY = "sem resultados"
STATE_PARTIAL = "parcial"
STATE_COMPLETE = "concluído"


@dataclass(frozen=True)
class Metrics:
    n: int
    tp: int
    fp: int
    tn: int
    fn: int
    precision: float | None
    recall: float | None
    f1: float | None
    accuracy: float | None
    specificity: float | None

    @property
    def matrix(self) -> list[list[int]]:
        return [[self.tn, self.fp], [self.fn, self.tp]]

    def to_dict(self) -> dict:
        return asdict(self)


def _nan_to_none(value: float) -> float | None:
    value = float(value)
    return None if math.isnan(value) else value


def compute_metrics(y_true: Sequence[int], y_pred: Sequence[int]) -> Metrics:
    """Calcula VP/FP/VN/FN e métricas da classe positiva (1).

    Usa zero_division=np.nan no scikit-learn e converte NaN em None ("não definida").
    """
    y_true = np.asarray(list(y_true), dtype=int)
    y_pred = np.asarray(list(y_pred), dtype=int)
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true e y_pred com tamanhos diferentes.")
    n = int(y_true.size)
    if n == 0:
        return Metrics(0, 0, 0, 0, 0, None, None, None, None, None)
    labels = [config.NEGATIVE_CLASS, config.POSITIVE_CLASS]
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    tn, fp, fn, tp = (int(v) for v in cm.ravel())
    kw = {"labels": labels, "pos_label": config.POSITIVE_CLASS, "zero_division": np.nan}
    precision = _nan_to_none(precision_score(y_true, y_pred, **kw))
    recall = _nan_to_none(recall_score(y_true, y_pred, **kw))
    if precision is None or recall is None:
        f1 = None
    else:
        f1 = _nan_to_none(f1_score(y_true, y_pred, **kw))
    accuracy = float(accuracy_score(y_true, y_pred))
    specificity = tn / (tn + fp) if (tn + fp) > 0 else None
    return Metrics(n, tp, fp, tn, fn, precision, recall, f1, accuracy, specificity)


def format_pct(value: float | None) -> str:
    if value is None:
        return "não definida"
    return f"{value * 100:.2f}%".replace(".", ",")


def format_prob(value: float | None) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "—"
    return f"{value * 100:.2f}%".replace(".", ",")


@dataclass
class Evaluation:
    """Situação dos experimentos oficiais para uma versão do treinamento."""

    state: str
    counts: dict[str, int]
    common_cases: list[str]
    metrics_all: dict[str, Metrics]  # todos os registros de cada método
    metrics_common: dict[str, Metrics]  # apenas casos avaliados pelos dois métodos
    issues: list[str]

    @property
    def total(self) -> int:
        return sum(self.counts.values())

    @property
    def is_complete(self) -> bool:
        return self.state == STATE_COMPLETE


def evaluate_records(records: pd.DataFrame) -> Evaluation:
    """`records`: registros ATIVOS (colunas case_id, method, predicted_class, true_class)."""
    counts = {m: 0 for m in config.METHODS}
    per_method_cases: dict[str, set[str]] = {m: set() for m in config.METHODS}
    metrics_all: dict[str, Metrics] = {}
    for method in config.METHODS:
        sub = records[records["method"] == method] if not records.empty else records
        counts[method] = int(len(sub))
        per_method_cases[method] = set(sub["case_id"]) if not sub.empty else set()
        metrics_all[method] = compute_metrics(
            sub["true_class"] if not sub.empty else [],
            sub["predicted_class"] if not sub.empty else [],
        )
    common = sorted(set.intersection(*per_method_cases.values()))
    metrics_common: dict[str, Metrics] = {}
    for method in config.METHODS:
        sub = (
            records[(records["method"] == method) & (records["case_id"].isin(common))]
            if not records.empty
            else records
        )
        metrics_common[method] = compute_metrics(
            sub["true_class"] if not sub.empty else [],
            sub["predicted_class"] if not sub.empty else [],
        )
    issues = validate_final(records)
    total = sum(counts.values())
    if total == 0:
        state = STATE_EMPTY
    elif not issues:
        state = STATE_COMPLETE
    else:
        state = STATE_PARTIAL
    return Evaluation(state, counts, common, metrics_all, metrics_common, issues)


def validate_final(records: pd.DataFrame) -> list[str]:
    """Retorna a lista de inconsistências que impedem considerar o experimento concluído."""
    issues: list[str] = []
    expected_cases = set(config.CASE_IDS)
    half = config.N_CASES_PER_CLASS
    cases_by_method: dict[str, set[str]] = {}
    for method, label in config.METHODS.items():
        sub = records[records["method"] == method] if not records.empty else records
        n = len(sub)
        if n != config.N_CASES:
            issues.append(f"{label}: {n} de {config.N_CASES} registros válidos.")
        if not sub.empty and sub["case_id"].duplicated().any():
            issues.append(f"{label}: casos duplicados entre registros ativos.")
        cases = set(sub["case_id"]) if not sub.empty else set()
        cases_by_method[method] = cases
        if cases and not cases <= expected_cases:
            issues.append(f"{label}: casos desconhecidos {sorted(cases - expected_cases)}.")
        if n == config.N_CASES:
            pos = int((sub["true_class"] == 1).sum())
            neg = int((sub["true_class"] == 0).sum())
            if pos != half or neg != half:
                issues.append(
                    f"{label}: esperados {half} positivos e {half} negativos "
                    f"(obtidos {pos} e {neg})."
                )
            m = compute_metrics(sub["true_class"], sub["predicted_class"])
            if m.tp + m.fn != half or m.tn + m.fp != half or m.n != config.N_CASES:
                issues.append(f"{label}: contagens VP/FP/VN/FN inconsistentes.")
    sets = list(cases_by_method.values())
    if len(sets) == 2 and sets[0] != sets[1]:
        issues.append("Os dois métodos não foram avaliados exatamente nos mesmos casos.")
    return issues


@dataclass(frozen=True)
class TestSetEvaluation:
    """Avaliação automática dos modelos sobre todos os registros do conjunto de teste."""

    n_records: int
    class_distribution: dict[int, int]
    threshold: float
    metrics: dict[str, Metrics]
    predictions: pd.DataFrame


def evaluate_test_set(
    models: Mapping[str, Any],
    test_df: pd.DataFrame,
    threshold: float = config.THRESHOLD,
) -> TestSetEvaluation:
    """Avalia os modelos já treinados exatamente sobre os mesmos registros de teste.

    Reutiliza `compute_metrics` e aplica o mesmo limiar usado na classificação individual.
    Não altera nem grava nenhum registro no banco de experimentos.
    """
    from src.prediction import apply_threshold, positive_class_index
    from src.schema import FEATURE_NAMES, RECORD_ID, TARGET

    ordered = test_df.sort_values(RECORD_ID).reset_index(drop=True)
    X_test = ordered[list(FEATURE_NAMES)].copy()
    y_test = ordered[TARGET].astype(int).to_numpy()
    dist = {
        int(k): int(v)
        for k, v in ordered[TARGET].astype(int).value_counts().sort_index().items()
    }
    pred_table = pd.DataFrame({RECORD_ID: ordered[RECORD_ID], "true_class": y_test})
    metrics_by_method: dict[str, Metrics] = {}
    for method in config.METHODS:
        pipe = models[method]
        pos_idx = positive_class_index(pipe)
        probs = np.asarray(pipe.predict_proba(X_test)[:, pos_idx], dtype=float)
        preds = np.asarray([apply_threshold(float(p), threshold) for p in probs], dtype=int)
        metrics_by_method[method] = compute_metrics(y_test, preds)
        pred_table[f"pred_{method}"] = preds
        pred_table[f"prob_{method}"] = probs
    return TestSetEvaluation(
        n_records=int(len(ordered)),
        class_distribution=dist,
        threshold=float(threshold),
        metrics=metrics_by_method,
        predictions=pred_table,
    )
