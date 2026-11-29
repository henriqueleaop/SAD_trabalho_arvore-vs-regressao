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


BOTH_HIT = "Ambos acertaram"
BOTH_MISS = "Ambos erraram"
ONLY_TREE = "Só a árvore acertou"
ONLY_LOGISTIC = "Só a regressão acertou"


@dataclass(frozen=True)
class PairedEvaluation:
    """Comparação pareada: um resultado de cada método para o mesmo registro de referência."""

    pairs: pd.DataFrame  # record_id, true_class, pred_<método>, prob_<método>, situation
    incomplete: dict[str, str]  # record_id -> método ausente
    n_custom: int  # testes personalizados (sem registro de referência), fora das métricas
    metrics: dict[str, Metrics]

    @property
    def n_pairs(self) -> int:
        return len(self.pairs)


def _situation(tree_hit: bool, logistic_hit: bool) -> str:
    if tree_hit and logistic_hit:
        return BOTH_HIT
    if tree_hit:
        return ONLY_TREE
    return ONLY_LOGISTIC if logistic_hit else BOTH_MISS


def evaluate_pairs(tests: pd.DataFrame) -> PairedEvaluation:
    """`tests`: testes salvos, do mais recente para o mais antigo.

    Só entram testes com registro de referência e classe verdadeira conhecida. Se houver mais de
    um teste do mesmo método para o mesmo registro, vale o mais recente.
    """
    valid = tests[tests["record_id"].notna() & tests["true_class"].notna()]
    latest = valid.drop_duplicates(["record_id", "method"])
    rows: list[dict] = []
    incomplete: dict[str, str] = {}
    for record_id, group in latest.groupby("record_id", sort=True):
        by_method = {r["method"]: r for _, r in group.iterrows()}
        missing = [m for m in config.METHODS if m not in by_method]
        if missing:
            incomplete[str(record_id)] = missing[0]
            continue
        true_class = int(group["true_class"].iloc[0])
        row: dict[str, Any] = {"record_id": record_id, "true_class": true_class}
        for method in config.METHODS:
            row[f"pred_{method}"] = int(by_method[method]["predicted_class"])
            row[f"prob_{method}"] = float(by_method[method]["probability"])
        row["situation"] = _situation(
            row[f"pred_{config.DECISION_TREE}"] == true_class,
            row[f"pred_{config.LOGISTIC_REGRESSION}"] == true_class,
        )
        rows.append(row)
    columns = ["record_id", "true_class"]
    for method in config.METHODS:
        columns += [f"pred_{method}", f"prob_{method}"]
    pairs = pd.DataFrame(rows, columns=[*columns, "situation"])
    metrics = {m: compute_metrics(pairs["true_class"], pairs[f"pred_{m}"]) for m in config.METHODS}
    return PairedEvaluation(pairs, incomplete, len(tests) - len(valid), metrics)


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
        int(k): int(v) for k, v in ordered[TARGET].astype(int).value_counts().sort_index().items()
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
