"""Exportações CSV compatíveis com planilhas em português do Brasil.

Formato: separador ';', decimal ',', codificação UTF-8 com BOM (abre corretamente no Excel).
Os mesmos DataFrames alimentam a interface, os CSVs e o relatório PDF.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import pandas as pd

from src import config
from src.experiments import comparison_by_case, history_table
from src.metrics import Evaluation, Metrics

CSV_KW = {"sep": ";", "decimal": ",", "index": False}
ENCODING = "utf-8-sig"

METRIC_ROWS: tuple[tuple[str, str], ...] = (
    ("Casos avaliados", "n"),
    ("Verdadeiros positivos", "tp"),
    ("Falsos positivos", "fp"),
    ("Verdadeiros negativos", "tn"),
    ("Falsos negativos", "fn"),
    ("Precisão", "precision"),
    ("Recall", "recall"),
    ("F-Score", "f1"),
    ("Acurácia", "accuracy"),
    ("Especificidade", "specificity"),
)
RATE_FIELDS = {"precision", "recall", "f1", "accuracy", "specificity"}


def metrics_table(metrics: dict[str, Metrics], formatted: bool = True) -> pd.DataFrame:
    from src.metrics import format_pct

    rows = []
    for label, key in METRIC_ROWS:
        row = {"Métrica": label}
        for method, mlabel in config.METHODS.items():
            value = getattr(metrics[method], key)
            if formatted and key in RATE_FIELDS:
                row[mlabel] = format_pct(value)
            else:
                row[mlabel] = value
        rows.append(row)
    return pd.DataFrame(rows)


def metrics_export(evaluation: Evaluation) -> pd.DataFrame:
    df = metrics_table(evaluation.metrics_all, formatted=False)
    df.insert(1, "Situação", evaluation.state)
    return df


def metadata_export(metadata: dict) -> pd.DataFrame:
    d = metadata["data"]
    rows = [
        ("Versão do treinamento", metadata["training_version"]),
        ("Data do treinamento (UTC)", metadata["trained_at"]),
        ("Base", metadata["dataset"]["name"]),
        ("Página oficial", metadata["dataset"]["page_url"]),
        ("DOI", metadata["dataset"]["doi"]),
        ("SHA-256 do arquivo", metadata["dataset"]["sha256"]),
        ("Registros originais", d["n_original"]),
        ("Registros removidos", d["n_removed"]),
        ("Registros finais", d["n_final"]),
        ("Registros de treinamento", d["n_train"]),
        ("Registros de teste", d["n_test"]),
        ("Seed", metadata["random_state"]),
        ("Limiar", metadata["threshold"]),
        (
            "Hiperparâmetros — Árvore",
            json.dumps(metadata["models"][config.DECISION_TREE]["hyperparameters"]),
        ),
        (
            "Hiperparâmetros — Regressão",
            json.dumps(metadata["models"][config.LOGISTIC_REGRESSION]["hyperparameters"]),
        ),
        ("Versões", json.dumps(metadata["library_versions"])),
    ]
    return pd.DataFrame(rows, columns=["Item", "Valor"])


def experiments_export(records_all: pd.DataFrame) -> pd.DataFrame:
    return history_table(records_all)


def cases_export(records_active: pd.DataFrame) -> pd.DataFrame:
    return comparison_by_case(records_active)


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    buf = io.StringIO()
    df.to_csv(buf, **CSV_KW)
    return buf.getvalue().encode(ENCODING)


def write_csv(df: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, encoding=ENCODING, **CSV_KW)
    return path
