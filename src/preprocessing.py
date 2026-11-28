"""Pipelines de pré-processamento e modelos (ColumnTransformer + Pipeline)."""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src import config
from src.schema import CATEGORICAL_FEATURES, FEATURE_NAMES, FEATURES_BY_NAME, NUMERIC_FEATURES


def build_preprocessor(scale_numeric: bool) -> ColumnTransformer:
    """One-hot nas categóricas (ambos os métodos); padronização numérica só se solicitada.

    As categorias são fixadas pelo dicionário de dados, garantindo colunas estáveis mesmo
    que alguma categoria não apareça no treinamento.
    """
    categories = [sorted(FEATURES_BY_NAME[c].categories) for c in CATEGORICAL_FEATURES]
    numeric = StandardScaler() if scale_numeric else "passthrough"
    return ColumnTransformer(
        transformers=[
            ("num", numeric, list(NUMERIC_FEATURES)),
            (
                "cat",
                OneHotEncoder(categories=categories, handle_unknown="ignore", sparse_output=False),
                list(CATEGORICAL_FEATURES),
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def build_pipeline(method: str) -> Pipeline:
    if method == config.DECISION_TREE:
        return Pipeline(
            [
                ("preprocess", build_preprocessor(scale_numeric=False)),
                ("model", DecisionTreeClassifier(**config.DECISION_TREE_PARAMS)),
            ]
        )
    if method == config.LOGISTIC_REGRESSION:
        return Pipeline(
            [
                ("preprocess", build_preprocessor(scale_numeric=True)),
                ("model", LogisticRegression(**config.LOGISTIC_REGRESSION_PARAMS)),
            ]
        )
    raise ValueError(f"Método desconhecido: {method}")


def to_model_frame(values: dict) -> pd.DataFrame:
    """Converte um dicionário validado em DataFrame de uma linha na ordem oficial."""
    row = {}
    for name in FEATURE_NAMES:
        row[name] = float(values[name]) if name in NUMERIC_FEATURES else int(values[name])
    return pd.DataFrame([row], columns=list(FEATURE_NAMES))


def preprocessing_description() -> dict:
    return {
        "numeric_features": list(NUMERIC_FEATURES),
        "categorical_features": list(CATEGORICAL_FEATURES),
        "categorical_encoding": "OneHotEncoder(handle_unknown='ignore'), categorias fixas do "
        "dicionário de dados (codificação original Cleveland)",
        "decision_tree_numeric": "sem transformação (passthrough)",
        "logistic_regression_numeric": "StandardScaler ajustado apenas no treinamento",
        "missing_values": "registros incompletos removidos antes da divisão",
    }
