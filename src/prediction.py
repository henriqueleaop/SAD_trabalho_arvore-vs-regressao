"""Carregamento verificado dos pipelines e classificação individual."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.pipeline import Pipeline

from src import config
from src.dataset import sha256_file
from src.preprocessing import to_model_frame
from src.schema import validate_inputs


class ModelArtifactError(RuntimeError):
    """Artefato ausente, adulterado ou incompatível com os metadados."""


def load_metadata(path: Path = config.METADATA_FILE) -> dict:
    if not path.exists():
        raise ModelArtifactError(f"Metadados ausentes ({path}). Execute: python scripts/setup.py")
    return json.loads(path.read_text(encoding="utf-8"))


def load_model(method: str, metadata: dict, models_dir: Path = config.MODELS_DIR) -> Pipeline:
    """Carrega o pipeline somente se o SHA-256 coincidir com o registrado no treinamento local."""
    if method not in config.METHODS:
        raise ValueError(f"Método desconhecido: {method}")
    info = metadata["models"][method]
    path = models_dir / info["file"]
    if not path.exists():
        raise ModelArtifactError(f"Modelo ausente: {path}. Execute: python scripts/setup.py")
    if sha256_file(path) != info["sha256"]:
        raise ModelArtifactError(
            f"O arquivo {path.name} não corresponde ao hash registrado em metadata.json. "
            "Por segurança, ele não será carregado. Refaça o treinamento local."
        )
    pipe = joblib.load(path)  # arquivo gerado localmente e verificado por hash
    if [int(c) for c in pipe.classes_] != info["classes"]:
        raise ModelArtifactError(f"Classes do modelo {method} divergem dos metadados.")
    return pipe


def positive_class_index(pipe: Pipeline) -> int:
    classes = [int(c) for c in pipe.classes_]
    if config.POSITIVE_CLASS not in classes:
        raise ModelArtifactError("Classe positiva ausente do modelo.")
    return classes.index(config.POSITIVE_CLASS)


@dataclass(frozen=True)
class PredictionResult:
    method: str
    predicted_class: int
    probability: float  # probabilidade estimada da classe positiva
    threshold: float
    inputs: dict

    @property
    def method_label(self) -> str:
        return config.METHODS[self.method]

    @property
    def class_label(self) -> str:
        return config.CLASS_LABELS[self.predicted_class]


def apply_threshold(probability: float, threshold: float = config.THRESHOLD) -> int:
    return config.POSITIVE_CLASS if probability >= threshold else config.NEGATIVE_CLASS


def predict(
    pipe: Pipeline, method: str, raw_inputs: Mapping[str, Any], threshold: float = config.THRESHOLD
) -> PredictionResult:
    """Valida a entrada e classifica um único registro."""
    values = validate_inputs(raw_inputs)
    frame = to_model_frame(values)
    proba = pipe.predict_proba(frame)[0]
    p_pos = float(proba[positive_class_index(pipe)])
    if not (0.0 <= p_pos <= 1.0) or not np.isfinite(p_pos):
        raise ModelArtifactError("Probabilidade inválida retornada pelo modelo.")
    return PredictionResult(
        method=method,
        predicted_class=apply_threshold(p_pos, threshold),
        probability=p_pos,
        threshold=threshold,
        inputs=values,
    )
