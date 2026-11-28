"""Treinamento dos dois pipelines, persistência, metadados e preparação dos 12 casos.

Importante: este módulo NUNCA chama predict/predict_proba sobre o conjunto de teste
nem sobre os casos oficiais. A avaliação complementar (validação cruzada) é restrita
ao conjunto de treinamento.
"""

from __future__ import annotations

import hashlib
import json
import logging
import platform
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
import plotly
import reportlab
import sklearn
import streamlit
from sklearn.model_selection import StratifiedKFold, cross_validate

from src import config
from src.dataset import (
    assert_disjoint,
    clean_dataset,
    features_and_target,
    load_raw,
    sha256_file,
    split_dataset,
    verify_raw_file,
)
from src.preprocessing import build_pipeline, preprocessing_description
from src.schema import FEATURE_NAMES, NUMERIC_FEATURES, RECORD_ID, TARGET

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class ArtifactPaths:
    raw_file: Path = config.RAW_FILE
    processed_dir: Path = config.PROCESSED_DIR
    models_dir: Path = config.MODELS_DIR
    experiments_dir: Path = config.EXPERIMENTS_DIR

    @property
    def metadata(self) -> Path:
        return self.models_dir / config.METADATA_FILE.name

    def model(self, method: str) -> Path:
        return self.models_dir / config.MODEL_FILES[method].name

    @property
    def cases(self) -> Path:
        return self.experiments_dir / config.CASES_FILE.name

    @property
    def answer_key(self) -> Path:
        return self.experiments_dir / config.ANSWER_KEY_FILE.name

    @property
    def clean(self) -> Path:
        return self.processed_dir / config.CLEAN_FILE.name

    @property
    def split(self) -> Path:
        return self.processed_dir / config.SPLIT_FILE.name

    @property
    def cleaning_log(self) -> Path:
        return self.processed_dir / config.CLEANING_LOG_FILE.name


def library_versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "scikit-learn": sklearn.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "joblib": joblib.__version__,
        "matplotlib": matplotlib.__version__,
        "plotly": plotly.__version__,
        "streamlit": streamlit.__version__,
        "reportlab": reportlab.Version,
    }


def select_manual_cases(
    test: pd.DataFrame, per_class: int = config.N_CASES_PER_CLASS, seed: int = config.RANDOM_STATE
) -> pd.DataFrame:
    """Seleção pseudoaleatória reproduzível, apenas pela classe verdadeira.

    Não utiliza nenhuma previsão, probabilidade ou concordância entre modelos.
    """
    rng = np.random.default_rng(seed)
    chosen: list[pd.DataFrame] = []
    for cls in (config.NEGATIVE_CLASS, config.POSITIVE_CLASS):
        pool = test[test[TARGET] == cls].sort_values(RECORD_ID).reset_index(drop=True)
        if len(pool) < per_class:
            raise ValueError(f"Conjunto de teste com apenas {len(pool)} registros da classe {cls}.")
        idx = rng.choice(len(pool), size=per_class, replace=False)
        chosen.append(pool.iloc[sorted(idx)])
    cases = pd.concat(chosen, ignore_index=True)
    cases = cases.iloc[rng.permutation(len(cases))].reset_index(drop=True)
    cases.insert(0, "case_id", list(config.CASE_IDS[: len(cases)]))
    return cases


def training_version_id(
    data_sha: str, train_ids: list[str], test_ids: list[str], case_ids: list[str]
) -> str:
    payload = {
        "data_sha256": data_sha,
        "dt": config.DECISION_TREE_PARAMS,
        "lr": config.LOGISTIC_REGRESSION_PARAMS,
        "threshold": config.THRESHOLD,
        "test_size": config.TEST_SIZE,
        "seed": config.RANDOM_STATE,
        "train": train_ids,
        "test": test_ids,
        "cases": case_ids,
        "sklearn": sklearn.__version__,
    }
    blob = json.dumps(payload, sort_keys=True).encode()
    return "TV-" + hashlib.sha256(blob).hexdigest()[:12]


def _complementary_cv(pipe_method: str, X: pd.DataFrame, y: pd.Series) -> dict:
    cv = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)
    scores = cross_validate(
        build_pipeline(pipe_method), X, y, cv=cv, scoring=("precision", "recall", "f1", "accuracy")
    )
    return {
        k.removeprefix("test_"): {"mean": float(np.mean(v)), "std": float(np.std(v))}
        for k, v in scores.items()
        if k.startswith("test_")
    }


def run_training(paths: ArtifactPaths = ArtifactPaths()) -> dict:
    """Executa todo o fluxo de preparação e retorna os metadados gravados."""
    for d in (paths.processed_dir, paths.models_dir, paths.experiments_dir):
        d.mkdir(parents=True, exist_ok=True)

    data_sha = verify_raw_file(paths.raw_file)
    raw = load_raw(paths.raw_file)
    clean, report = clean_dataset(raw)
    train, test = split_dataset(clean)
    assert_disjoint(train, test)
    X_train, y_train = features_and_target(train)

    clean.to_csv(paths.clean, index=False)
    split = pd.concat(
        [
            pd.DataFrame({RECORD_ID: train[RECORD_ID], "subset": "treinamento"}),
            pd.DataFrame({RECORD_ID: test[RECORD_ID], "subset": "teste"}),
        ]
    ).sort_values(RECORD_ID)
    split.to_csv(paths.split, index=False)
    paths.cleaning_log.write_text(
        json.dumps(report.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
    )

    models_info: dict[str, dict] = {}
    for method in config.METHODS:
        pipe = build_pipeline(method)
        pipe.fit(X_train, y_train)
        classes = [int(c) for c in pipe.classes_]
        if sorted(classes) != [0, 1]:
            raise RuntimeError(f"Classes inesperadas no modelo {method}: {classes}")
        joblib.dump(pipe, paths.model(method))
        names = list(pipe.named_steps["preprocess"].get_feature_names_out())
        info = {
            "file": paths.model(method).name,
            "sha256": sha256_file(paths.model(method)),
            "classes": classes,
            "positive_class_index": classes.index(config.POSITIVE_CLASS),
            "n_transformed_features": len(names),
            "transformed_features": names,
            "complementary_cv_train_only": _complementary_cv(method, X_train, y_train),
        }
        model = pipe.named_steps["model"]
        if method == config.DECISION_TREE:
            info["hyperparameters"] = config.DECISION_TREE_PARAMS
            info["depth"] = int(model.get_depth())
            info["n_leaves"] = int(model.get_n_leaves())
        else:
            info["hyperparameters"] = config.LOGISTIC_REGRESSION_PARAMS
            info["hyperparameters_note"] = (
                "Penalização L2 especificada por l1_ratio=0.0 (scikit-learn >= 1.8 descontinuou "
                "o parâmetro penalty); equivalente a penalty='l2'."
            )
            info["n_iter"] = int(np.max(model.n_iter_))
        models_info[method] = info

    cases = select_manual_cases(test)
    if set(cases[RECORD_ID]) & set(train[RECORD_ID]):
        raise RuntimeError("Caso oficial presente no treinamento.")
    cases[["case_id", *FEATURE_NAMES]].to_csv(paths.cases, index=False)
    cases[["case_id", RECORD_ID, TARGET]].rename(columns={TARGET: "true_class"}).to_csv(
        paths.answer_key, index=False
    )

    version = training_version_id(
        data_sha, train[RECORD_ID].tolist(), test[RECORD_ID].tolist(), cases[RECORD_ID].tolist()
    )
    numeric_stats = {
        c: {
            "min": float(X_train[c].min()),
            "max": float(X_train[c].max()),
            "mean": float(X_train[c].mean()),
            "std": float(X_train[c].std()),
        }
        for c in NUMERIC_FEATURES
    }
    provenance = {}
    if config.RAW_PROVENANCE_FILE.exists() and paths.raw_file == config.RAW_FILE:
        provenance = json.loads(config.RAW_PROVENANCE_FILE.read_text(encoding="utf-8"))

    metadata = {
        "project": "CardioDecision",
        "training_version": version,
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "dataset": {
            "name": config.DATASET_NAME,
            "repository": config.DATASET_REPOSITORY,
            "page_url": config.DATASET_PAGE_URL,
            "doi": config.DATASET_DOI_URL,
            "file_url": config.DATASET_FILE_URL,
            "license": config.DATASET_LICENSE,
            "citation": config.DATASET_CITATION,
            "sha256": data_sha,
            "downloaded_at": provenance.get("downloaded_at"),
        },
        "data": {
            "n_original": report.n_original,
            "n_removed": report.n_removed,
            "n_missing_removed": report.n_missing_removed,
            "missing_removed_ids": report.missing_removed_ids,
            "missing_by_column": report.missing_by_column,
            "n_duplicates_removed": report.n_duplicates_removed,
            "n_conflicting_removed": report.n_conflicting_removed,
            "duplicate_policy": report.duplicate_policy,
            "n_final": report.n_final,
            "n_train": len(train),
            "n_test": len(test),
            "class_distribution": {
                "total": report.class_distribution,
                "train": {str(k): int(v) for k, v in y_train.value_counts().sort_index().items()},
                "test": {
                    str(k): int(v) for k, v in test[TARGET].value_counts().sort_index().items()
                },
            },
            "numeric_train_stats": numeric_stats,
        },
        "features": list(FEATURE_NAMES),
        "target": "target = 0 se num == 0; target = 1 se num em {1,2,3,4}",
        "preprocessing": preprocessing_description(),
        "split": {
            "test_size": config.TEST_SIZE,
            "stratified": True,
            "random_state": config.RANDOM_STATE,
        },
        "random_state": config.RANDOM_STATE,
        "threshold": config.THRESHOLD,
        "models": models_info,
        "cases": {
            "n_cases": len(cases),
            "per_class": config.N_CASES_PER_CLASS,
            "selection": "Pseudoaleatória (numpy default_rng, seed 42) restrita ao conjunto de "
            "teste, 6 por classe verdadeira, ordem final embaralhada. Nenhuma "
            "previsão foi utilizada na seleção.",
            "cases_file_sha256": sha256_file(paths.cases),
            "answer_key_sha256": sha256_file(paths.answer_key),
        },
        "library_versions": library_versions(),
        "complementary_evaluation_note": (
            "Métricas de validação cruzada estratificada (5 dobras) calculadas apenas no "
            "conjunto de treinamento. São distintas dos 24 experimentos manuais e não "
            "utilizam o conjunto de teste."
        ),
    }
    paths.metadata.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info("Treinamento concluído: %s", version)
    return metadata


def artifacts_exist(paths: ArtifactPaths = ArtifactPaths()) -> bool:
    required = [
        paths.metadata,
        paths.cases,
        paths.answer_key,
        *(paths.model(m) for m in config.METHODS),
    ]
    return all(p.exists() for p in required)
