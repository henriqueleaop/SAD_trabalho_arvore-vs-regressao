"""Referências do conjunto de teste, casos do treinamento e histórico de testes salvos.

Nenhuma função deste módulo chama os modelos.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from src import config
from src.database import saved_tests_df
from src.dataset import sha256_file
from src.schema import FEATURE_NAMES, FEATURES, FEATURES_BY_NAME, RECORD_ID, TARGET

HIT = "Acerto"
MISS = "Erro"


def load_cases(path: Path = config.CASES_FILE) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Caderno de casos ausente: {path}. Execute scripts/setup.py")
    df = pd.read_csv(path, dtype={"case_id": str})
    missing = [c for c in ("case_id", *FEATURE_NAMES) if c not in df.columns]
    if missing:
        raise ValueError(f"Colunas ausentes em {path.name}: {missing}")
    if "target" in df.columns or "true_class" in df.columns or "num" in df.columns:
        raise ValueError("O caderno de casos não pode conter rótulos.")
    return df


def load_answer_key(path: Path = config.ANSWER_KEY_FILE) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Gabarito ausente: {path}")
    return pd.read_csv(path, dtype={"case_id": str, RECORD_ID: str})


def official_record_map(answer_key: pd.DataFrame) -> dict[str, str]:
    """Mapeia `case_id` (C01–C12) -> `record_id` (CLE-NNN), sem expor a classe verdadeira."""
    return dict(zip(answer_key["case_id"], answer_key[RECORD_ID], strict=True))


def test_record_values(record_id: str, test_df: pd.DataFrame) -> dict[str, float | int]:
    """Extrai apenas os 13 atributos de entrada de um registro do conjunto de teste.

    Nunca retorna o rótulo verdadeiro (`target`).
    """
    row = test_df.loc[test_df[RECORD_ID] == record_id]
    if len(row) != 1:
        raise KeyError(f"Registro {record_id} não encontrado no conjunto de teste.")
    r = row.iloc[0]
    out: dict[str, float | int] = {}
    for name in FEATURE_NAMES:
        feat = FEATURES_BY_NAME[name]
        out[name] = round(float(r[name]), feat.decimals) if feat.is_numeric else int(r[name])
    return out


def true_class_of_record(record_id: str, test_df: pd.DataFrame) -> int:
    """Classe verdadeira de um registro do conjunto de teste (uso interno, no salvamento)."""
    row = test_df.loc[test_df[RECORD_ID] == record_id, TARGET]
    if len(row) != 1:
        raise KeyError(f"Registro {record_id} não encontrado no conjunto de teste.")
    return int(row.iloc[0])


def compare_transcription(expected: Mapping[str, Any], typed: Mapping[str, Any]) -> list[str]:
    """Retorna os atributos digitados que divergem da referência (comparação decimal tolerante)."""
    mismatched: list[str] = []
    for name in FEATURE_NAMES:
        feat = FEATURES_BY_NAME[name]
        a, b = expected.get(name), typed.get(name)
        if a is None or b is None:
            mismatched.append(name)
            continue
        try:
            fa, fb = float(a), float(b)
        except (TypeError, ValueError):
            mismatched.append(name)
            continue
        tol = 0.5 * 10 ** (-feat.decimals) if feat.is_numeric else 1e-9
        if not math.isclose(fa, fb, abs_tol=tol / 10):
            mismatched.append(name)
    return mismatched


def validate_case_artifacts(
    cases: pd.DataFrame,
    answer_key: pd.DataFrame,
    split: pd.DataFrame | None = None,
    metadata: dict | None = None,
    cases_path: Path | None = None,
    key_path: Path | None = None,
) -> list[str]:
    """Verificações estruturais (sem previsões). Retorna lista de problemas."""
    problems: list[str] = []
    if len(cases) != config.N_CASES:
        problems.append(f"Esperados {config.N_CASES} casos; encontrados {len(cases)}.")
    if cases["case_id"].duplicated().any():
        problems.append("Identificadores de caso duplicados.")
    if sorted(cases["case_id"]) != sorted(config.CASE_IDS):
        problems.append("Identificadores devem ser C01 a C12.")
    if cases[list(FEATURE_NAMES)].duplicated().any():
        problems.append("Casos com atributos duplicados.")
    if set(cases["case_id"]) != set(answer_key["case_id"]):
        problems.append("Caderno e gabarito com casos diferentes.")
    counts = answer_key["true_class"].value_counts().to_dict()
    if counts.get(0, 0) != config.N_CASES_PER_CLASS or counts.get(1, 0) != config.N_CASES_PER_CLASS:
        problems.append(f"Distribuição do gabarito inválida: {counts}.")
    if answer_key[RECORD_ID].duplicated().any():
        problems.append("Registros originais repetidos no gabarito.")
    if split is not None:
        subset = split.set_index(RECORD_ID)["subset"]
        for rid in answer_key[RECORD_ID]:
            if subset.get(rid) != "teste":
                problems.append(f"Registro {rid} não pertence ao conjunto de teste.")
    if metadata is not None:
        if cases_path and sha256_file(cases_path) != metadata["cases"]["cases_file_sha256"]:
            problems.append("Caderno de casos não corresponde à versão do treinamento.")
        if key_path and sha256_file(key_path) != metadata["cases"]["answer_key_sha256"]:
            problems.append("Gabarito não corresponde à versão do treinamento.")
    return problems


def saved_tests(answer_key: pd.DataFrame, db_path: Path | None = None) -> pd.DataFrame:
    """Testes salvos; nos registros antigos, o caso (C01–C12) é convertido em CLE-NNN."""
    df = saved_tests_df(db_path)
    from_case = df["case_id"].map(official_record_map(answer_key))
    df["record_id"] = df["record_id"].where(df["record_id"].notna(), from_case)
    return df


def saved_records(tests: pd.DataFrame, method: str, training_version: str) -> set[str]:
    """Registros de referência que já têm teste salvo com o método (nesta versão do modelo)."""
    mask = (tests["method"] == method) & (tests["training_version"] == training_version)
    return set(tests.loc[mask, "record_id"].dropna())


def outcome(predicted_class: int, true_class: Any) -> str:
    """Acerto ou erro; vazio quando a classe verdadeira não é conhecida."""
    if pd.isna(true_class):
        return ""
    return HIT if int(predicted_class) == int(true_class) else MISS


def format_datetime(iso: str) -> str:
    return datetime.fromisoformat(iso).strftime("%d/%m/%Y %H:%M:%S")


def saved_tests_export(tests: pd.DataFrame) -> pd.DataFrame:
    """Uma linha por teste salvo, com os 13 atributos utilizados."""
    inputs = [json.loads(s) for s in tests["inputs_json"]]
    data: dict[str, list] = {
        "ID": list(tests["id"]),
        "Data e hora": [format_datetime(v) for v in tests["created_at"]],
        "Registro": ["" if pd.isna(v) else v for v in tests["record_id"]],
        "Método": [config.METHODS[m] for m in tests["method"]],
        "Classe prevista": [config.CLASS_SHORT[int(v)] for v in tests["predicted_class"]],
        "Probabilidade (classe positiva)": list(tests["probability"]),
        "Classe real": [
            "" if pd.isna(v) else config.CLASS_SHORT[int(v)] for v in tests["true_class"]
        ],
        "Resultado": [
            outcome(p, t)
            for p, t in zip(tests["predicted_class"], tests["true_class"], strict=True)
        ],
        "Versão do modelo": list(tests["training_version"]),
    }
    for feat in FEATURES:
        header = f"{feat.label} ({feat.unit})" if feat.unit else feat.label
        values = [row.get(feat.name) for row in inputs]
        if feat.is_numeric and feat.decimals == 0:
            data[header] = [None if v is None else int(v) for v in values]
        elif feat.is_numeric:
            data[header] = values
        else:
            data[header] = ["" if v is None else feat.format_value(v) for v in values]
    return pd.DataFrame(data)
