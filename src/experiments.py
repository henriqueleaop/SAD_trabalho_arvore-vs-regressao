"""Casos oficiais, gabarito, validação estrutural e de transcrição, acompanhamento.

Nenhuma função deste módulo chama o modelo sobre os casos oficiais.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd

from src import config
from src.dataset import sha256_file
from src.schema import FEATURE_NAMES, FEATURES_BY_NAME, RECORD_ID

PENDING = "Pendente"
DONE = "Registrado"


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


def true_class_for(case_id: str, answer_key: pd.DataFrame) -> int:
    row = answer_key.loc[answer_key["case_id"] == case_id, "true_class"]
    if len(row) != 1:
        raise KeyError(f"Caso {case_id} ausente ou duplicado no gabarito.")
    return int(row.iloc[0])


def case_values(case_id: str, cases: pd.DataFrame) -> dict[str, float | int]:
    row = cases.loc[cases["case_id"] == case_id]
    if len(row) != 1:
        raise KeyError(f"Caso {case_id} não encontrado.")
    r = row.iloc[0]
    out: dict[str, float | int] = {}
    for name in FEATURE_NAMES:
        feat = FEATURES_BY_NAME[name]
        out[name] = round(float(r[name]), feat.decimals) if feat.is_numeric else int(r[name])
    return out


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


def compare_transcription(expected: Mapping[str, Any], typed: Mapping[str, Any]) -> list[str]:
    """Retorna os atributos digitados que divergem do caderno (comparação decimal tolerante)."""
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


def tracking_table(records: pd.DataFrame) -> pd.DataFrame:
    """Tabela Caso × Método com status Pendente/Registrado."""
    rows = []
    for case_id in config.CASE_IDS:
        row = {"Caso": case_id}
        for method, label in config.METHODS.items():
            has = (not records.empty) and bool(
                ((records["case_id"] == case_id) & (records["method"] == method)).any()
            )
            row[label] = DONE if has else PENDING
        rows.append(row)
    return pd.DataFrame(rows)


def comparison_by_case(records: pd.DataFrame) -> pd.DataFrame:
    """Caso | Classe real | Previsão/probabilidade de cada método (apenas registros ativos)."""
    rows = []
    for case_id in config.CASE_IDS:
        sub = records[records["case_id"] == case_id] if not records.empty else records
        if sub.empty:
            continue
        row: dict[str, Any] = {
            "Caso": case_id,
            "Classe real": config.CLASS_SHORT[int(sub["true_class"].iloc[0])],
        }
        for method, label in config.METHODS.items():
            r = sub[sub["method"] == method]
            if r.empty:
                row[f"Previsão — {label}"] = PENDING
                row[f"Probabilidade — {label}"] = None
                row[f"Acerto — {label}"] = None
            else:
                rr = r.iloc[0]
                row[f"Previsão — {label}"] = config.CLASS_SHORT[int(rr["predicted_class"])]
                row[f"Probabilidade — {label}"] = float(rr["probability"])
                row[f"Acerto — {label}"] = (
                    "Sim" if int(rr["predicted_class"]) == int(rr["true_class"]) else "Não"
                )
        rows.append(row)
    return pd.DataFrame(rows)


def history_table(records: pd.DataFrame) -> pd.DataFrame:
    if records.empty:
        return pd.DataFrame(
            columns=[
                "ID",
                "Data e hora",
                "Caso",
                "Método",
                "Classe prevista",
                "Probabilidade (classe positiva)",
                "Classe real",
                "Resultado",
                "Estado",
                "Versão do treinamento",
            ]
        )
    df = pd.DataFrame(
        {
            "ID": records["id"],
            "Data e hora": records["created_at"],
            "Caso": records["case_id"],
            "Método": records["method"].map(config.METHODS),
            "Classe prevista": records["predicted_class"].map(config.CLASS_SHORT),
            "Probabilidade (classe positiva)": records["probability"],
            "Classe real": records["true_class"].map(config.CLASS_SHORT),
            "Resultado": [
                ("Correto" if p == t else "Incorreto")
                for p, t in zip(records["predicted_class"], records["true_class"], strict=False)
            ],
            "Estado": records["status"].map({"active": "Ativo", "superseded": "Substituído"}),
            "Versão do treinamento": records["training_version"],
        }
    )
    if "correction_reason" in records:
        df["Motivo da correção"] = records["correction_reason"].fillna("")
    if "inputs_json" in records:
        df["Entradas"] = records["inputs_json"].map(lambda s: json.dumps(json.loads(s)))
    return df
