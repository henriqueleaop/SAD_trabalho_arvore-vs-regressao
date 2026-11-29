"""Download, verificação de integridade, carregamento, limpeza e divisão da base Cleveland."""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import shutil
import tempfile
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src import config
from src.schema import (
    CATEGORICAL_FEATURES,
    COLUMNS,
    FEATURE_NAMES,
    FEATURES_BY_NAME,
    NUMERIC_FEATURES,
    RECORD_ID,
    TARGET,
    TARGET_ORIGINAL,
)

log = logging.getLogger(__name__)

MANUAL_DOWNLOAD_HELP = (
    "Não foi possível baixar a base oficial. Obtenha o arquivo manualmente:\n"
    f"  1. Acesse {config.DATASET_PAGE_URL}\n"
    f"  2. Baixe 'processed.cleveland.data' (link direto: {config.DATASET_FILE_URL})\n"
    f"  3. Salve-o em {config.RAW_FILE}\n"
    "  4. Execute novamente: python scripts/setup.py"
)


class DatasetError(RuntimeError):
    """Problema de obtenção ou integridade da base."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_dataset(
    dest: Path = config.RAW_FILE, url: str = config.DATASET_FILE_URL, timeout: float = 30.0
) -> dict:
    """Baixa o arquivo oficial, verifica o hash e grava os metadados de procedência."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:  # noqa: S310 (URL fixa oficial)
            with tempfile.NamedTemporaryFile(delete=False, dir=dest.parent) as tmp:
                shutil.copyfileobj(resp, tmp)
                tmp_path = Path(tmp.name)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise DatasetError(f"{MANUAL_DOWNLOAD_HELP}\nDetalhe: {exc}") from exc
    digest = sha256_file(tmp_path)
    if digest != config.EXPECTED_RAW_SHA256:
        tmp_path.unlink(missing_ok=True)
        raise DatasetError(
            "O arquivo baixado não corresponde ao hash SHA-256 esperado "
            f"(obtido {digest}). A base não foi substituída. Verifique a fonte oficial."
        )
    tmp_path.replace(dest)
    provenance = {
        "source_url": url,
        "dataset_page": config.DATASET_PAGE_URL,
        "doi": config.DATASET_DOI_URL,
        "license": config.DATASET_LICENSE,
        "downloaded_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "sha256": digest,
        "n_records": count_records(dest),
    }
    config.RAW_PROVENANCE_FILE.write_text(
        json.dumps(provenance, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return provenance


def verify_raw_file(path: Path = config.RAW_FILE) -> str:
    """Confere a existência e o hash do arquivo original. Retorna o SHA-256."""
    if not path.exists():
        raise DatasetError(f"Arquivo da base ausente: {path}\n{MANUAL_DOWNLOAD_HELP}")
    digest = sha256_file(path)
    if digest != config.EXPECTED_RAW_SHA256:
        raise DatasetError(
            f"Hash SHA-256 divergente para {path}: {digest} (esperado "
            f"{config.EXPECTED_RAW_SHA256}). Obtenha novamente o arquivo na fonte oficial."
        )
    return digest


def count_records(path: Path) -> int:
    with path.open(encoding="ascii") as fh:
        return sum(1 for line in fh if line.strip())


def load_raw(path: Path = config.RAW_FILE) -> pd.DataFrame:
    """Lê o arquivo sem cabeçalho, valida a quantidade de colunas e cria IDs estáveis.

    O identificador `CLE-NNN` corresponde ao número da linha no arquivo original.
    """
    rows: list[list[str]] = []
    with path.open(encoding="ascii", newline="") as fh:
        for lineno, row in enumerate(csv.reader(fh), start=1):
            if not row or all(not c.strip() for c in row):
                continue
            if len(row) != len(COLUMNS):
                raise DatasetError(
                    f"Linha {lineno}: {len(row)} colunas encontradas, {len(COLUMNS)} esperadas."
                )
            rows.append([c.strip() for c in row])
    df = pd.DataFrame(rows, columns=list(COLUMNS))
    df = df.replace("?", pd.NA)
    for col in COLUMNS:
        try:
            df[col] = pd.to_numeric(df[col], errors="raise").astype("float64")
        except (ValueError, TypeError) as exc:
            raise DatasetError(f"Coluna '{col}' contém valores não numéricos: {exc}") from exc
    df.insert(0, RECORD_ID, [f"CLE-{i:03d}" for i in range(1, len(df) + 1)])
    return df


@dataclass
class CleaningReport:
    n_original: int
    n_missing_removed: int
    missing_removed_ids: list[str]
    missing_by_column: dict[str, int]
    n_duplicates_removed: int
    duplicate_removed_ids: list[str]
    n_conflicting_removed: int
    conflicting_removed_ids: list[str]
    n_final: int
    class_distribution: dict[str, int]
    duplicate_policy: str = (
        "Registros com os 13 atributos idênticos e mesmo rótulo: mantém-se o primeiro (menor "
        "ID), removendo as cópias. Registros idênticos com rótulos conflitantes: todas as "
        "cópias são removidas, sem escolha arbitrária de rótulo."
    )
    notes: list[str] = field(default_factory=list)

    @property
    def n_removed(self) -> int:
        return self.n_original - self.n_final

    def to_dict(self) -> dict:
        data = asdict(self)
        data["n_removed"] = self.n_removed
        return data


def validate_values(df: pd.DataFrame) -> None:
    """Valida categorias e tipos dos registros completos; lança DatasetError se inválidos."""
    problems: list[str] = []
    for col in CATEGORICAL_FEATURES:
        valid = set(FEATURES_BY_NAME[col].categories)
        observed = df[col].dropna()
        bad = observed[~observed.isin(valid)]
        if not bad.empty:
            problems.append(f"{col}: categorias inválidas {sorted(bad.unique())}")
    for col in NUMERIC_FEATURES:
        observed = df[col].dropna()
        if (observed < 0).any():
            problems.append(f"{col}: valores negativos")
    bad_target = df[TARGET_ORIGINAL].dropna()
    if not bad_target.isin([0, 1, 2, 3, 4]).all():
        problems.append("num: valores fora de 0..4")
    if problems:
        raise DatasetError("Validação da base falhou: " + "; ".join(problems))


def clean_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, CleaningReport]:
    """Remove incompletos, trata duplicidades e cria o alvo binário."""
    validate_values(df)
    n_original = len(df)
    missing_mask = df[list(COLUMNS)].isna().any(axis=1)
    missing_by_column = {c: int(df[c].isna().sum()) for c in COLUMNS if df[c].isna().any()}
    missing_ids = df.loc[missing_mask, RECORD_ID].tolist()
    work = df.loc[~missing_mask].copy()

    for col in CATEGORICAL_FEATURES:
        work[col] = work[col].astype("int64")
    work[TARGET_ORIGINAL] = work[TARGET_ORIGINAL].astype("int64")
    work[TARGET] = (work[TARGET_ORIGINAL] > 0).astype("int64")

    key = list(FEATURE_NAMES)
    groups = work.groupby(key, dropna=False, sort=False)
    conflicting_ids: list[str] = []
    duplicate_ids: list[str] = []
    for _, grp in groups:
        if len(grp) < 2:
            continue
        if grp[TARGET].nunique() > 1:
            conflicting_ids.extend(grp[RECORD_ID].tolist())
        else:
            duplicate_ids.extend(sorted(grp[RECORD_ID].tolist())[1:])
    work = work[~work[RECORD_ID].isin(conflicting_ids + duplicate_ids)].reset_index(drop=True)

    report = CleaningReport(
        n_original=n_original,
        n_missing_removed=len(missing_ids),
        missing_removed_ids=missing_ids,
        missing_by_column=missing_by_column,
        n_duplicates_removed=len(duplicate_ids),
        duplicate_removed_ids=duplicate_ids,
        n_conflicting_removed=len(conflicting_ids),
        conflicting_removed_ids=conflicting_ids,
        n_final=len(work),
        class_distribution={
            str(k): int(v) for k, v in work[TARGET].value_counts().sort_index().items()
        },
    )
    if not duplicate_ids and not conflicting_ids:
        report.notes.append("Nenhuma duplicidade de atributos de entrada foi encontrada.")
    return work, report


def split_dataset(
    df: pd.DataFrame, test_size: float = config.TEST_SIZE, random_state: int = config.RANDOM_STATE
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Divisão estratificada 80/20. Após a deduplicação não há registros idênticos entre conjuntos."""
    train, test = train_test_split(
        df, test_size=test_size, stratify=df[TARGET], random_state=random_state
    )
    train = train.sort_values(RECORD_ID).reset_index(drop=True)
    test = test.sort_values(RECORD_ID).reset_index(drop=True)
    assert_disjoint(train, test)
    return train, test


def assert_disjoint(train: pd.DataFrame, test: pd.DataFrame) -> None:
    if set(train[RECORD_ID]) & set(test[RECORD_ID]):
        raise DatasetError("Interseção de identificadores entre treinamento e teste.")
    key = list(FEATURE_NAMES)
    merged = train[key].merge(test[key], on=key, how="inner")
    if not merged.empty:
        raise DatasetError("Registros com atributos idênticos em treinamento e teste.")


def features_and_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separa X (13 atributos originais, sem ID nem alvo) e y (alvo binário)."""
    return df[list(FEATURE_NAMES)].copy(), df[TARGET].copy()


def load_test_dataset(
    clean_path: Path = config.CLEAN_FILE,
    split_path: Path = config.SPLIT_FILE,
) -> pd.DataFrame:
    """Carrega exatamente o conjunto de teste persistido no treinamento (sem redividir).

    Retorna DataFrame ordenado por `record_id` contendo `record_id`, os 13 atributos de
    `FEATURE_NAMES` e `target`.
    """
    if not clean_path.exists():
        raise FileNotFoundError(f"Base limpa ausente: {clean_path}. Execute scripts/setup.py")
    if not split_path.exists():
        raise FileNotFoundError(
            f"Arquivo de divisão treino/teste ausente: {split_path}. Execute scripts/setup.py"
        )
    clean = pd.read_csv(clean_path, dtype={RECORD_ID: str})
    split = pd.read_csv(split_path, dtype={RECORD_ID: str, "subset": str})
    test_ids = set(split.loc[split["subset"] == "teste", RECORD_ID])
    train_ids = set(split.loc[split["subset"] == "treinamento", RECORD_ID])
    if test_ids & train_ids:
        raise DatasetError("Interseção de identificadores entre treinamento e teste.")
    test_df = (
        clean.loc[clean[RECORD_ID].isin(test_ids), [RECORD_ID, *FEATURE_NAMES, TARGET]]
        .sort_values(RECORD_ID)
        .reset_index(drop=True)
    )
    if len(test_df) != len(test_ids):
        raise DatasetError(
            f"Divisão inconsistente: {len(test_ids)} IDs de teste no split, "
            f"mas {len(test_df)} encontrados na base limpa."
        )
    return test_df
