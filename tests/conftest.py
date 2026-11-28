"""Fixtures dos testes TÉCNICOS de software.

Estes testes não são os 24 experimentos acadêmicos: usam dados sintéticos, bancos SQLite
temporários e diretórios temporários. Um guarda de sessão garante que o banco oficial
não seja alterado.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402
from src.demo import DEMO_CASE, DEMO_CASE_2  # noqa: E402
from src.training import ArtifactPaths, run_training  # noqa: E402

OFFICIAL_DB = config.DB_FILE


def _digest(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


@pytest.fixture(scope="session", autouse=True)
def official_db_guard():
    before = _digest(OFFICIAL_DB)
    yield
    assert _digest(OFFICIAL_DB) == before, "Os testes alteraram o banco oficial de experimentos!"


@pytest.fixture(autouse=True)
def isolated_db(tmp_path, monkeypatch) -> Path:
    """Redireciona o banco padrão para um arquivo temporário em todos os testes."""
    db = tmp_path / "teste.sqlite3"
    monkeypatch.setattr(config, "DB_FILE", db)
    return db


@pytest.fixture(scope="session")
def trained(tmp_path_factory) -> tuple[dict, ArtifactPaths]:
    """Treinamento completo em diretórios temporários (não toca nos artefatos oficiais)."""
    base = tmp_path_factory.mktemp("treino")
    paths = ArtifactPaths(
        raw_file=config.RAW_FILE,
        processed_dir=base / "processed",
        models_dir=base / "models",
        experiments_dir=base / "experiments",
    )
    metadata = run_training(paths)
    return metadata, paths


@pytest.fixture(scope="session")
def models(trained) -> dict:
    from src.prediction import load_model

    metadata, paths = trained
    return {m: load_model(m, metadata, paths.models_dir) for m in config.METHODS}


@pytest.fixture
def synthetic_case() -> dict:
    return dict(DEMO_CASE)


@pytest.fixture
def synthetic_case_2() -> dict:
    return dict(DEMO_CASE_2)


def make_records(rows: list[tuple[str, str, int, int]]) -> pd.DataFrame:
    """rows: (case_id, method, true_class, predicted_class) — registros SINTÉTICOS."""
    return pd.DataFrame(rows, columns=["case_id", "method", "true_class", "predicted_class"])
