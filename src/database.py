"""Persistência SQLite dos experimentos oficiais e das classificações livres.

Regras garantidas pelo próprio banco (não apenas pela interface):
- no máximo um registro ATIVO por (caso, método, versão do treinamento);
- previsão, probabilidade, entradas e classe verdadeira são imutáveis (trigger);
- registros não podem ser excluídos (trigger); correções criam um novo registro e
  marcam o anterior como 'superseded', preservando o histórico.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pandas as pd

from src import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS official_runs (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    case_id           TEXT    NOT NULL CHECK (length(case_id) = 3 AND case_id LIKE 'C%'),
    method            TEXT    NOT NULL CHECK (method IN ('decision_tree', 'logistic_regression')),
    training_version  TEXT    NOT NULL,
    inputs_json       TEXT    NOT NULL,
    predicted_class   INTEGER NOT NULL CHECK (predicted_class IN (0, 1)),
    probability       REAL    NOT NULL CHECK (probability >= 0.0 AND probability <= 1.0),
    true_class        INTEGER NOT NULL CHECK (true_class IN (0, 1)),
    threshold         REAL    NOT NULL CHECK (threshold > 0.0 AND threshold < 1.0),
    created_at        TEXT    NOT NULL,
    status            TEXT    NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'superseded')),
    superseded_by     INTEGER REFERENCES official_runs(id),
    superseded_at     TEXT,
    correction_reason TEXT
);
CREATE UNIQUE INDEX IF NOT EXISTS ux_official_active
    ON official_runs(case_id, method, training_version) WHERE status = 'active';

CREATE TRIGGER IF NOT EXISTS trg_official_immutable
BEFORE UPDATE OF case_id, method, training_version, inputs_json, predicted_class,
                 probability, true_class, threshold, created_at ON official_runs
BEGIN
    SELECT RAISE(ABORT, 'Registros oficiais são imutáveis.');
END;

CREATE TRIGGER IF NOT EXISTS trg_official_no_reactivate
BEFORE UPDATE OF status ON official_runs
WHEN OLD.status = 'superseded'
BEGIN
    SELECT RAISE(ABORT, 'Registros substituídos não podem ser reativados.');
END;

CREATE TRIGGER IF NOT EXISTS trg_official_no_delete
BEFORE DELETE ON official_runs
BEGIN
    SELECT RAISE(ABORT, 'Registros oficiais não podem ser excluídos.');
END;

CREATE TABLE IF NOT EXISTS free_runs (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    method           TEXT    NOT NULL CHECK (method IN ('decision_tree', 'logistic_regression')),
    training_version TEXT    NOT NULL,
    inputs_json      TEXT    NOT NULL,
    predicted_class  INTEGER NOT NULL CHECK (predicted_class IN (0, 1)),
    probability      REAL    NOT NULL CHECK (probability >= 0.0 AND probability <= 1.0),
    threshold        REAL    NOT NULL,
    created_at       TEXT    NOT NULL
);
"""


class DuplicateOfficialRunError(RuntimeError):
    """Já existe registro ativo para o caso/método/versão."""


@dataclass(frozen=True)
class OfficialRun:
    case_id: str
    method: str
    training_version: str
    inputs: dict
    predicted_class: int
    probability: float
    true_class: int
    threshold: float


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def connect(db_path: Path | None = None) -> sqlite3.Connection:
    db_path = Path(db_path) if db_path is not None else config.DB_FILE
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(SCHEMA)
    return conn


def init_db(db_path: Path | None = None) -> None:
    with closing(connect(db_path)):
        pass


def _validate_run(run: OfficialRun) -> None:
    if run.case_id not in config.CASE_IDS:
        raise ValueError(f"Caso inválido: {run.case_id}")
    if run.method not in config.METHODS:
        raise ValueError(f"Método inválido: {run.method}")


def insert_official(run: OfficialRun, db_path: Path | None = None) -> int:
    _validate_run(run)
    with closing(connect(db_path)) as conn:
        try:
            with conn:
                cur = conn.execute(
                    "INSERT INTO official_runs (case_id, method, training_version, inputs_json, "
                    "predicted_class, probability, true_class, threshold, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        run.case_id,
                        run.method,
                        run.training_version,
                        json.dumps(run.inputs, sort_keys=True),
                        int(run.predicted_class),
                        float(run.probability),
                        int(run.true_class),
                        float(run.threshold),
                        _now(),
                    ),
                )
        except sqlite3.IntegrityError as exc:
            if "UNIQUE" in str(exc):
                raise DuplicateOfficialRunError(
                    f"Já existe registro ativo para {run.case_id} / {config.METHODS[run.method]}."
                ) from exc
            raise
        return int(cur.lastrowid)


def replace_official(run: OfficialRun, reason: str, db_path: Path | None = None) -> int:
    """Substitui o registro ativo (confirmado pelo usuário), preservando o anterior."""
    _validate_run(run)
    if not reason or not reason.strip():
        raise ValueError("Informe o motivo da correção.")
    with closing(connect(db_path)) as conn:
        with conn:  # transação única
            old = conn.execute(
                "SELECT id FROM official_runs WHERE case_id=? AND method=? AND "
                "training_version=? AND status='active'",
                (run.case_id, run.method, run.training_version),
            ).fetchone()
            if old is None:
                raise LookupError("Não há registro ativo para substituir.")
            now = _now()
            conn.execute(
                "UPDATE official_runs SET status='superseded', superseded_at=?, "
                "correction_reason=? WHERE id=?",
                (now, reason.strip(), old["id"]),
            )
            cur = conn.execute(
                "INSERT INTO official_runs (case_id, method, training_version, inputs_json, "
                "predicted_class, probability, true_class, threshold, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    run.case_id,
                    run.method,
                    run.training_version,
                    json.dumps(run.inputs, sort_keys=True),
                    int(run.predicted_class),
                    float(run.probability),
                    int(run.true_class),
                    float(run.threshold),
                    now,
                ),
            )
            new_id = int(cur.lastrowid)
            conn.execute("UPDATE official_runs SET superseded_by=? WHERE id=?", (new_id, old["id"]))
        return new_id


def get_active(
    case_id: str, method: str, training_version: str, db_path: Path | None = None
) -> dict | None:
    with closing(connect(db_path)) as conn:
        row = conn.execute(
            "SELECT * FROM official_runs WHERE case_id=? AND method=? AND training_version=? "
            "AND status='active'",
            (case_id, method, training_version),
        ).fetchone()
    return dict(row) if row else None


def official_runs_df(
    training_version: str | None = None,
    include_superseded: bool = False,
    db_path: Path | None = None,
) -> pd.DataFrame:
    query = "SELECT * FROM official_runs WHERE 1=1"
    params: list = []
    if training_version is not None:
        query += " AND training_version = ?"
        params.append(training_version)
    if not include_superseded:
        query += " AND status = 'active'"
    query += " ORDER BY case_id, method, id"
    with closing(connect(db_path)) as conn:
        rows = [dict(r) for r in conn.execute(query, params).fetchall()]
    columns = [
        "id",
        "case_id",
        "method",
        "training_version",
        "inputs_json",
        "predicted_class",
        "probability",
        "true_class",
        "threshold",
        "created_at",
        "status",
        "superseded_by",
        "superseded_at",
        "correction_reason",
    ]
    return pd.DataFrame(rows, columns=columns)


def training_versions_in_db(db_path: Path | None = None) -> list[str]:
    with closing(connect(db_path)) as conn:
        return [
            r[0]
            for r in conn.execute("SELECT DISTINCT training_version FROM official_runs ORDER BY 1")
        ]


def insert_free(
    method: str,
    training_version: str,
    inputs: dict,
    predicted_class: int,
    probability: float,
    threshold: float,
    db_path: Path | None = None,
) -> int:
    with closing(connect(db_path)) as conn, conn:
        cur = conn.execute(
            "INSERT INTO free_runs (method, training_version, inputs_json, predicted_class, "
            "probability, threshold, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                method,
                training_version,
                json.dumps(inputs, sort_keys=True),
                int(predicted_class),
                float(probability),
                float(threshold),
                _now(),
            ),
        )
        return int(cur.lastrowid)


def count_free(db_path: Path | None = None) -> int:
    with closing(connect(db_path)) as conn:
        return int(conn.execute("SELECT COUNT(*) FROM free_runs").fetchone()[0])


def iter_official_counts(
    training_version: str, db_path: Path | None = None
) -> Iterator[tuple[str, int]]:
    with closing(connect(db_path)) as conn:
        for row in conn.execute(
            "SELECT method, COUNT(*) FROM official_runs WHERE training_version=? AND "
            "status='active' GROUP BY method",
            (training_version,),
        ):
            yield row[0], int(row[1])
