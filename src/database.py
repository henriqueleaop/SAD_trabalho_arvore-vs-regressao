"""Persistência SQLite dos testes salvos pelo usuário.

Os testes novos são gravados em `free_runs`. A tabela `official_runs` guarda os registros
anteriores à unificação do fluxo e não recebe novas inserções. Ambas são lidas como um único
histórico: o identificador dos registros de `free_runs` é deslocado pela sequência (fixa) de
`official_runs`, o que mantém os IDs únicos e estáveis sem reescrever dados existentes.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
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

CREATE TABLE IF NOT EXISTS free_runs (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    method           TEXT    NOT NULL CHECK (method IN ('decision_tree', 'logistic_regression')),
    training_version TEXT    NOT NULL,
    inputs_json      TEXT    NOT NULL,
    predicted_class  INTEGER NOT NULL CHECK (predicted_class IN (0, 1)),
    probability      REAL    NOT NULL CHECK (probability >= 0.0 AND probability <= 1.0),
    threshold        REAL    NOT NULL,
    created_at       TEXT    NOT NULL,
    record_id        TEXT,
    true_class       INTEGER CHECK (true_class IN (0, 1))
);
"""

# Colunas acrescentadas a bancos anteriores (migração aditiva).
NEW_COLUMNS: dict[str, str] = {
    "record_id": "TEXT",
    "true_class": "INTEGER CHECK (true_class IN (0, 1))",
}
OFFSET_SQL = "COALESCE((SELECT seq FROM sqlite_sequence WHERE name = 'official_runs'), 0)"

SAVED_COLUMNS: tuple[str, ...] = (
    "id",
    "created_at",
    "case_id",
    "record_id",
    "method",
    "training_version",
    "inputs_json",
    "predicted_class",
    "probability",
    "true_class",
)


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _backup(conn: sqlite3.Connection, db_path: Path) -> None:
    config.BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    dest_path = config.BACKUP_DIR / f"{db_path.stem}_{stamp}{db_path.suffix}"
    with closing(sqlite3.connect(dest_path)) as dest:
        conn.backup(dest)


def _migrate(conn: sqlite3.Connection, db_path: Path) -> None:
    """Acrescenta as colunas de vínculo e permite a exclusão; nenhum registro é alterado."""
    existing = {r["name"] for r in conn.execute("PRAGMA table_info(free_runs)")}
    missing = [c for c in NEW_COLUMNS if c not in existing]
    has_trigger = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'trigger' AND name = 'trg_official_no_delete'"
    ).fetchone()
    if not missing and not has_trigger:
        return
    _backup(conn, db_path)
    with conn:
        conn.execute("BEGIN IMMEDIATE")
        for column in missing:
            conn.execute(f"ALTER TABLE free_runs ADD COLUMN {column} {NEW_COLUMNS[column]}")
        conn.execute("DROP TRIGGER IF EXISTS trg_official_no_delete")


def connect(db_path: Path | None = None) -> sqlite3.Connection:
    db_path = Path(db_path) if db_path is not None else config.DB_FILE
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(SCHEMA)
    _migrate(conn, db_path)
    return conn


def init_db(db_path: Path | None = None) -> None:
    with closing(connect(db_path)):
        pass


def save_test(
    method: str,
    training_version: str,
    inputs: dict,
    predicted_class: int,
    probability: float,
    threshold: float,
    record_id: str | None = None,
    true_class: int | None = None,
    db_path: Path | None = None,
) -> int:
    """Grava um teste e retorna seu identificador no histórico."""
    if method not in config.METHODS:
        raise ValueError(f"Método inválido: {method}")
    if (record_id is None) != (true_class is None):
        raise ValueError("Registro de referência e classe verdadeira devem ser informados juntos.")
    with closing(connect(db_path)) as conn, conn:
        cur = conn.execute(
            "INSERT INTO free_runs (method, training_version, inputs_json, predicted_class, "
            "probability, threshold, created_at, record_id, true_class) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                method,
                training_version,
                json.dumps(inputs, sort_keys=True),
                int(predicted_class),
                float(probability),
                float(threshold),
                _now(),
                record_id,
                None if true_class is None else int(true_class),
            ),
        )
        offset = conn.execute(f"SELECT {OFFSET_SQL}").fetchone()[0]
        return int(cur.lastrowid) + int(offset)


def saved_tests_df(db_path: Path | None = None) -> pd.DataFrame:
    """Histórico único de testes salvos, do mais recente para o mais antigo."""
    common = "method, training_version, inputs_json, predicted_class, probability, true_class"
    query = (
        f"SELECT id, created_at, case_id, NULL AS record_id, {common} FROM official_runs "
        f"UNION ALL SELECT id + {OFFSET_SQL}, created_at, NULL, record_id, {common} "
        "FROM free_runs ORDER BY created_at DESC, id DESC"
    )
    with closing(connect(db_path)) as conn:
        rows = [dict(r) for r in conn.execute(query)]
    df = pd.DataFrame(rows, columns=list(SAVED_COLUMNS))
    df["true_class"] = df["true_class"].astype("Int64")
    return df


def set_true_class(test_id: int, true_class: int | None, db_path: Path | None = None) -> bool:
    """Informa (ou limpa) a classe real de um teste personalizado.

    Testes com registro de referência não são alterados: a classe deles vem da base.
    """
    with closing(connect(db_path)) as conn, conn:
        offset = int(conn.execute(f"SELECT {OFFSET_SQL}").fetchone()[0])
        cur = conn.execute(
            "UPDATE free_runs SET true_class = ? WHERE id = ? AND record_id IS NULL",
            (true_class, test_id - offset),
        )
        return cur.rowcount == 1


def delete_test(test_id: int, db_path: Path | None = None) -> bool:
    """Exclui somente o teste indicado. Retorna False se ele não existir."""
    with closing(connect(db_path)) as conn, conn:
        offset = int(conn.execute(f"SELECT {OFFSET_SQL}").fetchone()[0])
        table, row_id = (
            ("official_runs", test_id) if test_id <= offset else ("free_runs", test_id - offset)
        )
        return conn.execute(f"DELETE FROM {table} WHERE id = ?", (row_id,)).rowcount == 1
