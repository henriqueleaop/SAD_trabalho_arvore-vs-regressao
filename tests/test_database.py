"""Persistência com bancos SQLite TEMPORÁRIOS e registros sintéticos."""

import sqlite3
from contextlib import closing

import pytest

from src import config
from src.database import (
    DuplicateOfficialRunError,
    OfficialRun,
    connect,
    count_free,
    get_active,
    init_db,
    insert_free,
    insert_official,
    official_runs_df,
    replace_official,
)
from src.metrics import evaluate_records


def _run(case="C01", method=config.DECISION_TREE, version="TV-teste", pred=1, prob=0.8):
    return OfficialRun(case, method, version, {"age": 50}, pred, prob, 1, 0.5)


def test_schema_created(isolated_db):
    init_db(isolated_db)
    with closing(sqlite3.connect(isolated_db)) as conn:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master")}
    assert {"official_runs", "free_runs", "ux_official_active"} <= tables


def test_insert_and_get(isolated_db):
    rid = insert_official(_run(), isolated_db)
    row = get_active("C01", config.DECISION_TREE, "TV-teste", isolated_db)
    assert row["id"] == rid and row["predicted_class"] == 1 and row["status"] == "active"


def test_duplicate_rejected(isolated_db):
    insert_official(_run(), isolated_db)
    with pytest.raises(DuplicateOfficialRunError):
        insert_official(_run(prob=0.9), isolated_db)
    assert len(official_runs_df("TV-teste", db_path=isolated_db)) == 1


def test_unique_constraint_enforced_by_db(isolated_db):
    insert_official(_run(), isolated_db)
    with closing(connect(isolated_db)) as conn, pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            "INSERT INTO official_runs (case_id, method, training_version, inputs_json, "
            "predicted_class, probability, true_class, threshold, created_at) "
            "VALUES ('C01','decision_tree','TV-teste','{}',0,0.1,1,0.5,'x')"
        )


def test_predictions_immutable_and_no_delete(isolated_db):
    rid = insert_official(_run(), isolated_db)
    with closing(connect(isolated_db)) as conn:
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("UPDATE official_runs SET predicted_class=0 WHERE id=?", (rid,))
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("UPDATE official_runs SET probability=0.1 WHERE id=?", (rid,))
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("DELETE FROM official_runs WHERE id=?", (rid,))


def test_check_constraints(isolated_db):
    with pytest.raises(sqlite3.IntegrityError):
        insert_official(_run(prob=1.5), isolated_db)
    with pytest.raises(ValueError):
        insert_official(_run(case="C13"), isolated_db)


def test_replacement_preserves_history(isolated_db):
    old = insert_official(_run(pred=0, prob=0.2), isolated_db)
    with pytest.raises(ValueError):
        replace_official(_run(), "", isolated_db)
    new = replace_official(_run(pred=1, prob=0.7), "método trocado", isolated_db)
    every = official_runs_df("TV-teste", include_superseded=True, db_path=isolated_db)
    active = official_runs_df("TV-teste", db_path=isolated_db)
    assert len(every) == 2 and len(active) == 1
    assert int(active.iloc[0]["id"]) == new
    old_row = every[every["id"] == old].iloc[0]
    assert old_row["status"] == "superseded" and int(old_row["superseded_by"]) == new
    assert old_row["correction_reason"] == "método trocado"


def test_replacement_is_atomic(isolated_db):
    insert_official(_run(), isolated_db)
    bad = _run(prob=7.0)  # viola CHECK no INSERT -> a transação inteira é desfeita
    with pytest.raises(sqlite3.IntegrityError):
        replace_official(bad, "teste", isolated_db)
    active = official_runs_df("TV-teste", db_path=isolated_db)
    assert len(active) == 1 and active.iloc[0]["status"] == "active"


def test_versions_are_separated(isolated_db):
    insert_official(_run(version="TV-a"), isolated_db)
    insert_official(_run(version="TV-b"), isolated_db)
    assert len(official_runs_df("TV-a", db_path=isolated_db)) == 1
    assert len(official_runs_df("TV-b", db_path=isolated_db)) == 1


def test_free_runs_excluded_from_metrics(isolated_db):
    insert_free(config.DECISION_TREE, "TV-teste", {"age": 1}, 1, 0.9, 0.5, isolated_db)
    assert count_free(isolated_db) == 1
    ev = evaluate_records(official_runs_df("TV-teste", db_path=isolated_db))
    assert ev.total == 0


def test_default_db_is_redirected_in_tests(isolated_db):
    assert config.DB_FILE == isolated_db
