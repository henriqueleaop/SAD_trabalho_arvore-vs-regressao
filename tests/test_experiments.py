"""Verificações ESTRUTURAIS dos casos oficiais — nenhuma previsão é executada sobre eles."""

import pandas as pd
import pytest

from src import config
from src.experiments import (
    PENDING,
    case_values,
    compare_transcription,
    load_answer_key,
    load_cases,
    tracking_table,
    validate_case_artifacts,
)
from src.schema import FEATURE_NAMES, RECORD_ID, TARGET


@pytest.fixture(scope="module")
def artifacts(trained):
    metadata, paths = trained
    cases = load_cases(paths.cases)
    key = load_answer_key(paths.answer_key)
    split = pd.read_csv(paths.split, dtype=str)
    return metadata, paths, cases, key, split


def test_structure(artifacts):
    metadata, paths, cases, key, split = artifacts
    assert validate_case_artifacts(cases, key, split, metadata, paths.cases, paths.answer_key) == []
    assert list(cases["case_id"]) == list(config.CASE_IDS)
    assert key["true_class"].value_counts().to_dict() == {0: 6, 1: 6}


def test_cases_only_from_test_set(artifacts):
    _, paths, _, key, split = artifacts
    train_ids = set(split.loc[split["subset"] == "treinamento", RECORD_ID])
    assert not set(key[RECORD_ID]) & train_ids
    clean = pd.read_csv(paths.clean)
    train_rows = clean[clean[RECORD_ID].isin(train_ids)][list(FEATURE_NAMES)]
    merged = train_rows.merge(load_cases(paths.cases)[list(FEATURE_NAMES)], how="inner")
    assert merged.empty


def test_casebook_has_no_labels(artifacts):
    _, _, cases, _, _ = artifacts
    assert not {TARGET, "true_class", "num", RECORD_ID} & set(cases.columns)


def test_detects_inconsistent_answer_key(artifacts):
    metadata, paths, cases, key, split = artifacts
    bad = key.copy()
    bad.loc[0, "true_class"] = 1 - bad.loc[0, "true_class"]
    assert validate_case_artifacts(cases, bad, split)
    assert validate_case_artifacts(cases.iloc[:11], key)


def test_transcription_check(artifacts):
    _, _, cases, _, _ = artifacts
    expected = case_values("C01", cases)
    assert compare_transcription(expected, dict(expected)) == []
    typed = dict(expected, oldpeak=expected["oldpeak"] + 0.1, cp=1 if expected["cp"] != 1 else 2)
    assert set(compare_transcription(expected, typed)) == {"oldpeak", "cp"}
    float_noise = dict(expected, oldpeak=expected["oldpeak"] + 1e-12)
    assert compare_transcription(expected, float_noise) == []
    missing = dict(expected, age=None)
    assert compare_transcription(expected, missing) == ["age"]


def test_tracking_table_starts_pending():
    table = tracking_table(pd.DataFrame(columns=["case_id", "method"]))
    assert len(table) == 12
    assert (table[list(config.METHODS.values())] == PENDING).all().all()


def test_selection_independent_of_models(trained):
    """A seleção depende apenas do conjunto de teste e da seed (mesmo resultado sem modelos)."""
    from src.dataset import clean_dataset, load_raw, split_dataset
    from src.training import select_manual_cases

    _, paths = trained
    _, test = split_dataset(clean_dataset(load_raw(config.RAW_FILE))[0])
    sel = select_manual_cases(test)
    key = load_answer_key(paths.answer_key)
    assert list(sel[RECORD_ID]) == list(key[RECORD_ID])
