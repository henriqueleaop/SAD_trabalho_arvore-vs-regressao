import numpy as np
import pandas as pd
import pytest

from src import config
from src.dataset import (
    DatasetError,
    assert_disjoint,
    clean_dataset,
    load_raw,
    split_dataset,
    verify_raw_file,
)
from src.schema import COLUMNS, FEATURE_NAMES, RECORD_ID, TARGET


@pytest.fixture(scope="module")
def raw():
    return load_raw(config.RAW_FILE)


def test_hash_and_record_count(raw):
    assert verify_raw_file() == config.EXPECTED_RAW_SHA256
    assert len(raw) == config.EXPECTED_RAW_RECORDS


def test_columns_order_and_ids(raw):
    assert list(raw.columns) == [RECORD_ID, *COLUMNS]
    assert raw[RECORD_ID].is_unique
    assert raw[RECORD_ID].iloc[0] == "CLE-001"


def test_missing_values_removed(raw):
    assert raw[list(COLUMNS)].isna().any(axis=1).sum() == 6
    clean, report = clean_dataset(raw)
    assert report.n_missing_removed == 6
    assert report.missing_by_column == {"ca": 4, "thal": 2}
    assert not clean[list(COLUMNS)].isna().any().any()
    assert report.n_final == len(clean) == 297


def test_binary_target(raw):
    clean, _ = clean_dataset(raw)
    assert set(clean[TARGET]) == {0, 1}
    assert ((clean["num"] == 0) == (clean[TARGET] == 0)).all()
    assert TARGET not in FEATURE_NAMES and "num" not in FEATURE_NAMES


def test_valid_categories(raw):
    clean, _ = clean_dataset(raw)
    assert set(clean["cp"]) == {1, 2, 3, 4}
    assert set(clean["thal"]) <= {3, 6, 7}
    assert set(clean["ca"]) <= {0, 1, 2, 3}


def test_invalid_category_rejected(raw):
    bad = raw.copy()
    bad.loc[0, "cp"] = 9.0
    with pytest.raises(DatasetError):
        clean_dataset(bad)


def test_duplicate_policy():
    base = {
        "age": 50.0,
        "sex": 1.0,
        "cp": 4.0,
        "trestbps": 130.0,
        "chol": 250.0,
        "fbs": 0.0,
        "restecg": 0.0,
        "thalach": 150.0,
        "exang": 0.0,
        "oldpeak": 1.0,
        "slope": 2.0,
        "ca": 0.0,
        "thal": 3.0,
    }
    other = dict(base, age=60.0)
    conflict = dict(base, age=70.0)
    rows = [
        dict(base, num=0.0),
        dict(base, num=0.0),
        dict(other, num=1.0),
        dict(conflict, num=0.0),
        dict(conflict, num=2.0),
    ]
    df = pd.DataFrame(rows)
    df.insert(0, RECORD_ID, [f"T-{i}" for i in range(len(df))])
    clean, report = clean_dataset(df)
    assert report.duplicate_removed_ids == ["T-1"]
    assert sorted(report.conflicting_removed_ids) == ["T-3", "T-4"]
    assert sorted(clean[RECORD_ID]) == ["T-0", "T-2"]


def test_split_reproducible_and_disjoint(raw):
    clean, _ = clean_dataset(raw)
    tr1, te1 = split_dataset(clean)
    tr2, te2 = split_dataset(clean)
    assert list(te1[RECORD_ID]) == list(te2[RECORD_ID])
    assert not set(tr1[RECORD_ID]) & set(te1[RECORD_ID])
    assert len(te1) == 60 and len(tr1) == 237
    assert np.isclose(te1[TARGET].mean(), clean[TARGET].mean(), atol=0.02)


def test_disjoint_detects_identical_rows(raw):
    clean, _ = clean_dataset(raw)
    a = clean.iloc[:10].copy()
    b = clean.iloc[5:15].copy()
    b[RECORD_ID] = b[RECORD_ID] + "-X"
    with pytest.raises(DatasetError):
        assert_disjoint(a, b)
