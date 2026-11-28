"""Classificação com casos SINTÉTICOS independentes dos registros oficiais."""

import math

import pytest

from src import config
from src.prediction import apply_threshold, positive_class_index, predict
from src.schema import InputValidationError, validate_inputs


@pytest.mark.parametrize("method", list(config.METHODS))
def test_valid_prediction(models, synthetic_case, method):
    r = predict(models[method], method, synthetic_case)
    assert r.method == method
    assert r.predicted_class in (0, 1)
    assert 0.0 <= r.probability <= 1.0
    assert r.predicted_class == (1 if r.probability >= config.THRESHOLD else 0)
    assert r.inputs == validate_inputs(synthetic_case)


def test_probability_matches_positive_column(models, synthetic_case_2):
    from src.preprocessing import to_model_frame

    pipe = models[config.LOGISTIC_REGRESSION]
    r = predict(pipe, config.LOGISTIC_REGRESSION, synthetic_case_2)
    proba = pipe.predict_proba(to_model_frame(validate_inputs(synthetic_case_2)))[0]
    assert math.isclose(r.probability, proba[positive_class_index(pipe)])


def test_threshold_rule():
    assert apply_threshold(0.5) == 1
    assert apply_threshold(0.4999) == 0
    assert apply_threshold(0.9, threshold=0.95) == 0


@pytest.mark.parametrize(
    "field,value", [("cp", 0), ("thal", 1), ("ca", 4), ("sex", 2), ("slope", 1.5)]
)
def test_invalid_category(synthetic_case, field, value):
    with pytest.raises(InputValidationError) as exc:
        validate_inputs(dict(synthetic_case, **{field: value}))
    assert field in exc.value.errors


@pytest.mark.parametrize("value", [None, "", float("nan"), float("inf"), "abc", True])
def test_missing_or_non_finite(synthetic_case, value):
    with pytest.raises(InputValidationError):
        validate_inputs(dict(synthetic_case, chol=value))


def test_out_of_technical_range(synthetic_case):
    with pytest.raises(InputValidationError):
        validate_inputs(dict(synthetic_case, age=200))
    with pytest.raises(InputValidationError):
        validate_inputs(dict(synthetic_case, age=55.5))


def test_missing_field(synthetic_case):
    data = dict(synthetic_case)
    data.pop("thalach")
    with pytest.raises(InputValidationError) as exc:
        validate_inputs(data)
    assert "thalach" in exc.value.errors


def test_decimal_comma_accepted(synthetic_case):
    assert validate_inputs(dict(synthetic_case, oldpeak="1,2"))["oldpeak"] == 1.2


def test_distribution_warning(synthetic_case, trained):
    from src.schema import distribution_warnings

    stats = trained[0]["data"]["numeric_train_stats"]
    assert distribution_warnings(validate_inputs(synthetic_case), stats) == []
    warns = distribution_warnings(validate_inputs(dict(synthetic_case, chol=690)), stats)
    assert len(warns) == 1 and "Colesterol" in warns[0]
