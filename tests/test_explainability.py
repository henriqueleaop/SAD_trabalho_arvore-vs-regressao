import math

import numpy as np

from src import config
from src.explainability import (
    describe_condition,
    logistic_coefficients,
    logistic_contributions,
    transform_one,
    transformed_names,
    tree_decision_path,
    tree_feature_importance,
)
from src.preprocessing import to_model_frame
from src.schema import validate_inputs


def test_coefficients_match_transformed_features(models):
    pipe = models[config.LOGISTIC_REGRESSION]
    coef, intercept = logistic_coefficients(pipe)
    assert len(coef) == len(transformed_names(pipe))
    assert set(coef["feature"]) == set(transformed_names(pipe))
    assert math.isclose(intercept, float(pipe.named_steps["model"].intercept_[0]))


def test_logit_reconstruction(models, synthetic_case, synthetic_case_2):
    pipe = models[config.LOGISTIC_REGRESSION]
    for case in (synthetic_case, synthetic_case_2):
        info = logistic_contributions(pipe, validate_inputs(case))
        z = info["intercept"] + info["table"]["contribution"].sum()
        assert math.isclose(z, info["logit"], rel_tol=1e-12)
        p = pipe.predict_proba(to_model_frame(validate_inputs(case)))[0][1]
        assert math.isclose(info["probability_reconstructed"], p, rel_tol=1e-9)
        assert info["consistent"]


def test_tree_path_is_real(models, synthetic_case_2):
    pipe = models[config.DECISION_TREE]
    values = validate_inputs(synthetic_case_2)
    info = tree_decision_path(pipe, values)
    tree = pipe.named_steps["model"]
    x = transform_one(pipe, values)
    assert 1 <= len(info["steps"]) <= tree.get_depth()
    node = 0
    for step in info["steps"]:
        assert step.node_id == node
        idx = tree.tree_.feature[node]
        assert (x[idx] <= tree.tree_.threshold[node]) == step.went_left
        node = tree.tree_.children_left[node] if step.went_left else tree.tree_.children_right[node]
    assert node == info["leaf_id"]
    p = pipe.predict_proba(to_model_frame(values))[0][1]
    assert math.isclose(info["leaf_positive_fraction"], p)


def test_tree_importance_sums_to_one(models):
    imp = tree_feature_importance(models[config.DECISION_TREE])
    assert np.isclose(imp["importance"].sum(), 1.0)


def test_condition_translation():
    assert describe_condition("cat__cp_4", 0.5, True) == "Tipo de dor torácica ≠ Assintomático"
    assert describe_condition("cat__cp_4", 0.5, False) == "Tipo de dor torácica = Assintomático"
    assert describe_condition("num__oldpeak", 0.75, False).startswith("Depressão do segmento ST >")
