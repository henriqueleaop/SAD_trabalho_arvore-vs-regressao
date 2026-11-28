import numpy as np
import pandas as pd

from src import config
from src.dataset import clean_dataset, features_and_target, load_raw, split_dataset
from src.preprocessing import build_pipeline, to_model_frame
from src.schema import CATEGORICAL_FEATURES, FEATURE_NAMES, FEATURES_BY_NAME, NUMERIC_FEATURES


def _train():
    clean, _ = clean_dataset(load_raw(config.RAW_FILE))
    train, test = split_dataset(clean)
    return features_and_target(train), features_and_target(test)


def test_feature_names_and_onehot():
    (X, y), _ = _train()
    pipe = build_pipeline(config.DECISION_TREE).fit(X, y)
    names = list(pipe.named_steps["preprocess"].get_feature_names_out())
    n_onehot = sum(len(FEATURES_BY_NAME[c].categories) for c in CATEGORICAL_FEATURES)
    assert len(names) == len(NUMERIC_FEATURES) + n_onehot
    assert names[: len(NUMERIC_FEATURES)] == [f"num__{c}" for c in NUMERIC_FEATURES]
    assert "cat__cp_4" in names and "cat__thal_7" in names


def test_tree_has_no_scaling_and_lr_is_scaled():
    (X, y), _ = _train()
    dt = build_pipeline(config.DECISION_TREE).fit(X, y)
    lr = build_pipeline(config.LOGISTIC_REGRESSION).fit(X, y)
    dt_num = dt.named_steps["preprocess"].transform(X)[:, : len(NUMERIC_FEATURES)]
    lr_num = lr.named_steps["preprocess"].transform(X)[:, : len(NUMERIC_FEATURES)]
    assert np.allclose(dt_num, X[list(NUMERIC_FEATURES)].to_numpy())
    assert np.allclose(lr_num.mean(axis=0), 0, atol=1e-9)
    assert np.allclose(lr_num.std(axis=0), 1, atol=1e-6)


def test_scaler_fitted_only_on_training():
    (X, y), (Xt, _) = _train()
    lr = build_pipeline(config.LOGISTIC_REGRESSION).fit(X, y)
    scaler = lr.named_steps["preprocess"].named_transformers_["num"]
    assert np.allclose(scaler.mean_, X[list(NUMERIC_FEATURES)].mean().to_numpy())
    assert scaler.n_samples_seen_ == len(X)
    assert not np.allclose(scaler.mean_, pd.concat([X, Xt])[list(NUMERIC_FEATURES)].mean())


def test_onehot_ignores_unknown_without_error():
    (X, y), _ = _train()
    pipe = build_pipeline(config.DECISION_TREE).fit(X, y)
    row = X.iloc[[0]].copy()
    row["cp"] = 99  # a interface impede isso; o encoder apenas não quebra
    out = pipe.named_steps["preprocess"].transform(row)
    assert out.shape[1] == len(pipe.named_steps["preprocess"].get_feature_names_out())


def test_model_frame_order(synthetic_case):
    frame = to_model_frame(synthetic_case)
    assert list(frame.columns) == list(FEATURE_NAMES)
