import json

import joblib
import pytest

from src import config
from src.dataset import sha256_file
from src.prediction import ModelArtifactError, load_model
from src.schema import FEATURE_NAMES


def test_artifacts_exist(trained):
    _, paths = trained
    for method in config.METHODS:
        assert paths.model(method).exists()
    for p in (paths.metadata, paths.cases, paths.answer_key, paths.split, paths.clean):
        assert p.exists()


def test_metadata_consistency(trained):
    metadata, paths = trained
    saved = json.loads(paths.metadata.read_text(encoding="utf-8"))
    assert saved["training_version"] == metadata["training_version"]
    d = saved["data"]
    assert d["n_original"] == 303 and d["n_final"] == 297 and d["n_removed"] == 6
    assert d["n_train"] + d["n_test"] == d["n_final"]
    assert saved["features"] == list(FEATURE_NAMES)
    assert saved["threshold"] == config.THRESHOLD
    assert saved["random_state"] == config.RANDOM_STATE
    for method in config.METHODS:
        info = saved["models"][method]
        assert info["sha256"] == sha256_file(paths.model(method))
        assert info["classes"] == [0, 1]
    assert saved["models"][config.DECISION_TREE]["depth"] <= 4


def test_training_is_deterministic(trained, tmp_path):
    from src.training import ArtifactPaths, run_training

    metadata, _ = trained
    again = run_training(
        ArtifactPaths(
            processed_dir=tmp_path / "p", models_dir=tmp_path / "m", experiments_dir=tmp_path / "e"
        )
    )
    assert again["training_version"] == metadata["training_version"]


def test_models_load_and_have_classes(models):
    for pipe in models.values():
        assert [int(c) for c in pipe.classes_] == [0, 1]
        assert list(pipe.feature_names_in_) == list(FEATURE_NAMES)


def test_tampered_model_is_rejected(trained, tmp_path):
    metadata, paths = trained
    pipe = joblib.load(paths.model(config.DECISION_TREE))
    pipe.named_steps["model"].max_depth = 2
    fake_dir = tmp_path / "models"
    fake_dir.mkdir()
    joblib.dump(pipe, fake_dir / paths.model(config.DECISION_TREE).name)
    with pytest.raises(ModelArtifactError):
        load_model(config.DECISION_TREE, metadata, fake_dir)


def test_same_training_rows_for_both_models(models):
    n = {m: p.named_steps["model"].n_features_in_ for m, p in models.items()}
    assert n[config.DECISION_TREE] == n[config.LOGISTIC_REGRESSION]
    scaler = models[config.LOGISTIC_REGRESSION].named_steps["preprocess"].named_transformers_["num"]
    assert scaler.n_samples_seen_ == 237
