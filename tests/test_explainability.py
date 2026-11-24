from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from src.explainability.shap_explainer import explain_default_prediction
from src.training.artifact import load_artifact
from src.training.pipeline import build_pipeline, candidate_models
from src.validation.schema import validate_application


def test_explainability_smoke_and_isolated(artifact_path, valid_payload):
    artifact = load_artifact(artifact_path)
    app, errors = validate_application(valid_payload)
    assert not errors

    def run_once():
        return explain_default_prediction(artifact, app)

    with ThreadPoolExecutor(max_workers=2) as pool:
        explanations = list(pool.map(lambda _: run_once(), range(2)))

    assert all(
        "ML default-risk prediction" in explanation.note or "SHAP unavailable" in explanation.note
        for explanation in explanations
    )
    assert all(not hasattr(explanation, "path") for explanation in explanations)
    assert explanations[0] == explanations[1]
    if "SHAP unavailable" not in explanations[0].note:
        assert explanations[0].base_value_default is not None
        assert explanations[0].top_features


@pytest.mark.parametrize("model_name", ["random_forest", "logistic_regression"])
def test_shap_explainer_models(model_name, valid_payload):
    from conftest import synthetic_training_frame

    data = synthetic_training_frame()
    x = data.drop(columns=["target"])
    y = data["target"]

    pipeline = build_pipeline(candidate_models()[model_name])
    pipeline.fit(x, y)
    artifact = SimpleNamespace(pipeline=pipeline)

    app, errors = validate_application(valid_payload)
    assert not errors

    explanation = explain_default_prediction(artifact, app)
    assert explanation.note == "SHAP explains the ML default-risk prediction only."
    assert explanation.base_value_default is not None
    assert len(explanation.top_features) > 0
    assert all("feature" in item and "contribution_to_default" in item for item in explanation.top_features)
