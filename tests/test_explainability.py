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

    assert all("SHAP" in explanation.note or "SHAP unavailable" in explanation.note for explanation in explanations)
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

    explanation = explain_default_prediction(artifact, app, lang="en")
    assert explanation.note == "SHAP explains the ML default-risk prediction only."
    assert explanation.base_value_default is not None
    assert len(explanation.top_features) > 0
    assert all("feature" in item and "contribution_to_default" in item for item in explanation.top_features)


def test_shap_sorting_and_filtering_and_localization(artifact_path, valid_payload):
    from src.explainability.shap_explainer import FEATURE_MAPS, get_feature_label

    artifact = load_artifact(artifact_path)
    app, errors = validate_application(valid_payload)
    assert not errors

    # Check mapping function directly for pl, uk, en
    assert get_feature_label("fico_range_low", "pl") == "Ocena FICO"
    assert get_feature_label("annual_inc", "pl") == "Dochód roczny"
    assert get_feature_label("dti", "pl") == "Wskaźnik DTI"
    assert get_feature_label("loan_amnt", "pl") == "Kwota kredytu"
    assert get_feature_label("emp_length", "pl") == "Staż pracy"
    assert "Weryfikacja dochodu" in get_feature_label("verification_status_Verified", "pl")
    assert "Cel kredytu" in get_feature_label("purpose_credit_card", "pl")

    assert get_feature_label("fico_range_low", "en") == "FICO Score"
    assert get_feature_label("fico_range_low", "uk") == "Кредитний рейтинг FICO"

    # Check explanation in Polish
    exp_pl = explain_default_prediction(artifact, app, lang="pl")
    assert exp_pl.top_features
    assert exp_pl.note == "SHAP wyjaśnia wyłącznie predykcję ryzyka modelu ML."

    # Check explanation in Ukrainian
    exp_uk = explain_default_prediction(artifact, app, lang="uk")
    assert exp_uk.note == "SHAP пояснює виключно прогноз ризику моделі ML."

    # Verify absolute descending sort
    abs_contribs = [abs(f["contribution_to_default"]) for f in exp_pl.top_features]
    assert abs_contribs == sorted(abs_contribs, reverse=True)

    # Verify no zero or near-zero contributions (< 1e-6)
    assert all(abs(f["contribution_to_default"]) >= 1e-6 for f in exp_pl.top_features)

    # Verify feature names are human-readable
    assert any(
        f["feature"] in FEATURE_MAPS["pl"].values() or any(p in f["feature"] for p in ["Cel kredytu", "Weryfikacja"])
        for f in exp_pl.top_features
    )
