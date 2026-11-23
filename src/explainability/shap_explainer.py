from __future__ import annotations

import os
from typing import List, Dict

# Mapping raw column names to human‑readable Ukrainian labels
FEATURE_MAP = {
    "fico_range_low": "FICO (нижня границя)",
    "fico_range_high": "FICO (верхня границя)",
    "dti": "Debt‑to‑Income",
    "annual_inc": "Річний дохід",
    "revol_bal": "Баланс Revolving",
    "revol_util": "Використання Revolving %",
    "int_rate": "Процентна ставка",
    "installment": "Щомісячний платіж",
    # add other columns as needed
}

def get_explainer(model) -> "object":
    """Return a SHAP explainer appropriate for *model*.
    Tree‑based models use :class:`shap.TreeExplainer`; other sklearn estimators fall back to
    :class:`shap.LinearExplainer` (or the generic :class:`shap.Explainer`).
    """
    import shap
    # Detect tree‑based estimators by common sklearn classes
    from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
    from sklearn.tree import DecisionTreeClassifier
    if isinstance(model, (RandomForestClassifier, DecisionTreeClassifier, HistGradientBoostingClassifier)):
        return shap.TreeExplainer(model)
    # Linear models – LogisticRegression, etc.
    try:
        return shap.LinearExplainer(model)
    except Exception:
        # Fallback – generic explainer works for many models
        return shap.Explainer(model)

from dataclasses import dataclass
from threading import Lock

import numpy as np

from src.config import DEFAULT_SCHEMA
from src.validation.schema import ValidatedApplication

_SHAP_LOCK = Lock()


@dataclass(frozen=True)
class Explanation:
    base_value_default: float | None
    top_features: list[dict]
    note: str


def explain_default_prediction(
    artifact,
    application: ValidatedApplication,
    top_n: int = 8,
    fx_pln_per_usd: float | None = None,
) -> Explanation:
    frame = application.to_model_frame(DEFAULT_SCHEMA, fx_pln_per_usd=fx_pln_per_usd)
    pipeline = artifact.pipeline
    # CalibratedClassifierCV exposes calibrated_classifiers_; explain the fitted base estimator when possible.
    fitted = getattr(pipeline, "calibrated_classifiers_", None)
    if fitted:
        estimator = fitted[0].estimator
    else:
        estimator = pipeline
    preprocessor = estimator.named_steps.get("preprocessor") if hasattr(estimator, "named_steps") else None
    model = estimator.named_steps.get("model") if hasattr(estimator, "named_steps") else None
    if preprocessor is None or model is None:
        return Explanation(None, [], "SHAP unavailable for this artifact type.")
    try:
        # Avoid concurrent native SHAP/Numba initialization and execution. No shared plots or files are created.
        with _SHAP_LOCK:
            os.environ.setdefault("NUMBA_DISABLE_JIT", "1")
            import shap

            transformed = preprocessor.transform(frame)
            feature_names_raw = list(preprocessor.get_feature_names_out())
            # Map raw feature names to human‑readable labels when available
            feature_names = [FEATURE_MAP.get(name, name) for name in feature_names_raw]
            explainer = get_explainer(model)
            shap_values = explainer.shap_values(transformed)
            expected_value = explainer.expected_value
        if isinstance(shap_values, list):
            values = shap_values[1][0]
            expected = float(np.ravel(expected_value)[1])
        elif getattr(shap_values, "ndim", 0) == 3:
            values = shap_values[0, :, 1]
            expected = float(np.ravel(expected_value)[1])
        else:
            values = shap_values[0]
            expected = float(np.ravel(expected_value)[0])
        order = np.argsort(np.abs(values))[::-1][:top_n]
        # Retrieve original feature values for the instance (before preprocessing)
        raw_values = frame.iloc[0].to_dict()
        top_features = []
        for i in order:
            raw_name = feature_names_raw[i]
            human_name = feature_names[i]
            top_features.append({
                "feature": human_name,
                "raw_feature": raw_name,
                "value": raw_values.get(raw_name),
                "contribution_to_default": float(values[i]),
            })
        return Explanation(expected, top_features, "SHAP explains the ML default-risk prediction only.")
    except Exception as exc:
        return Explanation(None, [], f"SHAP unavailable: {exc}")
