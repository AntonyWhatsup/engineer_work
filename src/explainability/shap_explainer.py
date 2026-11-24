from __future__ import annotations

import os

# Standard library imports (sorted)
from dataclasses import dataclass
from threading import Lock

import numpy as np

# Third‑party imports (sorted)
import shap
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

# Local project imports
from src.config import DEFAULT_SCHEMA
from src.validation.schema import ValidatedApplication

# Standard library imports (sorted)

# Third‑party imports (sorted)

# Local project imports


# Standard library imports (sorted)

# Third‑party imports (sorted)

# Local project imports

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
}

_SHAP_LOCK = Lock()


@dataclass(frozen=True)
class Explanation:
    base_value_default: float | None
    top_features: list[dict]
    note: str


def get_explainer(model, data=None) -> object:
    """Return a SHAP explainer appropriate for *model*.
    Tree‑based models use ``shap.TreeExplainer``; other sklearn estimators fall back to
    ``shap.LinearExplainer`` (or the generic ``shap.Explainer``).
    """
    if isinstance(model, (RandomForestClassifier, DecisionTreeClassifier, HistGradientBoostingClassifier)):
        return shap.TreeExplainer(model)
    if isinstance(model, LogisticRegression) and data is not None:
        return shap.LinearExplainer(model, data)
    try:
        return shap.LinearExplainer(model)
    except Exception:
        return shap.Explainer(model)


def explain_default_prediction(
    artifact,
    application: ValidatedApplication,
    top_n: int = 8,
    fx_pln_per_usd: float | None = None,
) -> Explanation:
    """Explain the default‑risk prediction for a single application.
    Returns human‑readable feature names, raw column values and SHAP contributions.
    """
    frame = application.to_model_frame(DEFAULT_SCHEMA, fx_pln_per_usd=fx_pln_per_usd)
    pipeline = artifact.pipeline
    fitted = getattr(pipeline, "calibrated_classifiers_", None)
    estimator = fitted[0].estimator if fitted else pipeline
    preprocessor = getattr(estimator, "named_steps", {}).get("preprocessor")
    model = getattr(estimator, "named_steps", {}).get("model")
    if preprocessor is None or model is None:
        return Explanation(None, [], "SHAP unavailable for this artifact type.")
    try:
        with _SHAP_LOCK:
            os.environ.setdefault("NUMBA_DISABLE_JIT", "1")
            transformed = preprocessor.transform(frame)
            feature_names_raw = list(preprocessor.get_feature_names_out())
            feature_names = [FEATURE_MAP.get(name, name) for name in feature_names_raw]
            explainer = get_explainer(model, transformed)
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
        raw_values = frame.iloc[0].to_dict()
        top_features = []
        for i in order:
            raw_name = feature_names_raw[i]
            human_name = feature_names[i]
            top_features.append(
                {
                    "feature": human_name,
                    "raw_feature": raw_name,
                    "value": raw_values.get(raw_name),
                    "contribution_to_default": float(values[i]),
                }
            )
        return Explanation(expected, top_features, "SHAP explains the ML default-risk prediction only.")
    except Exception as exc:
        return Explanation(None, [], f"SHAP unavailable: {exc}")
