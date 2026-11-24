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

# Mapping raw column names to human‑readable labels across PL, UA, EN
FEATURE_MAPS: dict[str, dict[str, str]] = {
    "pl": {
        "fico_range_low": "Ocena FICO",
        "fico_range_high": "Ocena FICO (maks.)",
        "annual_inc": "Dochód roczny",
        "dti": "Wskaźnik DTI",
        "loan_amnt": "Kwota kredytu",
        "term": "Okres spłaty",
        "emp_length": "Staż pracy",
        "revol_bal": "Saldo odnawialne",
        "revol_util": "Wykorzystanie limitu %",
        "int_rate": "Oprocentowanie",
        "installment": "Rata miesięczna",
        "home_ownership": "Status mieszkaniowy",
        "purpose": "Cel kredytu",
        "verification_status": "Weryfikacja dochodu",
    },
    "uk": {
        "fico_range_low": "Кредитний рейтинг FICO",
        "fico_range_high": "Кредитний рейтинг FICO (макс.)",
        "annual_inc": "Річний дохід",
        "dti": "Показник DTI",
        "loan_amnt": "Сума кредиту",
        "term": "Строк кредиту",
        "emp_length": "Стаж роботи",
        "revol_bal": "Баланс револьверного боргу",
        "revol_util": "Використання ліміту %",
        "int_rate": "Процентна ставка",
        "installment": "Щомісячний платіж",
        "home_ownership": "Житловий статус",
        "purpose": "Мета кредиту",
        "verification_status": "Підтвердження доходу",
    },
    "en": {
        "fico_range_low": "FICO Score",
        "fico_range_high": "FICO Score (max)",
        "annual_inc": "Annual Income",
        "dti": "DTI Ratio",
        "loan_amnt": "Loan Amount",
        "term": "Loan Term",
        "emp_length": "Employment Length",
        "revol_bal": "Revolving Balance",
        "revol_util": "Revolving Line Utilization %",
        "int_rate": "Interest Rate",
        "installment": "Monthly Installment",
        "home_ownership": "Home Ownership",
        "purpose": "Loan Purpose",
        "verification_status": "Income Verification",
    },
}

SHAP_NOTES = {
    "pl": "SHAP wyjaśnia wyłącznie predykcję ryzyka modelu ML.",
    "uk": "SHAP пояснює виключно прогноз ризику моделі ML.",
    "en": "SHAP explains the ML default-risk prediction only.",
}


# Backward-compatibility alias defaulting to Ukrainian
FEATURE_MAP = FEATURE_MAPS["uk"]


def get_feature_label(raw_feature_name: str, lang: str = "uk") -> str:
    """Return human-readable label for a raw or encoded feature name in `lang` (pl, uk/ua, en)."""
    normalized_lang = "uk" if lang.lower() in ("uk", "ua") else lang.lower()
    mapping = FEATURE_MAPS.get(normalized_lang, FEATURE_MAPS["uk"])

    # Direct match (numeric or non-encoded features)
    if raw_feature_name in mapping:
        return mapping[raw_feature_name]

    # Encoded categorical features (e.g. 'purpose_credit_card' or 'cat__purpose_credit_card')
    clean_name = raw_feature_name.split("__")[-1]
    if clean_name in mapping:
        return mapping[clean_name]

    for prefix in ("verification_status", "purpose", "home_ownership"):
        if clean_name.startswith(f"{prefix}_"):
            category_val = clean_name[len(prefix) + 1 :]
            prefix_label = mapping.get(prefix, prefix)
            return f"{prefix_label} ({category_val})"

    return clean_name


_SHAP_LOCK = Lock()


@dataclass(frozen=True)
class Explanation:
    base_value_default: float | None
    top_features: list[dict]
    note: str


def get_explainer(model, data=None) -> object:
    """Return a SHAP explainer appropriate for *model*.
    Tree‑based models use ``shap.TreeExplainer``; other sklearn estimators fall back to
    ``shap.LinearExplainer`` (with an Independent zero baseline masker if needed) or ``shap.Explainer``.
    """
    if isinstance(model, (RandomForestClassifier, DecisionTreeClassifier, HistGradientBoostingClassifier)):
        return shap.TreeExplainer(model)
    if isinstance(model, LogisticRegression):
        if data is not None:
            return shap.LinearExplainer(model, masker=shap.maskers.Independent(np.zeros((1, data.shape[1]))))
        try:
            return shap.LinearExplainer(model)
        except Exception:
            return shap.Explainer(model)
    try:
        return shap.LinearExplainer(model)
    except Exception:
        return shap.Explainer(model)


def explain_default_prediction(
    artifact,
    application: ValidatedApplication,
    top_n: int = 8,
    fx_pln_per_usd: float | None = None,
    lang: str = "uk",
) -> Explanation:
    """Explain the default‑risk prediction for a single application.
    Returns human‑readable feature names, raw column values and SHAP contributions.
    Features are sorted by absolute contribution and near-zero contributions (< 1e-6) are excluded.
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
            feature_names = [get_feature_label(name, lang=lang) for name in feature_names_raw]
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

        # Exclude inactive / zero features with abs(val) < 1e-6 and sort by abs(contribution)
        active_indices = [idx for idx, val in enumerate(values) if abs(float(val)) >= 1e-6]
        order = sorted(active_indices, key=lambda idx: abs(float(values[idx])), reverse=True)[:top_n]

        raw_values = frame.iloc[0].to_dict()
        top_features = []
        for i in order:
            raw_name = feature_names_raw[i]
            human_name = feature_names[i]
            # Map localized names for all supported languages
            name_uk = get_feature_label(raw_name, lang="uk")
            name_pl = get_feature_label(raw_name, lang="pl")
            name_en = get_feature_label(raw_name, lang="en")
            top_features.append(
                {
                    "feature": human_name,
                    "feature_uk": name_uk,
                    "feature_pl": name_pl,
                    "feature_en": name_en,
                    "raw_feature": raw_name,
                    "value": raw_values.get(raw_name),
                    "contribution_to_default": float(values[i]),
                }
            )
        norm_lang = "uk" if lang.lower() in ("uk", "ua") else lang.lower()
        note = SHAP_NOTES.get(norm_lang, SHAP_NOTES["uk"])
        return Explanation(expected, top_features, note)
    except Exception as exc:
        return Explanation(None, [], f"SHAP unavailable: {exc}")
