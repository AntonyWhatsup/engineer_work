from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.config import DEFAULT_SCHEMA


def build_preprocessor() -> ColumnTransformer:
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    categorical = Pipeline(
        [("imputer", SimpleImputer(strategy="most_frequent")), ("encoder", OneHotEncoder(handle_unknown="ignore"))]
    )
    return ColumnTransformer(
        [
            ("num", numeric, DEFAULT_SCHEMA.numeric_features),
            ("cat", categorical, DEFAULT_SCHEMA.categorical_features),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def baseline_models(seed: int = 42) -> dict[str, object]:
    """Return only baseline models (currently LogisticRegression)."""
    return {
        "logistic_regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed),
    }


def production_models(seed: int = 42) -> dict[str, object]:
    """Return production‑ready models. At the moment only RandomForestClassifier is used.
    Additional hybrid models can be added later.
    """
    return {
        "random_forest": RandomForestClassifier(
            n_estimators=80, min_samples_leaf=2, class_weight="balanced_subsample", random_state=seed, n_jobs=-1
        ),
    }


def candidate_models(seed: int = 42) -> dict[str, object]:
    """Legacy helper – returns all candidate models.
    Kept for backward compatibility; new code should use `baseline_models` and `production_models`.
    """
    models = {}
    models.update(baseline_models(seed))
    models.update(production_models(seed))
    # Include additional experimental models if needed
    models["decision_tree"] = DecisionTreeClassifier(max_depth=6, class_weight="balanced", random_state=seed)
    models["hist_gradient_boosting"] = HistGradientBoostingClassifier(random_state=seed, class_weight="balanced")
    return models
    return {
        "logistic_regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed),
        "decision_tree": DecisionTreeClassifier(max_depth=6, class_weight="balanced", random_state=seed),
        "random_forest": RandomForestClassifier(
            n_estimators=80, min_samples_leaf=2, class_weight="balanced_subsample", random_state=seed, n_jobs=-1
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(random_state=seed, class_weight="balanced"),
    }


def build_pipeline(model) -> Pipeline:
    return Pipeline([("preprocessor", build_preprocessor()), ("model", model)])
