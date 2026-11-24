from __future__ import annotations

import os
from pathlib import Path

from flask import Flask, jsonify, render_template, request

from src.config import DEFAULT_MODEL_PATH
from src.explainability.shap_explainer import explain_default_prediction
from src.inference.service import CreditRiskService
from src.validation.schema import validate_application


def _form_payload(form) -> dict:
    """Extract expected fields from Flask form data."""
    return {
        "loan_amnt": form.get("loan_amnt"),
        "term": form.get("term"),
        "annual_inc": form.get("annual_inc"),
        "dti": form.get("dti"),
        "fico_range_low": form.get("fico_range_low"),
        "emp_length": form.get("emp_length"),
        "home_ownership": form.get("home_ownership"),
        "purpose": form.get("purpose"),
        "verification_status": form.get("verification_status"),
        "employment_type": form.get("employment_type"),
        "apr": form.get("apr"),
        "num_dependents": form.get("num_dependents"),
        "residency_covers_term": form.get("residency_covers_term"),
    }


SHAP_DIRECTIONS = {
    "pl": {"pos": "zwiększa ryzyko", "neg": "zmniejsza ryzyko"},
    "uk": {"pos": "збільшує ризик", "neg": "зменшує ризик"},
    "en": {"pos": "increases risk", "neg": "reduces risk"},
}


def _explanation_chart(explanation) -> list[dict]:
    """Convert SHAP explanation into data for a bar‑chart UI component."""
    if not explanation.top_features:
        return []
    maximum = max(abs(float(item["contribution_to_default"])) for item in explanation.top_features) or 1.0
    return [
        {
            **item,
            "direction": "increases risk" if item["contribution_to_default"] >= 0 else "reduces risk",
            "direction_uk": SHAP_DIRECTIONS["uk"]["pos"]
            if item["contribution_to_default"] >= 0
            else SHAP_DIRECTIONS["uk"]["neg"],
            "direction_pl": SHAP_DIRECTIONS["pl"]["pos"]
            if item["contribution_to_default"] >= 0
            else SHAP_DIRECTIONS["pl"]["neg"],
            "direction_en": SHAP_DIRECTIONS["en"]["pos"]
            if item["contribution_to_default"] >= 0
            else SHAP_DIRECTIONS["en"]["neg"],
            "bar_percent": round(abs(float(item["contribution_to_default"])) / maximum * 100, 1),
        }
        for item in explanation.top_features
    ]


def create_app(
    artifact_path: str | Path | None,
    testing: bool = False,
    policy_path: str | Path | None = None,
    allow_not_ready: bool = False,
) -> Flask:
    """Create and configure the Flask application.

    Registers routes for ``/bank``, ``/client``, ``/health`` and a root redirect.
    """
    app = Flask(__name__)
    model_path = Path(artifact_path or os.environ.get("MODEL_ARTIFACT_PATH", DEFAULT_MODEL_PATH))
    service = None
    readiness_error = None
    try:
        service = CreditRiskService(model_path, policy_path)
    except RuntimeError as exc:
        if not allow_not_ready:
            raise
        readiness_error = str(exc)
    app.config["credit_risk_service"] = service
    app.config["TESTING"] = testing

    @app.get("/health")
    def health():
        if service is None:
            return jsonify({"status": "not-ready", "error": readiness_error}), 503
        return jsonify(
            {
                "status": "ready",
                "artifact_version": service.artifact.metadata["artifact_version"],
                "target": "P(Default)",
            }
        )

    @app.get("/bank")
    def bank_get():
        if service is None:
            return jsonify({"status": "not-ready", "error": readiness_error}), 503
        return render_template("bank.html", success=False, data={})

    @app.post("/bank")
    def bank_post():
        if service is None:
            return jsonify({"status": "not-ready", "error": readiness_error}), 503
        raw_payload = _form_payload(request.form)
        application, errors = validate_application(raw_payload)
        if errors or application is None:
            return render_template("bank.html", success=False, data=raw_payload, errors=errors), 400
        result = service.predict(application)
        fx = float(service.policy_config.get("fx_pln_per_usd", 1.0))
        explanation = explain_default_prediction(service.artifact, application, fx_pln_per_usd=fx)
        prob_pct = round(result.probability_default * 100, 1)
        return render_template(
            "bank.html",
            success=True,
            data=application,
            result=result,
            explanation=explanation,
            explanation_chart=_explanation_chart(explanation),
            probability_default_percent=prob_pct,
            probability_marker_percent=min(max(prob_pct, 0), 100),
            risk_bands=service.policy_config["risk_bands"],
            threshold_percent=round(result.decision.threshold * 100, 1),
            dsti_bar_percent=min(max(result.policy.indicators["dsti_after_new_loan"], 0), 100),
            decision_probability_percent=(
                None
                if result.decision.probability_default is None
                else round(result.decision.probability_default * 100, 1)
            ),
        )

    @app.get("/client")
    def client_get():
        if service is None:
            return jsonify({"status": "not-ready", "error": readiness_error}), 503
        return render_template("client.html", success=False, data={})

    @app.post("/client")
    def client_post():
        if service is None:
            return jsonify({"status": "not-ready", "error": readiness_error}), 503
        raw_payload = _form_payload(request.form)
        application, errors = validate_application(raw_payload)
        if errors or application is None:
            return render_template("client.html", success=False, data=raw_payload, errors=errors), 400
        result = service.predict(application)
        fx = float(service.policy_config.get("fx_pln_per_usd", 1.0))
        explanation = explain_default_prediction(service.artifact, application, fx_pln_per_usd=fx)
        prob_pct = round(result.probability_default * 100, 1)
        return render_template(
            "client.html",
            success=True,
            data=application,
            result=result,
            explanation=explanation,
            explanation_chart=_explanation_chart(explanation),
            probability_default_percent=prob_pct,
            probability_marker_percent=min(max(prob_pct, 0), 100),
            risk_bands=service.policy_config["risk_bands"],
            threshold_percent=round(result.decision.threshold * 100, 1),
        )

    @app.get("/")
    def root_get():
        """Root URL mirrors the bank analyst view (GET)."""
        if service is None:
            return jsonify({"status": "not-ready", "error": readiness_error}), 503
        return render_template("bank.html", success=False, data={})

    @app.post("/")
    def root_post():
        """Root URL mirrors the bank analyst view (POST)."""
        if service is None:
            return jsonify({"status": "not-ready", "error": readiness_error}), 503
        raw_payload = _form_payload(request.form)
        application, errors = validate_application(raw_payload)
        if errors or application is None:
            return render_template("bank.html", success=False, data=raw_payload, errors=errors), 400
        result = service.predict(application)
        fx = float(service.policy_config.get("fx_pln_per_usd", 1.0))
        explanation = explain_default_prediction(service.artifact, application, fx_pln_per_usd=fx)
        prob_pct = round(result.probability_default * 100, 1)
        return render_template(
            "bank.html",
            success=True,
            data=application,
            result=result,
            explanation=explanation,
            explanation_chart=_explanation_chart(explanation),
            probability_default_percent=prob_pct,
            probability_marker_percent=min(max(prob_pct, 0), 100),
            risk_bands=service.policy_config["risk_bands"],
            threshold_percent=round(result.decision.threshold * 100, 1),
            dsti_bar_percent=min(max(result.policy.indicators["dsti_after_new_loan"], 0), 100),
            decision_probability_percent=(
                None
                if result.decision.probability_default is None
                else round(result.decision.probability_default * 100, 1)
            ),
        )

    return app


# If the module is executed directly, run the app.
if __name__ == "__main__":
    debug = os.environ.get("FLASK_DEBUG", "0") == "1"
    create_app().run(
        debug=debug,
        port=int(os.environ.get("PORT", "5000")),
        use_reloader=False,
    )
