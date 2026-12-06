import re
from math import isfinite

from flask import Flask, jsonify, render_template, request

from symptom_model import NoPredictionError, SymptomConditionModel

app = Flask(__name__)
condition_model = SymptomConditionModel()
CHEST_PAIN_PATTERN = re.compile(
    r"\b(chest pains?|pain in (?:the )?chest|chest (?:pressure|tightness|discomfort))\b",
    re.IGNORECASE,
)
CHEST_PAIN_MESSAGE = (
    "Chest pain can be serious. If it is new, severe, worsening, or comes with "
    "trouble breathing, sweating, fainting, or nausea, call your local emergency "
    "number now. Otherwise, contact a healthcare professional promptly. This "
    "demo cannot assess chest pain."
)
URGENT_SYMPTOM_RULES = (
    (
        re.compile(
            r"\b(shortness of breath|trouble breathing|difficulty breathing|"
            r"cannot breathe|can't breathe)\b",
            re.IGNORECASE,
        ),
        "Trouble breathing can be a medical emergency. Call your local emergency "
        "number now; do not wait for an AI result. This demo cannot assess "
        "emergency symptoms.",
    ),
    (
        re.compile(
            r"\b(face droop(?:ing)?|facial droop(?:ing)?|sudden weakness|"
            r"weakness on (?:one|the left|the right) side|slurred speech|"
            r"trouble speaking|difficulty speaking)\b",
            re.IGNORECASE,
        ),
        "Sudden face drooping, weakness, or speech trouble can be signs of a "
        "stroke. Call your local emergency number now; do not wait for an AI "
        "result. This demo cannot assess emergency symptoms.",
    ),
    (
        re.compile(
            r"\b(fainting|fainted|passed out|unresponsive|unconscious|seizure)\b",
            re.IGNORECASE,
        ),
        "Fainting, unresponsiveness, or a seizure can be a medical emergency. "
        "Call your local emergency number now, especially if the person is not "
        "fully awake or recovering. This demo cannot assess emergency symptoms.",
    ),
    (
        re.compile(
            r"\b(anaphylaxis|severe allergic reaction|throat swelling|"
            r"tongue swelling|face swelling)\b",
            re.IGNORECASE,
        ),
        "A severe allergic reaction or swelling of the face, tongue, or throat "
        "can be a medical emergency. Call your local emergency number now; do "
        "not wait for an AI result. This demo cannot assess emergency symptoms.",
    ),
    (
        re.compile(
            r"\b(severe bleeding|heavy bleeding|bleeding heavily|"
            r"uncontrolled bleeding|bleeding that (?:won't|will not) stop)\b",
            re.IGNORECASE,
        ),
        "Severe or uncontrolled bleeding can be a medical emergency. Call your "
        "local emergency number now; do not wait for an AI result. This demo "
        "cannot assess emergency symptoms.",
    ),
)


def _is_valid_prediction(prediction):
    if not isinstance(prediction, dict):
        return False

    condition = prediction.get("condition")
    confidence = prediction.get("confidence")
    return (
        isinstance(condition, str)
        and bool(condition.strip())
        and isinstance(confidence, (int, float))
        and not isinstance(confidence, bool)
        and isfinite(confidence)
        and 0 <= confidence <= 100
    )


@app.get("/")
def home():
    return render_template("index.html")


@app.errorhandler(405)
def method_not_allowed(error):
    if request.path.startswith("/api/"):
        return jsonify(error="Method not allowed"), 405
    return error.get_response()


@app.post("/api/predict")
def predict():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify(error="Request body must be a valid JSON object"), 400

    symptoms = payload.get("symptoms")
    if symptoms is None:
        return jsonify(error="Please enter at least one symptom"), 400
    if isinstance(symptoms, str):
        symptom_entries = symptoms.replace(";", ",").split(",")
    elif isinstance(symptoms, list):
        if any(not isinstance(entry, str) for entry in symptoms):
            return (
                jsonify(error="Symptoms must be text or a list of text values"),
                400,
            )
        symptom_entries = symptoms
    else:
        return (
            jsonify(error="Symptoms must be text or a list of text values"),
            400,
        )

    symptom_entries = [
        entry.strip()
        for entry in symptom_entries
        if isinstance(entry, str) and entry.strip()
    ]
    if not symptom_entries:
        return jsonify(error="Please enter at least one symptom"), 400
    if sum(len(entry) for entry in symptom_entries) > 500:
        return jsonify(error="Please keep your symptoms under 500 characters."), 400

    if any(CHEST_PAIN_PATTERN.search(entry) for entry in symptom_entries):
        return jsonify(error=CHEST_PAIN_MESSAGE), 422

    for pattern, message in URGENT_SYMPTOM_RULES:
        if any(pattern.search(entry) for entry in symptom_entries):
            return jsonify(error=message), 422

    try:
        predictions = condition_model.predict(symptom_entries)
    except NoPredictionError:
        return jsonify(error="Unable to predict conditions at this time"), 422
    except Exception:
        app.logger.exception("Model prediction failed")
        return jsonify(error="Unable to predict conditions at this time"), 500

    if (
        not isinstance(predictions, list)
        or len(predictions) < 3
        or not all(_is_valid_prediction(item) for item in predictions)
    ):
        return jsonify(error="Unable to predict conditions at this time"), 422

    return jsonify(
        symptoms=symptom_entries,
        predictions=predictions,
        disclaimer=(
            "These AI-generated suggestions are for education only and are not "
            "a diagnosis. A healthcare professional can assess your symptoms."
        ),
    )


if __name__ == "__main__":
    app.run(debug=False)
