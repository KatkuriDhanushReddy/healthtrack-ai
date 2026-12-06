import re
from typing import Dict, List

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB


class NoPredictionError(ValueError):
    """Raised when the model cannot map any submitted symptom to its vocabulary."""


TRAINING_EXAMPLES = {
    "Common cold": [
        ["cough", "sore throat", "runny nose"],
        ["nasal congestion", "cough", "sneezing"],
        ["sore throat", "fatigue", "nasal congestion"],
        ["runny nose", "sneezing", "cough"],
    ],
    "Seasonal allergies": [
        ["sneezing", "itchy eyes", "runny nose"],
        ["nasal congestion", "itchy eyes", "sneezing"],
        ["runny nose", "itchy eyes", "cough"],
        ["sneezing", "runny nose", "nasal congestion"],
    ],
    "Influenza-like illness": [
        ["fever", "chills", "body aches", "fatigue"],
        ["fever", "cough", "body aches", "headache"],
        ["chills", "fatigue", "cough", "fever"],
        ["body aches", "headache", "fever", "fatigue"],
    ],
    "Migraine": [
        ["headache", "nausea", "light sensitivity"],
        ["headache", "light sensitivity", "fatigue"],
        ["nausea", "headache", "light sensitivity"],
        ["headache", "nausea", "fatigue"],
    ],
    "Tension headache": [
        ["headache", "neck pain", "stress"],
        ["headache", "neck pain", "fatigue"],
        ["stress", "headache", "fatigue"],
        ["neck pain", "headache", "stress", "fatigue"],
    ],
    "Gastroenteritis-like illness": [
        ["nausea", "vomiting", "diarrhea"],
        ["stomach cramps", "nausea", "diarrhea"],
        ["vomiting", "stomach cramps", "nausea"],
        ["diarrhea", "nausea", "stomach cramps", "fatigue"],
    ],
}

SYMPTOM_ALIASES = {
    "body ache": "body aches",
    "muscle aches": "body aches",
    "muscle ache": "body aches",
    "stuffy nose": "nasal congestion",
    "blocked nose": "nasal congestion",
    "congestion": "nasal congestion",
    "itchy eye": "itchy eyes",
    "sensitivity to light": "light sensitivity",
    "stomach pain": "stomach cramps",
    "stomach cramp": "stomach cramps",
}

KNOWN_SYMPTOMS = {
    symptom
    for examples in TRAINING_EXAMPLES.values()
    for example in examples
    for symptom in example
}
SYMPTOM_ALIASES.update({symptom: symptom for symptom in KNOWN_SYMPTOMS})


class SymptomConditionModel:
    """A small synthetic Multinomial Naive Bayes model for demonstration only."""

    def __init__(self) -> None:
        self._vectorizer = CountVectorizer(binary=True)
        documents: List[str] = []
        labels: List[str] = []
        for condition, examples in TRAINING_EXAMPLES.items():
            documents.extend(" ".join(example) for example in examples)
            labels.extend([condition] * len(examples))

        features = self._vectorizer.fit_transform(documents)
        self._classifier = MultinomialNB()
        self._classifier.fit(features, labels)

    def predict(self, symptoms: List[str]) -> List[Dict[str, object]]:
        recognized = []
        for entry in symptoms:
            normalized = re.sub(r"[^\w\s]+", " ", entry.strip().lower())
            normalized = re.sub(r"\s+", " ", normalized).strip()
            canonical = SYMPTOM_ALIASES.get(normalized)
            if canonical:
                recognized.append(canonical)

        if len(recognized) != len(symptoms):
            raise NoPredictionError("One or more symptoms were not recognized")

        features = self._vectorizer.transform([" ".join(recognized)])
        probabilities = self._classifier.predict_proba(features)[0]
        ranked = sorted(
            zip(self._classifier.classes_, probabilities),
            key=lambda item: item[1],
            reverse=True,
        )[:3]

        return [
            {"condition": condition, "confidence": round(float(score) * 100, 1)}
            for condition, score in ranked
        ]
