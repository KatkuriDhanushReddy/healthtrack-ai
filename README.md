# HealthTrack AI — Patient Symptom Checker

A small educational symptom-checker web app. Enter comma-separated symptoms to see three possible condition labels and their model scores. Results are generated from a tiny, synthetic dataset and are **not medical advice, a diagnosis, or a measure of clinical likelihood**. Do not use the app for emergencies.

## Features

- Validate required symptom input and accept comma- or semicolon-separated symptoms.
- Rank three mock condition labels using a trained scikit-learn classifier.
- Display model scores with an explicit non-diagnostic disclaimer.
- Show safety guidance for selected urgent symptom phrases rather than model guesses.
- Download valid results as a JSON file.

## Technology and architecture

- **Backend:** Python 3 and Flask serve the page and the `POST /api/predict` JSON endpoint.
- **Model:** scikit-learn `CountVectorizer` and `MultinomialNB`, trained from the synthetic examples in `symptom_model.py`.
- **Frontend:** Jinja2 HTML template, plain JavaScript for input/API/results/download behavior, and CSS for responsive styling.
- **Request flow:** the browser validates input and posts it to Flask; Flask validates and checks urgent terms; the model normalizes known symptoms, predicts the top three labels, and returns JSON for the page to render. Inputs are not stored.

## Run locally

Requires Python 3.10 or later.

### Windows PowerShell

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python app.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000).

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py
```

The app trains its small model from the in-code mock examples at startup; it does not call an external API or persist submitted symptoms.

## Use the app

1. Enter one or more comma-separated symptoms, or select an example.
2. Select **Explore possible causes**. Empty input shows `Please enter at least one symptom`. Unrecognized symptoms show `Unable to predict conditions at this time`. Chest symptoms and other urgent warning signs (such as trouble breathing, stroke signs, seizures/unresponsiveness, severe allergic reactions, or severe bleeding) show safety guidance instead of model guesses.
3. Review the three ranked suggestions and their model scores. **Save results** downloads `healthtrack-symptom-results.json`, containing the saved timestamp, entered symptoms, predicted labels and scores, and disclaimer.

Example inputs and top-ranked outputs:

| Input | Example top-ranked label |
|---|---|
| `fever, chills, body aches` | Influenza-like illness |
| `sneezing, itchy eyes, runny nose` | Seasonal allergies |
| `headache, nausea, sensitivity to light` | Migraine |
| `stomach pain, vomiting, diarrhea` | Gastroenteritis-like illness |
| `cough, sore throat, fever` | Common cold |

Example model output for `fever, chills, body aches` (scores can vary if the training data or library versions change):

```json
[
  {"condition": "Influenza-like illness", "confidence": 97.4},
  {"condition": "Migraine", "confidence": 0.7},
  {"condition": "Gastroenteritis-like illness", "confidence": 0.5}
]
```

These are the classifier's normalized scores across six mock labels; only the top three are shown, so the displayed values need not sum to 100%. They are not calibrated probabilities that a person has a condition. Results may be misleading for real symptoms; contact a healthcare professional for advice, and seek urgent care for severe or rapidly worsening symptoms.

## Model, training, and evaluation

- `symptom_model.py` contains a small, hand-written synthetic dataset: four symptom combinations for five labels and three for migraine (23 total). No patient records or external health data are used.
- At application startup, the symptom combinations are converted to binary unigram features with scikit-learn's `CountVectorizer`; a `MultinomialNB` classifier is fit to those features and labels.
- Input is normalized against a small vocabulary and alias map. If any submitted item is not recognized, the model raises a prediction error rather than silently ignoring part of the user's input.
- Chest pain, pressure, and tightness are intercepted before prediction. The synthetic classifier must not offer guesses for a potentially urgent symptom; the app instead advises seeking professional or emergency care based on severity.
- Other high-risk symptom phrases—trouble breathing, possible stroke signs, fainting/unresponsiveness/seizure, severe allergic reactions, and severe bleeding—also bypass the classifier and display emergency-care guidance.
- The result page shows the top three labels, ranked by `predict_proba`. The examples and model are intentionally small for demonstration—not suitable for medical use.
- Run `python evaluate_model.py` for reproducible stratified three-fold cross-validation over the mock examples (`shuffle=True`, `random_state=42`, accuracy scoring). The script reports sample-weighted accuracy across folds because fold sizes differ. The current run reports 87.0% sample-weighted accuracy (fold scores: 87.5%, 87.5%, and 85.7%); this is only a pipeline smoke check, not real-world accuracy or safety.

## Known limitations

- The training set contains only 23 synthetic combinations. Five labels have four examples and migraine has three; cross-validation on it is not evidence of clinical accuracy.
- Examples are hand-written and share symptom patterns. An exact duplicate was removed before evaluation; there is no independent real-world holdout set, so cross-validation accuracy may still be optimistic.
- The model recognizes a small explicit symptom vocabulary and aliases. Unrecognized entries are rejected instead of silently omitted.
- Urgent symptom detection uses a small set of text patterns and is not comprehensive or a substitute for emergency triage.
- Scores are uncalibrated model outputs, and the app is an assessment demo only—not for clinical or production use.
- Flask's built-in server is for local development. Use a properly configured production WSGI server only for non-clinical hosting.

## Tests

```powershell
python -m unittest discover -s tests -v
```

The API tests cover the home page, HTTP method restrictions, empty, missing, malformed, and incorrectly typed input, all five documented examples, punctuation and aliases, ranked three-result output, unknown and mixed symptoms, urgent-symptom safety handling, model exceptions, malformed or missing predictions, and overlong input. Browser checks also cover result updates, stale-result clearing, download JSON contents, malformed responses, server errors, and network failures.

## Key decisions

- Flask keeps the server and JSON API small and easy to run locally.
- Model training uses transparent scikit-learn components and a bundled mock dataset, so no model download, credentials, or network service is needed.
- Symptom input is not stored. Saving results is a browser-side JSON download.
- Confidence is presented as a model score and accompanied by explicit limitations to avoid implying a diagnosis.

## AI usage

GitHub Copilot (Copilot SDK in VS Code) assisted with the initial application structure, UI styling, model and API implementation, tests, and this README. I reviewed and edited the generated work, checked that the API validates inputs and returns the required output/error shapes, and ran the automated tests and mock-data evaluation. The model data and its output are synthetic; neither the model nor AI-generated suggestions have been clinically validated.
