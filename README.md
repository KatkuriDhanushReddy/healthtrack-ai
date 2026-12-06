# HealthTrack AI — Patient Symptom Checker

A small educational symptom-checker web app. Enter comma-separated symptoms to see three possible condition labels and their model scores. Results are generated from a tiny, synthetic dataset and are **not medical advice, a diagnosis, or a measure of clinical likelihood**. Do not use the app for emergencies.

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
3. Review the three ranked suggestions and their model scores. **Save results** downloads a JSON copy to your device.

Example input:

```text
fever, chills, body aches
```

Example output (scores can vary if the mock training examples change):

```json
[
  {"condition": "Influenza-like illness", "confidence": 97.5},
  {"condition": "Migraine", "confidence": 0.6},
  {"condition": "Gastroenteritis-like illness", "confidence": 0.5}
]
```

The percentages are the classifier's normalized scores across its six mock labels. They are not calibrated probabilities that a person has a condition. Results may be misleading for real symptoms; contact a healthcare professional for advice, and seek urgent care for severe or rapidly worsening symptoms.

## Model, training, and evaluation

- `symptom_model.py` contains a small, hand-written synthetic dataset: four symptom combinations for each of six broad labels. No patient records or external health data are used.
- At application startup, the symptom combinations are converted to binary unigram features with scikit-learn's `CountVectorizer`; a `MultinomialNB` classifier is fit to those features and labels.
- Input is normalized against a small vocabulary and alias map. If no submitted item is recognized, the model raises a prediction error and the API returns a clear message instead of presenting meaningless output.
- Chest pain, pressure, and tightness are intercepted before prediction. The synthetic classifier must not offer guesses for a potentially urgent symptom; the app instead advises seeking professional or emergency care based on severity.
- Other high-risk symptom phrases—trouble breathing, possible stroke signs, fainting/unresponsiveness/seizure, severe allergic reactions, and severe bleeding—also bypass the classifier and display emergency-care guidance.
- The result page shows the top three labels, ranked by `predict_proba`. The examples and model are intentionally small for demonstration—not suitable for medical use.
- Run `python evaluate_model.py` for reproducible stratified four-fold cross-validation over the mock examples. The dataset is tiny and deliberately synthetic, so this score only checks that the training pipeline behaves; it does not establish real-world accuracy or safety.

## Tests

```powershell
python -m unittest discover -s tests -v
```

The API tests cover the home page, required-input validation, ranked three-result output, unsupported symptoms, urgent-symptom safety handling, and overlong input.

## Key decisions

- Flask keeps the server and JSON API small and easy to run locally.
- Model training uses transparent scikit-learn components and a bundled mock dataset, so no model download, credentials, or network service is needed.
- Symptom input is not stored. Saving results is a browser-side JSON download.
- Confidence is presented as a model score and accompanied by explicit limitations to avoid implying a diagnosis.

## AI usage

GitHub Copilot (Copilot SDK in VS Code) assisted with the initial application structure, UI styling, model and API implementation, tests, and this README. I reviewed and edited the generated work, checked that the API validates inputs and returns the required output/error shapes, and ran the automated tests and mock-data evaluation. The model data and its output are synthetic; neither the model nor AI-generated suggestions have been clinically validated.
