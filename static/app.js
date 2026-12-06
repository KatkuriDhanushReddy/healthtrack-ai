const form = document.querySelector("#symptom-form");
const symptomsField = document.querySelector("#symptoms");
const formError = document.querySelector("#form-error");
const submitButton = document.querySelector("#submit-button");
const resultSection = document.querySelector("#results");
const predictionList = document.querySelector("#prediction-list");
const saveButton = document.querySelector("#save-button");
const characterCount = document.querySelector("#character-count");

let latestResult = null;

function showError(message) {
  formError.textContent = message;
  formError.hidden = false;
  symptomsField.setAttribute("aria-invalid", "true");
}

function clearError() {
  formError.textContent = "";
  formError.hidden = true;
  symptomsField.removeAttribute("aria-invalid");
}

function isValidPredictionResponse(result) {
  return (
    result &&
    Array.isArray(result.symptoms) &&
    result.symptoms.length > 0 &&
    Array.isArray(result.predictions) &&
    result.predictions.length >= 3 &&
    result.predictions.every(
      (prediction) =>
        prediction &&
        typeof prediction.condition === "string" &&
        prediction.condition.trim() &&
        typeof prediction.confidence === "number" &&
        Number.isFinite(prediction.confidence) &&
        prediction.confidence >= 0 &&
        prediction.confidence <= 100,
    ) &&
    typeof result.disclaimer === "string"
  );
}

function renderPredictions(result) {
  predictionList.replaceChildren();
  result.predictions.forEach((prediction, index) => {
    const card = document.createElement("article");
    card.className = "prediction-card";

    const rank = document.createElement("span");
    rank.className = "prediction-rank";
    rank.textContent = String(index + 1).padStart(2, "0");

    const details = document.createElement("div");
    details.className = "prediction-details";
    const name = document.createElement("h3");
    name.textContent = prediction.condition;
    const description = document.createElement("p");
    description.textContent = "A pattern matched by the demo model";
    details.append(name, description);

    const confidence = document.createElement("div");
    confidence.className = "confidence";
    const score = document.createElement("span");
    score.className = "confidence-score";
    score.textContent = `${prediction.confidence}%`;
    const label = document.createElement("span");
    label.className = "confidence-label";
    label.textContent = "model score";
    confidence.append(score, label);

    const meter = document.createElement("div");
    meter.className = "confidence-meter";
    meter.setAttribute("role", "meter");
    meter.setAttribute("aria-label", `${prediction.condition} model score`);
    meter.setAttribute("aria-valuemin", "0");
    meter.setAttribute("aria-valuemax", "100");
    meter.setAttribute("aria-valuenow", String(prediction.confidence));
    const fill = document.createElement("span");
    fill.style.width = `${Math.max(0, Math.min(100, prediction.confidence))}%`;
    meter.append(fill);

    card.append(rank, details, confidence);
    card.append(meter);
    predictionList.append(card);
  });

  document.querySelector("#results-summary").textContent =
    `Based on: ${result.symptoms.join(", ")}`;
  document.querySelector("#results-disclaimer").textContent = result.disclaimer;
  resultSection.hidden = false;
  resultSection.scrollIntoView({ behavior: "smooth", block: "start" });
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  clearError();
  resultSection.hidden = true;
  latestResult = null;
  predictionList.replaceChildren();

  const symptoms = symptomsField.value.trim();
  if (!symptoms) {
    showError("Please enter at least one symptom");
    symptomsField.focus();
    return;
  }
  if (symptoms.length > 500) {
    showError("Please keep your symptoms under 500 characters.");
    symptomsField.focus();
    return;
  }

  submitButton.disabled = true;
  submitButton.querySelector("span:first-child").textContent = "Checking symptoms...";
  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ symptoms }),
    });
    const data = await response.json();
    if (!response.ok) {
      const message =
        data && typeof data.error === "string"
          ? data.error
          : "Unable to predict conditions at this time";
      showError(message);
      return;
    }
    if (!isValidPredictionResponse(data)) {
      showError("Unable to predict conditions at this time");
      return;
    }

    latestResult = data;
    renderPredictions(data);
  } catch (error) {
    console.error("Prediction request failed:", error);
    showError("Unable to predict conditions at this time");
  } finally {
    submitButton.disabled = false;
    submitButton.querySelector("span:first-child").textContent = "Explore possible causes";
  }
});

symptomsField.addEventListener("input", () => {
  characterCount.textContent = `${symptomsField.value.length} / 500`;
  if (!formError.hidden) clearError();
});

document.querySelectorAll(".example-chip").forEach((button) => {
  button.addEventListener("click", () => {
    symptomsField.value = button.dataset.symptoms;
    symptomsField.dispatchEvent(new Event("input"));
    symptomsField.focus();
  });
});

saveButton.addEventListener("click", () => {
  if (!isValidPredictionResponse(latestResult)) return;
  const saved = {
    savedAt: new Date().toISOString(),
    symptoms: latestResult.symptoms,
    predictions: latestResult.predictions,
    disclaimer: latestResult.disclaimer,
  };
  const link = document.createElement("a");
  link.href = URL.createObjectURL(
    new Blob([JSON.stringify(saved, null, 2)], { type: "application/json" }),
  );
  link.download = "healthtrack-symptom-results.json";
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
});
