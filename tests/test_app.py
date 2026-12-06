import unittest
from unittest.mock import patch

import app as app_module
from app import app


class SymptomCheckerApiTests(unittest.TestCase):
    def setUp(self):
        app.config["TESTING"] = True
        self.client = app.test_client()

    def test_homepage_loads(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"HealthTrack AI", response.data)

    def test_empty_symptoms_return_required_validation_message(self):
        for symptoms in ("", "   ", " , ; "):
            with self.subTest(symptoms=repr(symptoms)):
                response = self.client.post(
                    "/api/predict", json={"symptoms": symptoms}
                )
                self.assertEqual(response.status_code, 400)
                self.assertEqual(
                    response.get_json()["error"],
                    "Please enter at least one symptom",
                )

    def test_malformed_json_returns_required_validation_message(self):
        response = self.client.post(
            "/api/predict", data="{", content_type="application/json"
        )
        self.assertEqual(response.status_code, 400)
        self.assertEqual(
            response.get_json()["error"],
            "Request body must be a valid JSON object",
        )

    def test_missing_symptoms_field_returns_required_validation_message(self):
        response = self.client.post("/api/predict", json={})
        self.assertEqual(response.status_code, 400)
        self.assertEqual(
            response.get_json()["error"],
            "Please enter at least one symptom",
        )

    def test_non_object_json_body_is_rejected(self):
        response = self.client.post("/api/predict", json=["fever"])
        self.assertEqual(response.status_code, 400)
        self.assertEqual(
            response.get_json()["error"],
            "Request body must be a valid JSON object",
        )

    def test_invalid_symptom_types_are_rejected(self):
        invalid_values = (123, {"name": "fever"}, ["fever", 123], ["fever", None])
        for symptoms in invalid_values:
            with self.subTest(symptoms=symptoms):
                response = self.client.post(
                    "/api/predict", json={"symptoms": symptoms}
                )
                self.assertEqual(response.status_code, 400)
                self.assertEqual(
                    response.get_json()["error"],
                    "Symptoms must be text or a list of text values",
                )

    def test_supported_http_methods_are_enforced(self):
        api_response = self.client.get("/api/predict")
        self.assertEqual(api_response.status_code, 405)
        self.assertEqual(
            api_response.get_json(),
            {"error": "Method not allowed"},
        )
        self.assertEqual(self.client.post("/").status_code, 405)

    def test_single_symptom_is_accepted(self):
        response = self.client.post("/api/predict", json={"symptoms": "fever"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(response.get_json()["predictions"]), 3)

    def test_string_list_symptom_format_is_accepted(self):
        response = self.client.post(
            "/api/predict", json={"symptoms": ["fever", "chills"]}
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["symptoms"], ["fever", "chills"])

    def test_recognized_symptoms_return_three_ranked_conditions(self):
        response = self.client.post(
            "/api/predict", json={"symptoms": "fever, chills, body aches"}
        )
        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertEqual(set(payload), {"symptoms", "predictions", "disclaimer"})
        predictions = payload["predictions"]
        self.assertEqual(len(predictions), 3)
        self.assertTrue(
            all(
                isinstance(item["confidence"], float)
                and 0 <= item["confidence"] <= 100
                for item in predictions
            )
        )
        self.assertEqual(
            predictions[0]["condition"], "Influenza-like illness"
        )

    def test_assessment_examples_return_ranked_model_predictions(self):
        examples = (
            ("fever, chills, body aches", "Influenza-like illness"),
            ("sneezing, itchy eyes, runny nose", "Seasonal allergies"),
            ("headache, nausea, sensitivity to light", "Migraine"),
            ("stomach pain, vomiting, diarrhea", "Gastroenteritis-like illness"),
            ("cough, sore throat, fever", "Common cold"),
        )
        for symptoms, expected_condition in examples:
            with self.subTest(symptoms=symptoms):
                response = self.client.post(
                    "/api/predict", json={"symptoms": symptoms}
                )
                self.assertEqual(response.status_code, 200)
                predictions = response.get_json()["predictions"]
                self.assertEqual(len(predictions), 3)
                self.assertEqual(predictions[0]["condition"], expected_condition)
                scores = [item["confidence"] for item in predictions]
                self.assertTrue(all(0 <= score <= 100 for score in scores))
                self.assertEqual(scores, sorted(scores, reverse=True))

    def test_punctuation_around_symptoms_is_accepted(self):
        response = self.client.post(
            "/api/predict",
            json={"symptoms": "fever!, chills; body aches."},
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.get_json()["predictions"][0]["condition"],
            "Influenza-like illness",
        )

    def test_unrecognized_symptoms_return_prediction_error(self):
        response = self.client.post(
            "/api/predict", json={"symptoms": "unrecognized symptom"}
        )
        self.assertEqual(response.status_code, 422)
        self.assertEqual(
            response.get_json()["error"],
            "Unable to predict conditions at this time",
        )

    def test_mixed_recognized_and_unrecognized_symptoms_are_not_silently_ignored(self):
        response = self.client.post(
            "/api/predict", json={"symptoms": "fever, unfamiliar symptom"}
        )
        self.assertEqual(response.status_code, 422)
        self.assertEqual(
            response.get_json()["error"],
            "Unable to predict conditions at this time",
        )

    def test_chest_pain_returns_urgent_guidance_instead_of_model_prediction(self):
        response = self.client.post("/api/predict", json={"symptoms": "chest pain"})
        self.assertEqual(response.status_code, 422)
        self.assertIn(
            "call your local emergency number now", response.get_json()["error"]
        )
        self.assertNotIn("predictions", response.get_json())

    def test_chest_tightness_also_returns_urgent_guidance(self):
        response = self.client.post("/api/predict", json={"symptoms": "Chest tightness"})
        self.assertEqual(response.status_code, 422)
        self.assertIn(
            "This demo cannot assess chest pain.", response.get_json()["error"]
        )

    def test_other_emergency_symptoms_return_guidance_instead_of_predictions(self):
        examples = (
            ("shortness of breath", "Trouble breathing can be a medical emergency."),
            ("sudden face drooping", "can be signs of a stroke."),
            ("unresponsive", "Fainting, unresponsiveness, or a seizure"),
            ("throat swelling", "severe allergic reaction"),
            ("uncontrolled bleeding", "Severe or uncontrolled bleeding"),
        )
        for symptom, expected_message in examples:
            with self.subTest(symptom=symptom):
                response = self.client.post(
                    "/api/predict", json={"symptoms": symptom}
                )
                self.assertEqual(response.status_code, 422)
                self.assertIn(expected_message, response.get_json()["error"])
                self.assertNotIn("predictions", response.get_json())

    def test_overlong_symptoms_return_validation_error(self):
        response = self.client.post(
            "/api/predict", json={"symptoms": "a" * 501}
        )
        self.assertEqual(response.status_code, 400)
        self.assertEqual(
            response.get_json()["error"],
            "Please keep your symptoms under 500 characters.",
        )

    def test_model_exception_returns_generic_error_without_details(self):
        with patch.object(
            app_module.condition_model,
            "predict",
            side_effect=RuntimeError("internal model detail"),
        ):
            response = self.client.post("/api/predict", json={"symptoms": "fever"})
        self.assertEqual(response.status_code, 500)
        self.assertEqual(
            response.get_json()["error"],
            "Unable to predict conditions at this time",
        )
        self.assertNotIn(b"internal model detail", response.data)

    def test_missing_model_predictions_return_generic_error(self):
        with patch.object(app_module.condition_model, "predict", return_value=[]):
            response = self.client.post("/api/predict", json={"symptoms": "fever"})
        self.assertEqual(response.status_code, 422)
        self.assertEqual(
            response.get_json()["error"],
            "Unable to predict conditions at this time",
        )

    def test_malformed_model_predictions_are_not_returned_as_success(self):
        malformed = [{"condition": "Possible condition", "confidence": True}] * 3
        with patch.object(
            app_module.condition_model, "predict", return_value=malformed
        ):
            response = self.client.post("/api/predict", json={"symptoms": "fever"})
        self.assertEqual(response.status_code, 422)
        self.assertEqual(
            response.get_json()["error"],
            "Unable to predict conditions at this time",
        )


if __name__ == "__main__":
    unittest.main()
