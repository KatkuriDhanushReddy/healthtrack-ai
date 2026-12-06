import unittest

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
        response = self.client.post("/api/predict", json={"symptoms": " , ; "})
        self.assertEqual(response.status_code, 400)
        self.assertEqual(
            response.get_json()["error"], "Please enter at least one symptom"
        )

    def test_recognized_symptoms_return_three_ranked_conditions(self):
        response = self.client.post(
            "/api/predict", json={"symptoms": "fever, chills, body aches"}
        )
        self.assertEqual(response.status_code, 200)
        predictions = response.get_json()["predictions"]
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


if __name__ == "__main__":
    unittest.main()
