import unittest

from symptom_model import TRAINING_EXAMPLES, SymptomConditionModel


class SymptomModelIntegrityTests(unittest.TestCase):
    def test_training_labels_and_symptom_entries_are_valid(self):
        self.assertTrue(TRAINING_EXAMPLES)
        for label, examples in TRAINING_EXAMPLES.items():
            with self.subTest(label=label):
                self.assertIsInstance(label, str)
                self.assertTrue(label.strip())
                self.assertTrue(examples)
                for example in examples:
                    self.assertTrue(example)
                    self.assertTrue(
                        all(
                            isinstance(symptom, str) and symptom.strip()
                            for symptom in example
                        )
                    )

    def test_training_examples_have_no_duplicate_symptom_sets(self):
        combinations = set()
        for examples in TRAINING_EXAMPLES.values():
            for example in examples:
                combination = tuple(
                    sorted(symptom.strip().lower() for symptom in example)
                )
                self.assertNotIn(combination, combinations)
                combinations.add(combination)

    def test_each_label_has_enough_examples_for_three_folds(self):
        self.assertGreaterEqual(
            min(len(examples) for examples in TRAINING_EXAMPLES.values()),
            3,
        )

    def test_prediction_order_and_scores_are_deterministic(self):
        model = SymptomConditionModel()
        symptoms = ["fever", "chills", "body aches"]
        first = model.predict(symptoms)
        second = model.predict(symptoms)

        self.assertEqual(first, second)
        self.assertEqual(len(first), 3)
        scores = [prediction["confidence"] for prediction in first]
        self.assertTrue(all(0 <= score <= 100 for score in scores))
        self.assertEqual(scores, sorted(scores, reverse=True))


if __name__ == "__main__":
    unittest.main()
