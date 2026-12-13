import unittest
from unittest.mock import patch

from scripts import compare_band_stats_test173 as comparison


class SavedPairedPredictionsTest(unittest.TestCase):
    def setUp(self):
        self.rows = [
            {"clip_index": 11, "pair_index": 6, "sentence_id": "a", "label": "njeri", "source": "Common Voice"},
            {"clip_index": 12, "pair_index": 6, "sentence_id": "a", "label": "AI", "source": "MMS-TTS"},
        ]
        self.reference = [{"score_ai": 0.5, "prediction": "AI"}, {"score_ai": 0.3, "prediction": "njeri"}]
        self.paired = [
            {**self.rows[0], "application_score_ai": 0.5, "candidate_score_ai": 0.1,
             "predictions": {"application": "AI", "main": "njeri", "fewer_alarms": "njeri"}},
            {**self.rows[1], "application_score_ai": 0.3, "candidate_score_ai": comparison.THRESHOLDS["main"],
             "predictions": {"application": "njeri", "main": "AI", "fewer_alarms": "njeri"}},
        ]

    def test_recounts_both_decisions_from_the_same_score_at_the_inclusive_boundary(self):
        with patch.object(comparison, "read_jsonl", return_value=self.paired):
            points = comparison.verify_saved(self.rows, self.reference)
        self.assertEqual(points["application"]["confusion_matrix"], [[0, 1], [1, 0]])
        self.assertEqual(points["main"]["confusion_matrix"], [[1, 0], [0, 1]])
        self.assertEqual(points["fewer_alarms"]["confusion_matrix"], [[1, 0], [1, 0]])
        self.assertEqual(points["main"]["human_transitions_vs_application"]["corrected"], 1)

    def test_rejects_mismatched_pair_identity_or_changed_decision(self):
        for changes, message in (
            ({"pair_index": 7}, "Saved clip ID"),
            ({"predictions": {**self.paired[1]["predictions"], "main": "njeri"}}, "Saved decision differs"),
        ):
            with self.subTest(changes=changes):
                altered = [self.paired[0], {**self.paired[1], **changes}]
                with patch.object(comparison, "read_jsonl", return_value=altered):
                    with self.assertRaisesRegex(ValueError, message):
                        comparison.verify_saved(self.rows, self.reference)


if __name__ == "__main__":
    unittest.main()
