"""Checks for the three-model validation comparison."""

import math
import unittest
from unittest.mock import patch

from scripts import compare_nes2net_validation as comparison


class Nes2NetComparisonTests(unittest.TestCase):
    def setUp(self):
        self.scores = []
        self.archived = []
        for index, source, nes2net, cnn, aasist in (
            (0, "Common Voice", 3.0, 0.1, 1.0),
            (1, "Common Voice", 2.0, 0.9, 2.0),
            (2, "Common Voice", 2.0, 0.2, 5.0),
            (3, "MMS-TTS", 4.0, 0.2, 6.0),
            (4, "MMS-TTS", 1.0, 0.8, 3.0),
        ):
            clip = {
                "sentence_id": str(index), "source": source, "path": f"{index}.wav",
                "sha256": str(index), "label": "njeri" if source == "Common Voice" else "AI",
            }
            self.scores.append({**clip, "nes2net_score_ai": nes2net})
            self.archived.append({
                **clip, "cnn_score_ai": cnn, "aasist_score_ai": aasist,
                "cnn_prediction": comparison.previous.prediction(cnn, comparison.previous.CNN_THRESHOLD),
                "aasist_prediction": comparison.previous.prediction(aasist, comparison.AASIST_THRESHOLD),
            })

    def test_threshold_and_transitions_preserve_the_two_archived_points(self):
        with patch.multiple(comparison.previous, COUNTS={"Common Voice": 3, "MMS-TTS": 2}, FALSE_ALARM_CAP=1):
            paired, summary = comparison.compare(self.scores, self.archived)
        self.assertEqual(summary["cap"]["threshold"], math.nextafter(2.0, math.inf))
        self.assertEqual(summary["cap"]["false_alarms_at_immediately_lower_threshold"], 3)
        for model in ("cnn", "aasist", "nes2net"):
            self.assertEqual(summary["models"][model]["common_voice_false_alarms"], 1)
        for source in ("Common Voice", "MMS-TTS"):
            self.assertEqual(summary["paired_errors"][source]["cnn_errors_corrected"], 1)
            self.assertEqual(summary["paired_errors"][source]["new_nes2net_errors"], 1)
        self.assertEqual(paired[2]["aasist_prediction"], "AI")
        self.assertEqual(paired[2]["nes2net_prediction"], "njeri")

    def test_rejects_a_changed_archive_identity(self):
        self.archived[0]["sha256"] = "different"
        with patch.multiple(comparison.previous, COUNTS={"Common Voice": 3, "MMS-TTS": 2}, FALSE_ALARM_CAP=1):
            with self.assertRaisesRegex(ValueError, "Archive pair mismatch"):
                comparison.compare(self.scores, self.archived)


if __name__ == "__main__":
    unittest.main()
