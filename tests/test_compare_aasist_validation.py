"""Verify the paired validation accounting on a small labeled fixture."""

import math
import unittest
from unittest.mock import patch

from scripts import compare_aasist_validation as comparison


class AasistComparisonTests(unittest.TestCase):
    def setUp(self):
        self.counts = {"Common Voice": 3, "MMS-TTS": 2}
        fixture = [
            ("Common Voice", 4.0, 0.2, "njeri"),
            ("Common Voice", 2.0, 0.8, "AI"),
            ("Common Voice", 2.0, 0.1, "njeri"),
            ("MMS-TTS", 3.0, 0.15, "njeri"),
            ("MMS-TTS", 1.0, 0.9, "AI"),
        ]
        self.aasist = []
        self.archived = []
        for index, (source, aasist_score, cnn_score, cnn_prediction) in enumerate(fixture):
            clip = {
                "sentence_id": str(index), "source": source, "path": f"{index}.wav",
                "sha256": str(index), "label": "njeri" if source == "Common Voice" else "AI",
            }
            self.aasist.append({**clip, "aasist_score_ai": aasist_score})
            self.archived.append({**clip, "score_ai": cnn_score, "prediction": cnn_prediction})

    def test_pairs_keep_error_transitions_and_use_lowest_binary64_threshold(self):
        with patch.multiple(comparison, COUNTS=self.counts, FALSE_ALARM_CAP=1):
            rows, report = comparison.pair_predictions(self.aasist, self.archived)
        self.assertEqual(report["aasist"]["threshold"], math.nextafter(2.0, math.inf))
        self.assertEqual(report["cap"]["false_alarms_at_immediately_lower_threshold"], 3)
        self.assertEqual(report["aasist"]["common_voice_false_alarms"], 1)
        for source in self.counts:
            self.assertEqual(report["paired_errors"][source]["cnn_errors_corrected"], 1)
            self.assertEqual(report["paired_errors"][source]["new_aasist_errors"], 1)
        self.assertEqual([row["aasist_prediction"] for row in rows], ["AI", "njeri", "njeri", "AI", "njeri"])

    def test_pairing_rejects_a_changed_audio_hash(self):
        self.archived[0]["sha256"] = "different"
        with patch.multiple(comparison, COUNTS=self.counts, FALSE_ALARM_CAP=1):
            with self.assertRaisesRegex(ValueError, "Pair mismatch"):
                comparison.pair_predictions(self.aasist, self.archived)


if __name__ == "__main__":
    unittest.main()
