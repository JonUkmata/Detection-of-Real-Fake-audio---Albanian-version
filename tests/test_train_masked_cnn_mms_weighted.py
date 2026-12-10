from pathlib import Path
from unittest import TestCase

from scripts.baseline_cnn import AudioSample
from scripts.train_masked_cnn_mms_weighted import mms_weights, scores_at_false_alarm_cap


class MmsWeightedTrainTests(TestCase):
    def test_doubles_mms_weight_with_control_class_totals(self):
        samples = [AudioSample(Path(f"{i}.wav"), source, int(source != "Common Voice"))
                   for i, source in enumerate(("Common Voice", "Common Voice", "MMS-TTS", "MMS-TTS",
                                               "CosyVoice3", "Llafazani", "Gemini"))]
        weights, policy = mms_weights(samples)
        self.assertEqual(policy["total_weight_per_class"], {"njeri": 3.5, "AI": 3.5})
        self.assertEqual(policy["weight_per_clip"], {"njeri": 1.75, "MMS-TTS": 1.0, "other_AI": 0.5})
        self.assertEqual([weights[sample.path] for sample in samples], [1.75, 1.75, 1.0, 1.0, 0.5, 0.5, 0.5])

    def test_cap_excludes_all_ties_at_the_boundary(self):
        scores = [
            ("Common Voice", 0.8), ("Common Voice", 0.8), ("Common Voice", 0.1),
            ("MMS-TTS", 0.81), ("CosyVoice3", 0.8),
        ]
        report = scores_at_false_alarm_cap([{"source": source, "score_ai": score} for source, score in scores], 1)
        self.assertGreater(report["threshold"], 0.8)
        self.assertEqual(report["false_alarms_at_immediately_lower_threshold"], 2)
        self.assertEqual(report["common_voice_false_alarms"], 0)
        self.assertEqual(report["balanced_accuracy"], 0.75)
        self.assertEqual(report["recall_by_generator"]["MMS-TTS"]["detected"], 1)
        self.assertEqual(report["recall_by_generator"]["CosyVoice3"]["detected"], 0)
