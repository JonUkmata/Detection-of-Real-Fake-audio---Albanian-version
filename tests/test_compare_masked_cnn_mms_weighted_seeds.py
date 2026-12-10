from unittest import TestCase

from scripts.compare_masked_cnn_mms_weighted_seeds import summarize


class MmsWeightedSeedComparisonTests(TestCase):
    def test_means_use_the_within_seed_weighted_minus_control_differences(self):
        def arm(mms, balanced):
            return {"at_cap65": {"common_voice_false_alarms": 65, "balanced_accuracy": balanced,
                                 "recall_by_generator": {"MMS-TTS": {"detected": mms, "recall": mms / 150},
                                                         "CosyVoice3": {"recall": 0.9},
                                                         "Llafazani": {"recall": 0.98}}}}

        summary = summarize([
            {"seed": 43, "arms": {"control": arm(71, 0.81), "mms_weighted": arm(76, 0.82)}},
            {"seed": 44, "arms": {"control": arm(80, 0.83), "mms_weighted": arm(78, 0.83)}},
        ])
        self.assertEqual([row["seed"] for row in summary["differences_by_seed"]], [43, 44])
        self.assertEqual([row["mms_tts_detected"] for row in summary["differences_by_seed"]], [5, -2])
        self.assertEqual(summary["mean_difference"]["mms_tts_detected"], 1.5)
        self.assertAlmostEqual(summary["mean_difference"]["balanced_accuracy"], 0.005)
        self.assertEqual(summary["mean_by_arm"]["control"]["mms_tts_detected"], 75.5)
        self.assertEqual(summary["mean_by_arm"]["mms_weighted"]["mms_tts_detected"], 77)
