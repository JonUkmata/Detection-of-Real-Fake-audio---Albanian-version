from pathlib import Path
from unittest import TestCase

from scripts.baseline_cnn import AudioSample
from scripts.train_masked_cnn_gemini import weights_for


class GeminiMaskedTrainTests(TestCase):
    def test_inverse_frequency_balances_total_class_weight(self):
        samples = [AudioSample(Path(f"fixture/{i}.wav"), "fixture", int(i >= 2)) for i in range(7)]
        weights, policy = weights_for(samples)
        self.assertEqual(policy["weight_per_clip"], {"njeri": 1.75, "AI": 0.7})
        self.assertEqual(policy["total_weight_per_class"], {"njeri": 3.5, "AI": 3.5})
        self.assertEqual(sum(weights[sample.path] for sample in samples if sample.label == 0),
                         sum(weights[sample.path] for sample in samples if sample.label == 1))

    def test_equal_classes_get_unit_weights(self):
        samples = [AudioSample(Path(f"fixture/{i}.wav"), "fixture", i % 2) for i in range(4)]
        weights, policy = weights_for(samples)
        self.assertEqual(set(weights.values()), {1.0})
        self.assertEqual(policy["validation_loss"], "unweighted BCEWithLogitsLoss")
