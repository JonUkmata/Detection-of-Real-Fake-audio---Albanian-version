"""Check the acoustic proxy and frozen-threshold accounting."""

import unittest

import numpy as np

from scripts.audit_v1_cnn_errors import ENERGY_FRAME, low_energy_fraction, threshold_result


class V1CNNErrorAuditTests(unittest.TestCase):
    def test_low_energy_excludes_padding_and_weights_partial_frames(self):
        loud = np.ones(ENERGY_FRAME)
        quiet = np.full(ENERGY_FRAME // 2, 0.005)
        signal = np.r_[loud, quiet]
        self.assertAlmostEqual(low_energy_fraction(signal), 1 / 3)
        self.assertAlmostEqual(low_energy_fraction(signal / 8), 1 / 3)
        self.assertEqual(low_energy_fraction(loud), 0)

    def test_higher_threshold_accounts_for_all_three_generators(self):
        rows = [
            {"source": source, "score_ai": score}
            for source, score in (("Common Voice", 0.5), ("Common Voice", 0.7),
                                  ("CosyVoice3", 0.8), ("Llafazani", 0.65), ("MMS-TTS", 0.5))
        ]
        base = threshold_result(rows, 0.5)
        high = threshold_result(rows, 0.71)
        self.assertEqual(base["confusion_matrix"], [[0, 2], [0, 3]])
        self.assertEqual(high["confusion_matrix"], [[2, 0], [2, 1]])
        self.assertEqual([high[source] for source in ("CosyVoice3", "Llafazani", "MMS-TTS")], [1, 0, 0])
        self.assertAlmostEqual(high["balanced_accuracy"], 2 / 3)
