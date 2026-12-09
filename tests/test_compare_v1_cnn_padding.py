"""Regression checks for the padding intervention and flip accounting."""

import unittest

import numpy as np

from scripts.audio_features import N_MELS, pad_log_mels
from scripts.audit_v1_cnn_errors import EXPECTED_COUNTS
from scripts.compare_v1_cnn_padding import BASE_FRAMES, LONG_FRAMES, checked_long_padding, compare_by_source


class V1CNNPaddingTests(unittest.TestCase):
    def test_extra_frames_are_only_normalized_floor_and_prefix_must_match(self):
        spectrograms = [np.full((N_MELS, 15), -33.5, dtype=np.float32)]
        baseline = pad_log_mels(spectrograms, frames=BASE_FRAMES)
        extended = checked_long_padding(spectrograms, baseline)
        self.assertEqual(extended.shape[-1], LONG_FRAMES)
        np.testing.assert_array_equal(extended[..., :BASE_FRAMES], baseline)
        self.assertTrue(np.all(extended[..., BASE_FRAMES:] == -1.0))
        baseline[0, 0, 0, 0] = 0
        with self.assertRaisesRegex(ValueError, "differ bitwise"):
            checked_long_padding(spectrograms, baseline)

    def test_flip_counts_use_baseline_as_the_direction_origin(self):
        rows = []
        for source in EXPECTED_COUNTS:
            rows.extend([
                {"source": source, "prediction_1337": "AI", "prediction_1601": "njeri",
                 "delta_probability": -0.4},
                {"source": source, "prediction_1337": "AI", "prediction_1601": "AI",
                 "delta_probability": -0.1},
            ])
        stats = compare_by_source(rows)
        self.assertEqual(stats["All"]["ai_to_njeri"], 4)
        self.assertEqual(stats["All"]["njeri_to_ai"], 0)
        self.assertEqual(stats["MMS-TTS"]["flagged_ai_1337"], 2)
        self.assertEqual(stats["MMS-TTS"]["flagged_ai_1601"], 1)
