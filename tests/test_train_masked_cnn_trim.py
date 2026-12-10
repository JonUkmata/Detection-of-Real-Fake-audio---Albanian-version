from unittest import TestCase

import numpy as np

from scripts.train_masked_cnn_trim import trim_edges


class TrimEdgesTests(TestCase):
    def test_trim_retains_contiguous_audio_and_internal_pause(self):
        original = np.full(16000, 1e-5, dtype=np.float32)
        original[3200:4800] = 0.1
        original[4800:9600] = 0
        original[9600:11200] = -0.1
        before = original.copy()

        trimmed, start, stop = trim_edges(original)

        self.assertEqual((start, stop), (1600, 12800))
        np.testing.assert_array_equal(trimmed, before[start:stop])
        np.testing.assert_array_equal(trimmed[3200:8000], 0)
        np.testing.assert_array_equal(original, before)

    def test_audio_with_no_detected_activity_is_kept_whole(self):
        audio = np.full(1601, 1e-5, dtype=np.float32)
        trimmed, start, stop = trim_edges(audio)
        self.assertEqual((start, stop), (0, len(audio)))
        np.testing.assert_array_equal(trimmed, audio)
