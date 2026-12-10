from unittest import TestCase

import numpy as np

from scripts.audio_features import HOP_LENGTH
from scripts.baseline_cnn_training import TrainingConfig
from scripts.train_masked_cnn_edge_quiet import draw_edges, protected_bounds, replace_edges


class EdgeQuietTests(TestCase):
    def test_only_edges_change_and_internal_pause_is_identical(self):
        signal = np.full(16000, 1e-5, dtype=np.float32)
        signal[3200:4800] = 0.1
        signal[4800:9600] = 0
        signal[9600:11200] = -0.1
        start, stop = protected_bounds(signal)
        self.assertEqual((start, stop), (1600, 12800))
        changed = replace_edges(signal[start:stop], 0, 640)
        np.testing.assert_array_equal(changed[:-640], signal[start:stop])
        np.testing.assert_array_equal(changed[3200:8000], 0)
        np.testing.assert_array_equal(changed[-640:], 0)

    def test_quiet_and_partial_last_frame_are_kept(self):
        quiet = np.zeros(1601, dtype=np.float32)
        self.assertEqual(protected_bounds(quiet), (0, len(quiet)))
        signal = np.zeros(3201, dtype=np.float32)
        signal[-1] = 0.02
        self.assertEqual(protected_bounds(signal), (1600, len(signal)))

    def test_single_transient_is_protected_even_below_rms_gate(self):
        signal = np.zeros(6400, dtype=np.float32)
        signal[3200] = 0.01
        self.assertEqual(protected_bounds(signal), (1600, 5120))

    def test_draws_reproduce_and_vary_without_using_class_labels(self):
        config = TrainingConfig()
        draws = draw_edges(config, 18, 3)
        np.testing.assert_array_equal(draws, draw_edges(config, 18, 3))
        self.assertEqual(draws.shape, (8, 18, 2))
        self.assertEqual(set(draws.ravel()), {0, HOP_LENGTH, 2 * HOP_LENGTH, 3 * HOP_LENGTH})
        self.assertTrue(np.any(draws != draws[:1], axis=(0, 2)).all())
