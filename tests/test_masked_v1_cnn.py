from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import torch

from scripts.audio_features import N_MELS
from scripts.baseline_cnn import AudioSample
from scripts.baseline_cnn_training import _make_batches
from scripts.compare_masked_v1_cnn_seeds import SOURCE_METRICS, summarize
from scripts.masked_v1_cnn import MaskedAveragePool, MaskedSmallCNN


class MaskedCNNTests(unittest.TestCase):
    def test_batches_keep_decoded_frame_counts_in_requested_order(self):
        samples = [AudioSample(Path("a.wav"), "Common Voice", 0),
                   AudioSample(Path("b.wav"), "MMS-TTS", 1)]
        mels = [np.zeros((N_MELS, length), dtype=np.float32) for length in (3, 6)]
        cache = {}
        with patch("scripts.baseline_cnn_training.load_mono_16khz", return_value=(None, 16000)), patch(
            "scripts.baseline_cnn_training.log_mel", side_effect=mels,
        ) as extract_mel:
            _, baseline_batches = _make_batches(samples, 7, 2, mel_cache=cache)
            _, masked_batches = _make_batches(samples, 7, 2, include_lengths=True, mel_cache=cache)
        self.assertEqual(extract_mel.call_count, len(samples))
        order = torch.tensor([1, 0])
        features, labels, lengths = next(masked_batches(order))
        baseline_features, baseline_labels = next(baseline_batches(order))
        self.assertTrue(torch.equal(features, baseline_features))
        self.assertTrue(torch.equal(labels, baseline_labels))
        self.assertEqual(lengths.tolist(), [6, 3])
        self.assertEqual(labels.tolist(), [1, 0])
        self.assertTrue(torch.all(features[1, ..., 3:] == -1))

    def test_masked_mean_excludes_padding_per_clip_and_averages_over_frequency(self):
        features = torch.tensor([[[[1., 3., 99.], [5., 7., 99.]]],
                                 [[[2., 99., 99.], [6., 99., 99.]]]])
        result = MaskedAveragePool()(features, torch.tensor([2, 1]))
        torch.testing.assert_close(result, torch.full((2, 1, 1, 1), 4.0))

    def test_boundary_mask_prevents_padding_from_reaching_valid_conv2_positions(self):
        model = MaskedSmallCNN(mask_before_second=False).eval()
        base = torch.full((2, 1, 8, 7), -1.)
        base[0, ..., :6] = 1.
        base[1, ..., :3] = 1.
        longer = torch.nn.functional.pad(base, (0, 4), value=-1.)
        lengths = torch.tensor([6, 3])
        with torch.inference_mode():
            for index in (0, 3, 7):
                model[index].weight.fill_(0.01)
                model[index].bias.fill_(0.8)
            self.assertGreater(abs(float(model(base, lengths)[0] - model(longer, lengths)[0])), 1e-5)
            model.mask_before_second = True
            torch.testing.assert_close(model(base, lengths), model(longer, lengths), rtol=0, atol=1e-6)

    def test_seed_summary_reports_paired_sample_standard_deviations(self):
        reports = []
        for seed, increment in zip((42, 43, 44), (0, 1, 2), strict=True):
            baseline = {"balanced_accuracy": 0.5, **dict.fromkeys(SOURCE_METRICS, 10)}
            masked = {"balanced_accuracy": 0.5 + increment / 100,
                      **{metric: 10 - increment for metric in SOURCE_METRICS}}
            reports.append({"seed": seed, "arms": {"baseline": {"metrics_1337": baseline},
                                                  "masked": {"metrics_1337": masked}}})
        deltas, summary = summarize(reports)
        self.assertEqual(deltas["44"]["human_false_positives"], -2)
        self.assertEqual(summary["human_false_positives"], {"mean": -1, "sample_standard_deviation": 1})
        self.assertAlmostEqual(summary["balanced_accuracy_percentage_points"]["mean"], 1.0)
        self.assertAlmostEqual(summary["balanced_accuracy_percentage_points"]["sample_standard_deviation"], 1.0)


if __name__ == "__main__":
    unittest.main()
