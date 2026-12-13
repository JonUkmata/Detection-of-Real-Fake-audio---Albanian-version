"""Check the masked spectral readout and compatibility with the v1 convolutions."""

import unittest

import torch
from torch.nn import functional as F

from scripts.band_stats_cnn import BandStatsCNN, MaskedBandStatsPool, VARIANCE_FLOOR
from scripts.masked_v1_cnn import MaskedSmallCNN


class BandStatsCNNTests(unittest.TestCase):
    def test_returns_masked_mean_and_population_standard_deviation_by_band(self):
        features = torch.arange(192, dtype=torch.float64).reshape(2, 2, 8, 6)
        lengths = torch.tensor([3, 5])
        output = MaskedBandStatsPool()(features, lengths)
        for row, length in enumerate(lengths):
            valid = features[row, ..., :length].reshape(2, 4, 2, length)
            expected = torch.cat((
                valid.mean(dim=(-2, -1)).flatten(),
                valid.std(dim=(-2, -1), correction=0).flatten(),
            ))
            torch.testing.assert_close(output[row], expected)

    def test_constant_features_have_finite_gradients_and_ignore_padding(self):
        features = torch.ones(2, 1, 8, 7, requires_grad=True)
        lengths = torch.tensor([2, 5])
        output = MaskedBandStatsPool()(features, lengths)
        expected = torch.tensor([1.0] * 4 + [VARIANCE_FLOOR ** 0.5] * 4)
        torch.testing.assert_close(output, expected.expand(2, -1))
        output.sum().backward()
        self.assertTrue(torch.isfinite(features.grad).all())
        for row, length in enumerate(lengths):
            self.assertEqual(features.grad[row, ..., length:].count_nonzero().item(), 0)

    def test_forward_is_invariant_to_trailing_padding_content_and_width(self):
        model = BandStatsCNN().eval()
        clean = torch.randn(2, 1, 64, 14, generator=torch.Generator().manual_seed(44))
        lengths = torch.tensor([9, 14])
        padded = F.pad(clean, (0, 15))
        changed = padded.clone()
        for row, length in enumerate(lengths):
            changed[row, ..., length:] = 37.0
        with torch.no_grad():
            expected = model(clean, lengths)
            torch.testing.assert_close(model(padded, lengths), expected)
            torch.testing.assert_close(model(changed, lengths), expected)

    def test_seeded_convolutions_are_unchanged(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(44)
            control = MaskedSmallCNN(mask_before_second=True)
            torch.manual_seed(44)
            variant = BandStatsCNN()
        for index in (0, 3):
            for field in ("weight", "bias"):
                torch.testing.assert_close(getattr(variant[index], field), getattr(control[index], field))
        self.assertEqual(variant[7].in_features, 128)
        self.assertEqual(sum(parameter.numel() for parameter in variant.parameters()), 1377)


if __name__ == "__main__":
    unittest.main()
