"""Keep spectral bands and masked statistics in the v1 CNN readout."""

import torch
from torch import nn
from torch.nn import functional as F

from scripts.audio_features import DB_FLOOR
from scripts.masked_v1_cnn import MaskedSmallCNN, time_mask


BANDS = 4
VARIANCE_FLOOR = 1e-8
NORMALIZED_DB_FLOOR = DB_FLOOR / abs(DB_FLOOR)


class MaskedBandStatsPool(nn.Module):
    """Return the mean and population standard deviation of each channel and band."""

    def forward(self, features, lengths):
        features = features[..., :int(lengths.max())]
        batch, channels, frequency, time = features.shape
        bins = frequency // BANDS
        masked = features.masked_fill(~time_mask(features, lengths), 0)
        bands = masked.reshape(batch, channels, BANDS, bins, time)
        count = (bins * lengths).reshape(batch, 1, 1)
        mean = bands.sum(dim=(-2, -1)) / count
        mean_square = bands.square().sum(dim=(-2, -1)) / count
        std = (mean_square - mean.square()).clamp_min(VARIANCE_FLOOR).sqrt()
        return torch.cat((mean.flatten(1), std.flatten(1)), dim=1)


class BandStatsCNN(MaskedSmallCNN):
    """Replace the global mean with four spectral bands of temporal statistics."""

    def __init__(self):
        super().__init__(mask_before_second=True)
        self[5] = MaskedBandStatsPool()
        self[7] = nn.Linear(self[3].out_channels * BANDS * 2, 1)

    def forward(self, features, lengths):
        # Match the normalized log-Mel floor and give the last valid frame its
        # usual convolution neighbor even if the caller sends an unpadded clip.
        right_edge = int(lengths.max()) + 1
        features = features[..., :right_edge]
        if features.shape[-1] < right_edge:
            features = F.pad(features, (0, 1), value=NORMALIZED_DB_FLOOR)
        features = features.masked_fill(~time_mask(features, lengths), NORMALIZED_DB_FLOOR)
        return super().forward(features, lengths)
