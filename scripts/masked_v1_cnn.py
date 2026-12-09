"""The v1 CNN with a temporal mask carried through max and average pooling."""

import torch
from torch import nn

from scripts.baseline_cnn import SmallCNN


def time_mask(tensor, lengths):
    """Broadcast over channels and frequency, with one temporal mask per clip."""
    positions = torch.arange(tensor.shape[-1], device=tensor.device)
    return positions[None, None, None, :] < lengths[:, None, None, None]


class MaskedAveragePool(nn.Module):
    def forward(self, features, lengths):
        # Use the same reduction width for a batch regardless of input padding.
        features = features[..., :int(lengths.max())]
        valid = time_mask(features, lengths)
        total = features.masked_fill(~valid, 0).sum(dim=(-2, -1), keepdim=True)
        return total / (features.shape[-2] * lengths[:, None, None, None])


class MaskedSmallCNN(SmallCNN):
    """Retain the baseline trainable layers and mask invalid temporal positions."""

    def __init__(self, *, mask_before_second=True):
        super().__init__()
        self[5] = MaskedAveragePool()
        self.mask_before_second = mask_before_second

    def first_block(self, features):
        return self[2](self[1](self[0](features)))

    def second_block(self, pooled, pooled_lengths):
        if self.mask_before_second:
            # Match the implicit zero boundary of Conv2d, including the bias in block one.
            pooled = pooled[..., :int(pooled_lengths.max())].contiguous(memory_format=torch.channels_last)
            pooled = pooled.masked_fill(~time_mask(pooled, pooled_lengths), 0)
        return self[4](self[3](pooled))

    def classify(self, projected, pooled_lengths):
        return self[7](self[6](self[5](projected, pooled_lengths)))

    def forward(self, features, lengths):
        # MaxPool2d consumes complete, nonoverlapping pairs of input frames.
        pooled_lengths = lengths // self[2].stride
        return self.classify(self.second_block(self.first_block(features), pooled_lengths), pooled_lengths)
