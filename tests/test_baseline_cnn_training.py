import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from scripts.audio_features import N_MELS, pad_log_mels
from scripts.baseline_cnn import AudioSample, SmallCNN
from scripts.baseline_cnn_training import (
    MANIFEST, SOURCE_LABELS, TrainingConfig, load_audio_manifest, select_threshold, train_baseline,
)


class BaselineCNNTrainingTests(unittest.TestCase):
    def test_manifest_counts_test_without_returning_test_audio(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / MANIFEST
            manifest.parent.mkdir(parents=True)
            splits = {"train": 1, "validation": 1, "test": 1}
            rows = [
                {"split": split, "source": source, "label": label,
                 "sentence_id": split, "text_id": split, "path": f"{split}/{source}.wav"}
                for split in splits for source, label in SOURCE_LABELS.items()
            ]
            data = "\n".join(map(json.dumps, rows)).encode("utf-8")
            manifest.write_bytes(data)
            digest = hashlib.sha256(data).hexdigest()

            with patch("scripts.baseline_cnn_training.MANIFEST_SHA256", digest), patch(
                "scripts.baseline_cnn_training.SPLIT_COUNTS", splits
            ):
                samples, counts, verified = load_audio_manifest(root)
            self.assertEqual(verified, digest)
            self.assertEqual(sum(counts["test"].values()), 3)
            self.assertEqual(set(samples), {"train", "validation"})
            self.assertEqual([sample.label for sample in samples["train"]], [0, 1, 1])

    def test_threshold_balanced_accuracy_and_errors_by_source(self):
        scores = np.array([0.10, 0.55, 0.75, 0.58, 0.85, 0.90])
        labels = np.array([0, 0, 1, 1, 1, 1])
        sources = ["Common Voice", "Common Voice", "MMS-TTS",
                   "CosyVoice3", "MMS-TTS", "CosyVoice3"]
        result = select_threshold(scores, labels, sources)
        self.assertEqual(result["confusion_matrix"], [[2, 0], [0, 4]])
        self.assertEqual(result["balanced_accuracy"], 1)
        self.assertGreater(result["threshold"], 0.55)
        self.assertLessEqual(result["threshold"], 0.58)

        scores[3] = 0.05
        result = select_threshold(scores, labels, sources)
        self.assertEqual(result["confusion_matrix"], [[2, 0], [1, 3]])
        self.assertEqual(result["balanced_accuracy"], 0.875)
        self.assertEqual(result["synthetic_as_human"], {"MMS-TTS": 0, "CosyVoice3": 1})

    def test_fixed_padding_preserves_features_and_refuses_truncation(self):
        mel = np.full((N_MELS, 3), -25, dtype=np.float32)
        padded = pad_log_mels([mel], frames=5)
        self.assertEqual(padded.shape, (1, 1, N_MELS, 5))
        np.testing.assert_array_equal(padded[0, 0, :, :3], -0.25)
        np.testing.assert_array_equal(padded[0, 0, :, 3:], -1.0)
        with self.assertRaisesRegex(ValueError, "is shorter"):
            pad_log_mels([mel], frames=2)

    def test_weighted_training_loss_uses_aligned_sample_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / MANIFEST
            manifest.parent.mkdir(parents=True)
            manifest.write_bytes(b"fixture")
            digest = hashlib.sha256(b"fixture").hexdigest()
            samples = [AudioSample(root / f"{i}.wav", source, int(i > 0))
                       for i, source in enumerate(SOURCE_LABELS)]
            labels = torch.tensor([0.0, 1.0, 1.0])
            features = torch.rand(3, 1, N_MELS, 12, generator=torch.Generator().manual_seed(2))
            weights = torch.tensor([1.0, 3.0, 0.5])
            config = TrainingConfig(epochs=1, batch_size=3, cpu_threads=1, mel_frames=12)
            previous_threads = torch.get_num_threads()
            deterministic = torch.are_deterministic_algorithms_enabled()
            try:
                torch.set_num_threads(1)
                torch.manual_seed(config.seed)
                model = SmallCNN().to(memory_format=torch.channels_last)
                with torch.inference_mode():
                    losses = torch.nn.functional.binary_cross_entropy_with_logits(
                        model(features).squeeze(1), labels, reduction="none"
                    )
                expected = float(torch.dot(weights, losses) / weights.sum())

                def batches(order):
                    yield features[order], labels[order]

                with patch("scripts.baseline_cnn_training.load_audio_manifest", return_value=(
                    {"train": samples, "validation": samples}, {}, digest
                )), patch("scripts.baseline_cnn_training._make_batches", return_value=(labels, batches)):
                    baseline, _ = train_baseline(root, config, root / "runs")
                    result, _ = train_baseline(
                        root, config, root / "runs", sample_weights={
                            sample.path: weight for sample, weight in zip(samples, weights.tolist(), strict=True)
                        },
                    )
            finally:
                torch.set_num_threads(previous_threads)
                torch.use_deterministic_algorithms(deterministic)
            self.assertAlmostEqual(result["history"][0]["train_loss"], expected, places=6)
            self.assertEqual(result["test_audio_decoded"], 0)
            self.assertEqual(result["initial_state_sha256"], baseline["initial_state_sha256"])
            expected_order = torch.randperm(len(labels), generator=torch.Generator().manual_seed(config.seed))
            self.assertEqual(result["train_epoch_order_sha256"], baseline["train_epoch_order_sha256"])
            self.assertEqual(result["train_epoch_order_sha256"], [
                hashlib.sha256(expected_order.numpy().tobytes()).hexdigest()
            ])
