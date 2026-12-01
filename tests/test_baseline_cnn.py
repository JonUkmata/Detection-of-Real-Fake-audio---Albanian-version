import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch

from scripts.audio_features import N_MELS, load_mono_16khz, log_mel, pad_log_mels
from scripts.baseline_cnn import (
    COSY_BATCH,
    MANIFEST,
    MMS_BATCH,
    select_pilot_train_audio,
    train_one_pass,
)


class BaselineCNNTests(unittest.TestCase):
    def test_fixed_manifest_selects_only_baseline_train_pilot(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / MANIFEST
            manifest.parent.mkdir(parents=True)
            rows = [
                {"split": "train", "baseline": True, "pilot_text_id": f"pilot-{i}",
                 "real_audio_path": f"clips/{i}.mp3"}
                for i in range(20)
            ]
            rows.extend((
                {**rows[0], "split": "validation", "pilot_text_id": "held-out"},
                {**rows[0], "baseline": False, "pilot_text_id": "outside-baseline"},
                {**rows[0], "pilot_text_id": None},
            ))
            data = "\n".join(map(json.dumps, rows)).encode("utf-8")
            manifest.write_bytes(data)

            with self.assertRaisesRegex(ValueError, "SHA-256"):
                select_pilot_train_audio(root)
            with patch("scripts.baseline_cnn.MANIFEST_SHA256", hashlib.sha256(data).hexdigest()):
                samples = select_pilot_train_audio(root)

            self.assertEqual(len(samples), 60)
            self.assertEqual([sample.label for sample in samples[:3]], [0, 1, 1])
            self.assertEqual([sample.path for sample in samples[:3]], [
                root / "clips/0.mp3",
                root / MMS_BATCH / "pilot-0/audio.wav",
                root / COSY_BATCH / "pilot-0.wav",
            ])

    def test_stereo_resampling_and_log_mel_padding(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stereo.wav"
            time = np.arange(2400, dtype=np.float32) / 24000
            tone = np.sin(2 * np.pi * 440 * time)
            sf.write(path, np.column_stack((tone, np.zeros_like(tone))), 24000, subtype="FLOAT")
            waveform, source_rate = load_mono_16khz(path)

        self.assertEqual(source_rate, 24000)
        self.assertEqual(waveform.shape, (1600,))
        self.assertAlmostEqual(float(np.abs(waveform).max()), 0.5, delta=0.01)
        short, long = log_mel(waveform[:800]), log_mel(waveform)
        batch = pad_log_mels([short, long])
        self.assertEqual(batch.shape, (2, 1, N_MELS, long.shape[1]))
        self.assertTrue(np.isfinite(batch).all())
        self.assertTrue(np.all(batch[0, 0, :, short.shape[1]:] == -1))

    def test_optimizer_updates_parameters_with_finite_loss(self):
        features = torch.randn(4, 1, N_MELS, 12, generator=torch.Generator().manual_seed(7))
        result = train_one_pass(features, torch.tensor([0.0, 1.0, 0.0, 1.0]), batch_size=2)
        self.assertEqual(result.samples_seen, 4)
        self.assertEqual(len(result.losses), 2)
        self.assertTrue(all(map(math.isfinite, result.losses)))
        self.assertGreater(result.changed_parameter_tensors, 0)
        self.assertGreater(result.max_parameter_change, 0)
