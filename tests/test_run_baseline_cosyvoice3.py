"""Check voice assignment and 24 kHz restart behavior without loading models."""

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from scripts import run_baseline_cosyvoice3 as batch
from scripts import run_baseline_mms_tts as wav_io


class CosyVoice3BaselineTests(unittest.TestCase):
    def test_resume_uses_same_voice_assignments_and_balances_each_split(self):
        reused = {
            f"train-{i}": {"split": "train", "voice": "Female" if i < 15 else "Male"}
            for i in range(23)
        }
        remaining = [
            {"text_id": f"{split}-{i+100}", "split": split}
            for split, count in batch.NEW_COUNTS.items()
            for i in range(count)
        ]
        assigned = batch.assign_voices(reused, remaining)
        self.assertEqual(assigned, batch.assign_voices(reused, remaining))
        counts = Counter((row["split"], row["voice"]) for row in reused.values())
        counts.update((row["split"], assigned[row["text_id"]]) for row in remaining)
        self.assertEqual(counts, {
            ("train", "Female"): 175, ("train", "Male"): 175,
            ("validation", "Female"): 38, ("validation", "Male"): 37,
            ("test", "Female"): 37, ("test", "Male"): 38,
        })

    def test_journaled_wav_recovers_at_cosy_sample_rate(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            wav = root / "sample.wav"
            identity = {"text_id": "sample", "voice": "Female"}
            audio = np.array([0.25, 0.0, -0.25], dtype=np.float32)
            with patch.object(wav_io, "PROJECT_ROOT", root):
                wav_io.write_verified_wav(wav, audio, 1.0, identity, rate=batch.RATE)
                expected = wav_io.existing_wav(wav, identity, rate=batch.RATE)
                wav.rename(wav.with_suffix(".pending"))
                recovered = wav_io.existing_wav(wav, identity, recover=True, rate=batch.RATE)
                self.assertEqual(recovered, expected)
                self.assertEqual(recovered["audio_seconds"], 3 / 24000)
