"""Exercise batch journaling with small WAV fixtures and no model inference."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from scripts import run_baseline_mms_tts as batch


class MMSBaselineBatchTests(unittest.TestCase):
    def test_verified_record_survives_restart_and_rejects_tampering(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            wav = root / "sample.wav"
            identity = {"text_id": "sample", "seed": 1237, "split": "train"}
            signal = np.array([0.0, 0.2, -0.1], dtype=np.float32)
            with patch.object(batch, "PROJECT_ROOT", root):
                self.assertIsNone(batch.existing_wav(wav, identity))
                batch.write_verified_wav(wav, signal, 0.1, identity)
                expected = batch.existing_wav(wav, identity)
                original_mtime = wav.stat().st_mtime_ns
                pending = wav.with_suffix(".pending")
                wav.rename(pending)
                self.assertEqual(batch.existing_wav(wav, identity, recover=True), expected)
                self.assertEqual(wav.stat().st_mtime_ns, original_mtime)
                self.assertFalse(pending.exists())
                tampered = wav.read_bytes()[:-4] + np.float32(0.3).tobytes()
                wav.write_bytes(tampered)
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    batch.existing_wav(wav, identity)
                self.assertEqual(wav.read_bytes(), tampered)

    def test_unjournaled_output_is_preserved(self):
        with TemporaryDirectory() as directory:
            wav = Path(directory) / "sample.wav"
            pending = wav.with_suffix(".pending")
            pending.write_bytes(b"partial output")
            with self.assertRaisesRegex(FileExistsError, "Unjournaled"):
                batch.existing_wav(wav, {}, recover=True)
            self.assertEqual(pending.read_bytes(), b"partial output")
