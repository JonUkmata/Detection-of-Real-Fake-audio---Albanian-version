"""Exercise resume and integrity checks without loading synthesis models."""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from scripts import run_baseline_tts_probe as probe


class BaselineTTSProbeTests(unittest.TestCase):
    def test_verified_files_are_skipped_and_changed_files_rejected(self):
        target = {
            "text_id": "a" * 64, "text": "Një fjali.", "split": "train",
            "category": "short", "word_count": 2, "voice": "Female",
        }
        signal = np.array([0.0, 0.2, -0.1], dtype=np.float32)
        generator = lambda identity, cache: (16000, signal, 0.01)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            engine_dir = root / "mms-tts"
            wav = engine_dir / f"{target['text_id']}.wav"
            with (
                patch.object(probe, "OUTPUT", root),
                patch.object(probe, "PROJECT_ROOT", root),
                patch.dict(probe.PYTHON, {"mms-tts": Path(sys.executable)}),
                patch.object(probe, "targets", return_value=[target]),
                patch.object(probe, "pilot_settings", return_value=({}, "pilot")),
                patch.object(probe, "load_mms", return_value=generator) as model,
                patch("builtins.print") as output,
            ):
                probe.run_worker("mms-tts")
                original = wav.read_bytes()
                modified_ns = wav.stat().st_mtime_ns
                probe.run_worker("mms-tts")
                self.assertEqual(model.call_count, 1)
                self.assertEqual(wav.stat().st_mtime_ns, modified_ns)
                self.assertEqual(wav.read_bytes(), original)
                self.assertIn("skipped verified", output.call_args.args[0])

                # An otherwise decodable WAV with altered signal bytes must fail.
                changed = original[:-4] + np.float32(0.3).tobytes()
                wav.write_bytes(changed)
                with self.assertRaisesRegex(ValueError, "differs from its verified record"):
                    probe.run_worker("mms-tts")
                self.assertEqual(model.call_count, 1)
                self.assertEqual(wav.read_bytes(), changed)
