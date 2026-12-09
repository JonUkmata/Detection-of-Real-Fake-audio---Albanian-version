"""Regression tests for Llafazani WAV and metadata validation on resume."""

from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import soundfile as sf

from scripts.run_llafazani_batch import publish_clip, verified_entry, wave_metrics


class LlafazaniResumeTests(unittest.TestCase):
    def test_resume_rejects_wrong_metadata_and_changed_audio(self):
        with TemporaryDirectory() as temporary:
            output = Path(temporary) / "clip"
            expected = {"voice": "Agon", "status": "generated", "runtime": {"device": "cpu"}}
            buffer = BytesIO()
            sf.write(buffer, [0.0, 0.1, 0.2], 24000, format="WAV", subtype="FLOAT")
            data = buffer.getvalue()
            entry = {**expected, **wave_metrics(data)}
            publish_clip(output, data, entry)
            self.assertEqual(verified_entry(output, expected), entry)

            metadata = output / "metadata.json"
            metadata.write_text(json.dumps({**entry, "voice": "Dardan"}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Metadata mismatch"):
                verified_entry(output, expected)

            metadata.write_text(json.dumps(entry), encoding="utf-8")
            sf.write(output / "audio.wav", [0.0, 0.1, -0.2], 24000, subtype="FLOAT")
            with self.assertRaisesRegex(ValueError, "WAV differs"):
                verified_entry(output, expected)
