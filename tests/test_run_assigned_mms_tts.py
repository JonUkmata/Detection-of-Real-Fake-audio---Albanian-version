"""Regression checks for the assigned MMS-TTS resume gate."""

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

from scripts import run_assigned_mms_tts as assigned
from scripts import run_baseline_mms_tts as baseline


class AssignedMmsTtsTests(unittest.TestCase):
    def test_pinned_rows_reject_changed_bytes(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "assignment.jsonl"
            data = b'{"sentence":"original"}\n'
            path.write_bytes(data)
            digest = sha256(data).hexdigest()
            self.assertEqual(assigned.pinned_rows(path, digest), [{"sentence": "original"}])
            path.write_bytes(data.replace(b"original", b"modified"))
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                assigned.pinned_rows(path, digest)

    def test_resume_requires_matching_audio_and_metadata(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            wav = root / "fixture.wav"
            audio = np.array([0.1, 0.2, -0.3], dtype=np.float32)
            row = {"sentence_id": "a" * 64, "sentence": "Një fjali.", "split": "train",
                   "word_count": 2}
            identity = assigned.assigned_identity(row, 1234, {"revision": assigned.REVISION})
            with patch.object(baseline, "PROJECT_ROOT", root), patch.object(assigned, "PROJECT_ROOT", root):
                baseline.write_verified_wav(wav, audio, 0.01, identity)
                journal = wav.with_suffix(".json")
                original = journal.read_bytes()
                result = assigned.verified_output(wav, identity)
                self.assertEqual(result["sha256"], sha256(wav.read_bytes()).hexdigest())
                self.assertEqual(result["audio_seconds"], 3 / 16000)
                for field, value in (("text", "Fjali tjetër."), ("split", "validation"),
                                     ("configuration", {"revision": "different"})):
                    with self.subTest(field=field):
                        record = json.loads(original)
                        record[field] = value
                        journal.write_text(json.dumps(record), encoding="utf-8")
                        with self.assertRaisesRegex(ValueError, "generation record"):
                            assigned.verified_output(wav, identity)
                journal.write_bytes(original)
                sf.write(wav, -audio, 16000, format="WAV", subtype="FLOAT")
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    assigned.verified_output(wav, identity)


if __name__ == "__main__":
    unittest.main()
