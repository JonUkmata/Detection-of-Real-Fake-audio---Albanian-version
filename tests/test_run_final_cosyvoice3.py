"""Exercise the voice split and rejection of changed WAVs without loading the model."""

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from scripts import run_baseline_mms_tts as wav_io
from scripts import run_final_cosyvoice3 as batch


class FinalCosyVoice3Tests(unittest.TestCase):
    def test_voice_balance_preserves_reuse_and_is_independent_of_input_order(self):
        rows = [
            {"sentence_id": f"{split}-{i}", "word_count": 1 + i // 3, "split": split}
            for split in batch.QUOTAS for i in range(6)
        ]
        reusable = {"train-0": {"voice": "Female"}, "validation-5": {"voice": "Male"}}
        with patch.object(batch, "QUOTAS", {"train": 6, "validation": 6}):
            result = batch.assign_voices(rows, reusable)
            self.assertEqual(result, batch.assign_voices(list(reversed(rows)), reusable))
        for key, item in reusable.items():
            self.assertEqual(result[key], item["voice"])
        counts = Counter((row["split"], row["word_count"], result[row["sentence_id"]]) for row in rows)
        self.assertEqual(set(counts.values()), {1, 2})

    def test_wav_resume_recovers_pending_and_rejects_changed_content(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            wav = root / "sample.wav"
            identity = {"sentence_id": "sample", "text": "Mirëdita.", "voice": "Male"}
            audio = np.array([0.25, 0.0, -0.25], dtype=np.float32)
            with patch.object(wav_io, "PROJECT_ROOT", root):
                batch.write_verified_wav(wav, audio, 1.0, identity, rate=batch.RATE)
                before = batch.existing_wav(wav, identity, rate=batch.RATE)
                wav.rename(wav.with_suffix(".pending"))
                recovered = batch.existing_wav(wav, identity, recover=True, rate=batch.RATE)
                self.assertEqual(before, recovered)
                with self.assertRaisesRegex(ValueError, "Unexpected generation record"):
                    batch.existing_wav(wav, {**identity, "voice": "Female"}, rate=batch.RATE)
                with wav.open("ab") as stream:
                    stream.write(b"changed")
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    batch.existing_wav(wav, identity, rate=batch.RATE)
