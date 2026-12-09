"""Check that a Colab archive is imported only after its WAV hash is verified."""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import soundfile as sf

from scripts import audit_hybrid_cosyvoice3 as audit


class HybridCosyVoice3Tests(unittest.TestCase):
    def test_shard_import_is_verified_and_idempotent(self):
        key = "a" * 64
        row = {"sentence_id": key, "text": "Mirëmëngjes.", "split": "train", "voice": "Female"}
        config = {"device": "cuda"}
        plan = {"colab_assignment_sha256": "dispatch", "cpu_voice_assignment_sha256": "voice"}
        buffer = BytesIO()
        sf.write(buffer, np.array([0.25, 0.0, -0.25], dtype=np.float32), 24000,
                 format="WAV", subtype="FLOAT")
        waveform = buffer.getvalue()
        checksum = sha256(waveform).hexdigest()
        metadata = {
            **row, "configuration": config, "source_sha256": audit.cpu.SOURCE_HASH,
            "voice_assignment_sha256": "voice", "dispatch_sha256": "dispatch",
            "format": "WAV/FLOAT", "channels": 1, "sample_rate_hz": 24000,
            "generation_seconds": 1.0, "sha256": checksum, "frames": 3, "audio_seconds": 3 / 24000,
        }
        report = {"start": 0, "stop": 1, "verified": 1, "configuration": config,
                  "dispatch_sha256": "dispatch", "failed": {}, "skipped_cpu": []}
        event = {"event": "verified", "sentence_id": key, "sha256": checksum}
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for valid, content in ((False, waveform + b"changed"), (True, waveform)):
                path = root / f"input_{valid}.zip"
                with ZipFile(path, "x") as archive:
                    archive.writestr(f"{key}.wav", content)
                    archive.writestr(f"{key}.json", json.dumps(metadata))
                    archive.writestr("range_report.json", json.dumps(report))
                    archive.writestr("progress.jsonl", json.dumps(event) + "\n")
                with patch.object(audit, "DEST", root):
                    if not valid:
                        with self.assertRaisesRegex(ValueError, "hash differs"):
                            audit.import_shard(path, [row], plan, config)
                        self.assertFalse((root / "wav").exists())
                    else:
                        audit.import_shard(path, [row], plan, config)
                        audit.import_shard(path, [row], plan, config)
                        self.assertEqual((root / "wav" / f"{key}.wav").read_bytes(), waveform)
