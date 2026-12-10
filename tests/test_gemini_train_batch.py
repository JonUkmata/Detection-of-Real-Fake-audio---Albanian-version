import base64
from collections import Counter
from decimal import Decimal
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from scripts import run_gemini_train_batch as batch


class GeminiTrainBatchTests(unittest.TestCase):
    def test_batch_api_hold_stops_standard_generation(self):
        row = {"id": "reserved-id", "voice": "Orus"}
        with TemporaryDirectory() as temporary, patch.object(batch, "make_request") as request:
            output = Path(temporary)
            fixture = batch.Batch(output, [row], {}, lambda _: {})
            hold = output / "batch_api_probe_001" / "hold.json"
            hold.parent.mkdir()
            hold.write_text("{}", encoding="utf-8")
            status = fixture.generate("fixture-key", Decimal("4.95"), probe_now=True)
            self.assertEqual(status, "paused_for_batch_api_probe")
            request.assert_not_called()
            self.assertEqual(fixture.events, [])

    def test_probe_now_sanitizes_quota_and_does_not_retry(self):
        row = {"id": "fixture-id", "voice": "Charon"}
        payload = {"error": {"message": "raw fixture secret", "details": [
            {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "120s"},
            {"@type": "type.googleapis.com/google.rpc.QuotaFailure", "violations": [
                {"quotaMetric": "test.googleapis.com/requests", "quotaId": "RequestsPerDay",
                 "quotaValue": "100", "description": "raw fixture secret"},
            ]},
        ]}}
        error = HTTPError("https://example.invalid", 429, "quota", {"Retry-After": "90"},
                          BytesIO(json.dumps(payload).encode()))
        with TemporaryDirectory() as temporary, patch.object(batch, "sleep"), patch.object(
                batch, "make_request", side_effect=error) as request:
            fixture = batch.Batch(Path(temporary), [row], {}, lambda _: {})
            fixture.record("http_error", row, http_status=429, retry_at=batch.time() + 3000)
            self.assertEqual(fixture.generate("fixture-key", Decimal("4.95"), probe_now=True),
                             "deferred_retry_after")
            request.assert_called_once()
            details = fixture.events[-1]
            self.assertEqual(details["retry_after"], "90")
            self.assertEqual(details["retry_info"], "120s")
            self.assertEqual(details["quota_violations"][0]["quotaValue"], "100")
            self.assertNotIn("raw fixture secret", json.dumps(details))

    def test_seeded_selection_preserves_counts_and_frontloads_five_probes(self):
        v1 = {}
        paired = {}
        sources = ("CosyVoice3", "Llafazani", "MMS-TTS")
        for i in range(4000):
            key = str(i)
            text = " ".join([f"fjalia{i}"] * (i % 14 + 1))
            v1[key] = {"sentence": text, "normalized_text": text,
                       "real_audio_path": f"common_voice/{key}.mp3", "speaker_id": str(i % 41)}
            if i < 3600:
                paired[key] = sources[i // 1200]
        rows = batch.select_train(v1, paired)
        self.assertEqual(rows, batch.select_train(v1, paired))
        self.assertEqual(len({row["id"] for row in rows}), 1350)
        self.assertEqual(Counter(row["voice"] for row in rows), dict.fromkeys(batch.ALL_VOICES, 45))
        self.assertEqual(Counter(row["existing_generator"] for row in rows),
                         {None: 400, "CosyVoice3": 317, "Llafazani": 317, "MMS-TTS": 316})
        self.assertEqual(tuple(row["voice"] for row in rows[:5]), batch.NEW_VOICES)
        self.assertEqual(sum(row["technical_probe"] for row in rows), 5)

    def test_retry_budget_and_verified_resume_use_the_same_assignment(self):
        row = {"id": "fixture-id", "voice": "Zephyr", "text": "Një fjali.", "technical_probe": True}
        wav = b"verified fixture"
        response = {
            "status": "completed",
            "steps": [{"type": "model_output", "content": [
                {"type": "audio", "data": base64.b64encode(wav).decode()},
            ]}],
            "usage": {"total_input_tokens": 10, "total_output_tokens": 50},
        }
        quota = HTTPError("https://example.invalid", 429, "quota", {"Retry-After": "2"}, None)

        def verify_wav(raw):
            self.assertEqual(raw, wav)
            return {"sha256": batch.digest(raw)}

        with TemporaryDirectory() as temporary, patch.object(batch, "sleep"), patch.object(
            batch, "make_request", side_effect=[quota, response],
        ) as request:
            folder = Path(temporary)
            first = batch.Batch(folder, [row], {}, verify_wav)
            self.assertEqual(first.generate("fixture", Decimal("0.10")), "budget_guard")
            self.assertEqual(first.generate("fixture", Decimal("0.50")), "complete")
            saved = batch.Batch(folder, [row], {}, verify_wav)
            self.assertEqual(saved.generate("fixture", Decimal("0.50")), "complete")
            self.assertEqual(request.call_count, 2)
            self.assertEqual(saved.spending()[:2], (Decimal("0.000305"), 0))
            self.assertEqual(saved.completed[row["id"]]["voice"], "Zephyr")


if __name__ == "__main__":
    unittest.main()
