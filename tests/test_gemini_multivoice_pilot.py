import base64
import csv
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unicodedata
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from scripts import run_gemini_multivoice_pilot as pilot


class GeminiMultiVoicePilotTests(unittest.TestCase):
    def test_normalized_collision_replaces_the_sentence_for_all_five_voices(self):
        original = pilot.SENTENCES[0][0]
        collision = unicodedata.normalize("NFD", original.upper().replace(" ", "  "))
        rows = [{"sentence": collision}] + [{"sentence": f"Fjalia {i}."} for i in range(4999)]
        content = "".join(json.dumps(row) + "\n" for row in rows).encode()
        with TemporaryDirectory() as temporary:
            manifest = Path(temporary) / "v1.jsonl"
            manifest.write_bytes(content)
            with patch.multiple(pilot, MANIFEST=manifest, MANIFEST_SHA256=sha256(content).hexdigest()):
                config = pilot.configuration()
        self.assertTrue(config["sentences"][0]["replaced"])
        self.assertFalse(any(row["replaced"] for row in config["sentences"][1:]))
        self.assertEqual(len(pilot.planned_clips(config)), 20)
        self.assertEqual({clip["text"] for clip in pilot.planned_clips(config)[:5]}, {pilot.SENTENCES[0][1]})

    def test_probe_is_reused_and_quota_preserves_partial_review(self):
        config = {"voices": pilot.VOICES, "sentences": [{"id": "test-01", "text": "Në çantë kam një çelës."}]}
        raw = b"test-wav"
        response = {"status": "completed", "steps": [{"type": "model_output", "content": [
            {"type": "audio", "mime_type": "audio/wav", "data": base64.b64encode(raw).decode()},
        ]}], "usage": {"total_input_tokens": 10, "total_output_tokens": 50}}

        def verify_wav(content):
            self.assertEqual(content, raw)
            return {"sha256": sha256(content).hexdigest(), "duration_seconds": 2.0}

        quota = HTTPError("https://example.invalid", 429, "quota", {"Retry-After": "3600"}, None)
        with TemporaryDirectory() as temporary, patch.object(pilot, "sleep"), patch.object(
            pilot, "make_request", side_effect=[response, quota],
        ) as request:
            output = Path(temporary)
            run = pilot.Pilot(config, output, verify_wav)
            self.assertEqual(run.generate("fixture", probe=True), "probe_verified")
            resumed = pilot.Pilot(config, output, verify_wav)
            self.assertEqual(resumed.generate("fixture", probe=True), "probe_already_verified")
            self.assertEqual(resumed.generate("fixture", probe=False), "http_429")
            self.assertEqual(resumed.generate("fixture", probe=False), "quota_wait")
            report = resumed.review("http_429")
            page = (output / "index.html").read_text(encoding="utf-8")
        self.assertEqual([item.args[0]["voice"] for item in request.call_args_list], ["Kore", "Puck"])
        self.assertEqual(report["estimated_paid_cost_usd"], 0.000305)
        self.assertEqual(report["verified_clips"], 1)
        self.assertIn("test-01-Kore/audio.wav", page)
        self.assertNotIn("test-01-Puck/audio.wav", page)

    def test_usage_preserves_numeric_fields_and_omits_unreported_cost(self):
        usage = pilot.reported_usage({"usage": {"total_input_tokens": 32, "unknown": "ignore"}})
        self.assertEqual(usage, {"total_input_tokens": 32})
        self.assertIsNone(pilot.charge(usage))

    def test_extension_preserves_original_ratings_and_plans_only_new_clips(self):
        sentences = [
            {"id": f"gemini-listen-{i:02d}", "text": f"Çdo fjali {i}."} for i in range(1, 5)
        ]
        config = {"voices": pilot.VOICES, "sentences": sentences}
        with TemporaryDirectory() as temporary:
            output = Path(temporary)
            original = pilot.Pilot(config, output, lambda _: {})
            csv_path = output / "gemini-multivoice-vleresime.csv"
            columns = ("sentence_id", "voice", "text", "pronunciation_0_2", "text_match", "note", "wav_sha256")
            with csv_path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=columns)
                writer.writeheader()
                for clip in original.plan:
                    digest = sha256(clip["id"].encode()).hexdigest()
                    original.completed[clip["id"]] = {**clip, "sha256": digest, "audio": f"{clip['id']}/audio.wav"}
                    writer.writerow(dict(zip(columns, (clip["sentence_id"], clip["voice"], clip["text"],
                                                       "2", "po", "", digest), strict=True)))
            csv_before = csv_path.read_bytes()
            extension = pilot.Extension(original, lambda _: {})
            report = extension.review("prepared")
            page = (output / "index.html").read_text(encoding="utf-8")
            self.assertEqual(csv_path.read_bytes(), csv_before)
        self.assertEqual(report["planned_clips"], 60)
        self.assertEqual({row["sentence_id"] for row in extension.plan}, set(pilot.EXTENSION_SENTENCES))
        self.assertTrue({row["id"] for row in extension.plan}.isdisjoint(original.completed))
        self.assertEqual(len(extension.ratings), 20)
        self.assertIn(original.digest, page)
        self.assertIn('"pronunciation": "2", "match": "po"', page)


if __name__ == "__main__":
    unittest.main()
