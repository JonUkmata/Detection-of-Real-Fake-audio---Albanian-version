"""Artificial manifests only; never decode project audio or store author ratings."""

import copy
import tempfile
import unittest
from pathlib import Path

from scripts.prepare_real_audio_listening_review import (
    manifest_hash, manifest_text, prepare, validate_export, validate_manifest,
)


def fixture():
    recordings = [{"recording_id": f"fixture-{i}", "candidate_id": f"group-{min(i, 49)}",
                   "audio_path": f"fixtures/{i}.mp3", "original_text": "Artificial text"}
                  for i in range(51)]
    payload = {"schema_version": 1, "recordings": recordings}
    manifest = {"payload": payload, "sha256": manifest_hash(payload)}
    rows = [{"recording_id": r["recording_id"], "candidate_id": r["candidate_id"],
             "review_status": "pending", "answer": "", "note": "", "playback_error": False}
            for r in recordings]
    return manifest, {"schema_version": 1, "manifest_sha256": manifest["sha256"], "rows": rows}


class ListeningReviewTests(unittest.TestCase):
    def test_pending_and_separate_answers_for_same_text_group(self):
        manifest, data = fixture()
        data["rows"][-1].update(review_status="reviewed", answer="matches")
        rows = validate_export(data, manifest)
        self.assertEqual(rows[-2]["review_status"], "pending")
        self.assertEqual(rows[-1]["review_status"], "reviewed")

    def test_manifest_hash_is_stable_and_html_safe(self):
        manifest, _ = fixture()
        payload = manifest["payload"]
        self.assertEqual(manifest_hash(payload), manifest_hash(dict(reversed(list(payload.items())))))
        payload["recordings"][0]["original_text"] = "</script> & ë"
        self.assertNotIn("<", manifest_text(payload))
        with self.assertRaises(ValueError):
            validate_manifest(manifest)

    def test_missing_duplicate_reordered_or_changed_id_rejected(self):
        manifest, original = fixture()
        for case in ("missing", "duplicate", "reordered", "candidate", "hash"):
            data = copy.deepcopy(original)
            if case == "missing": data["rows"].pop()
            elif case == "duplicate": data["rows"][1] = data["rows"][0].copy()
            elif case == "reordered": data["rows"].reverse()
            elif case == "candidate": data["rows"][0]["candidate_id"] = "wrong"
            else: data["manifest_sha256"] = "wrong"
            with self.subTest(case=case), self.assertRaises(ValueError):
                validate_export(data, manifest)

    def test_notes_required_only_for_difference_or_uncertainty(self):
        for answer in ("matches", "differs", "uncertain"):
            manifest, data = fixture()
            data["rows"][0].update(review_status="reviewed", answer=answer)
            if answer == "matches":
                validate_export(data, manifest)
            else:
                with self.assertRaises(ValueError): validate_export(data, manifest)
                data["rows"][0]["note"] = "Artificial test note"
                validate_export(data, manifest)

    def test_playback_error_does_not_require_or_create_rating(self):
        manifest, data = fixture()
        data["rows"][0]["playback_error"] = True
        self.assertEqual(validate_export(data, manifest)[0]["review_status"], "pending")
        data["rows"][0]["answer"] = "matches"
        with self.assertRaises(ValueError): validate_export(data, manifest)

    def test_unsafe_path_and_incorrect_group_count_rejected(self):
        for case in ("path", "groups"):
            manifest, _ = fixture()
            if case == "path": manifest["payload"]["recordings"][0]["audio_path"] = "../outside.mp3"
            else: manifest["payload"]["recordings"][-1]["candidate_id"] = "extra-group"
            manifest["sha256"] = manifest_hash(manifest["payload"])
            with self.subTest(case=case), self.assertRaises(ValueError): validate_manifest(manifest)

    def test_existing_output_is_preserved(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            marker = output / "existing.txt"
            marker.write_text("keep", encoding="utf-8")
            with self.assertRaises(FileExistsError): prepare(output)
            self.assertEqual(marker.read_text(), "keep")


if __name__ == "__main__":
    unittest.main()
