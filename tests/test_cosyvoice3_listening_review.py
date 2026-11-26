"""Persistence and CSV contract for the local CosyVoice3 review."""

import csv
import io
from pathlib import Path
import tempfile
import unittest

from scripts.cosyvoice3_listening_review import Review


class ReviewTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "cosyvoice3_review.json"
        self.rows = [
            {"text_id": "mms-short-012", "text": "Shkarkimi i nëpunësve civilë.", "audio": "/audio/12.wav"},
            {"text_id": "mms-medium-001", "text": "Shembull tjetër.", "audio": "/audio/16.wav"},
        ]
        self.review = Review(self.rows, "batch-a", self.path)

    def test_saved_zero_and_notes_survive_reopen_and_export(self):
        note = 'Fjalët “çka”, "është"\ndëgjohen.'
        self.review.update({"text_id": "mms-short-012", "rating": 0})
        self.review.update({"text_id": "mms-short-012", "notes": note})
        reopened = Review(self.rows, "batch-a", self.path)
        self.assertEqual(reopened.snapshot()[0]["rating"], 0)
        self.assertIsNone(reopened.snapshot()[1]["rating"])
        reopened.update({"text_id": "mms-short-012", "rating": 2})
        artifact = reopened.export()
        self.assertTrue(artifact.startswith(b"\xef\xbb\xbf"))
        parsed = list(csv.DictReader(io.StringIO(artifact.decode("utf-8-sig"), newline="")))
        self.assertEqual(parsed, [
            {"text_id": "mms-short-012", "rating": "2", "notes": note},
            {"text_id": "mms-medium-001", "rating": "", "notes": ""},
        ])

    def test_invalid_updates_leave_the_session_empty(self):
        for update in (
            {"text_id": "unknown", "rating": 2},
            {"text_id": "mms-short-012", "rating": True},
            {"text_id": "mms-short-012", "rating": 3},
            {"text_id": "mms-short-012", "notes": None},
        ):
            with self.subTest(update=update), self.assertRaises(ValueError):
                self.review.update(update)
        self.assertFalse(self.path.exists())

    def test_saved_progress_cannot_be_attached_to_another_batch(self):
        self.review.update({"text_id": "mms-short-012", "rating": 1})
        with self.assertRaises(ValueError):
            Review(self.rows, "batch-b", self.path)


if __name__ == "__main__":
    unittest.main()
