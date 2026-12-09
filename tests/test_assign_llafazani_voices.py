"""Tests for the Llafazani voice assignment and frozen records."""

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import assign_llafazani_voices as assignment


def make_row(index, split="train", pilot_id=None):
    sentence = "word " * (1 + index % 3) + str(index)
    return {
        "sentence_id": str(index),
        "sentence": sentence,
        "normalized_text": sentence,
        "split": split,
        "word_count": len(sentence.split()),
        "generator": "Llafazani",
        "llafazani_pilot_id": pilot_id,
    }


class LlafazaniVoiceAssignmentTests(unittest.TestCase):
    def setUp(self):
        self.rows = [make_row(i, pilot_id="pilot" if i == 0 else None) for i in range(8)]
        self.rows += [make_row(i, split="validation") for i in range(8, 14)]
        self.pilot = {"pilot": {"voice": "dardan", "text": self.rows[0]["sentence"]}}
        quota = patch.object(assignment, "QUOTA", {"train": 4, "validation": 3})
        quota.start()
        self.addCleanup(quota.stop)

    def test_preserves_reservation_and_balances_voice_counts_and_lengths(self):
        assigned = assignment.assign_voices(self.rows, self.pilot)
        self.assertEqual(assigned[0]["voice"], "Dardan")
        totals = Counter((row["split"], row["voice"]) for row in assigned)
        self.assertEqual(totals, {
            ("train", "Agon"): 4, ("train", "Dardan"): 4,
            ("validation", "Agon"): 3, ("validation", "Dardan"): 3,
        })
        by_length = Counter((row["split"], row["word_count"], row["voice"]) for row in assigned)
        for split in assignment.QUOTA:
            for length in range(2, 5):
                self.assertLessEqual(
                    abs(by_length[split, length, "Agon"] - by_length[split, length, "Dardan"]), 1
                )
        rerun = assignment.assign_voices(list(reversed(self.rows)), self.pilot)
        self.assertEqual(assigned, list(reversed(rerun)))

    def test_rejects_test_split_and_mismatched_pilot_text(self):
        self.rows[-1]["split"] = "test"
        with self.assertRaisesRegex(ValueError, "split counts"):
            assignment.assign_voices(self.rows, self.pilot)
        self.rows[-1]["split"] = "validation"
        self.pilot["pilot"]["text"] = "changed"
        with self.assertRaisesRegex(ValueError, "Pilot text"):
            assignment.assign_voices(self.rows, self.pilot)

    def test_accepts_identical_frozen_record_and_preserves_it_on_divergence(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "assignment.jsonl"
            assignment.save_frozen(path, b"original")
            assignment.save_frozen(path, b"original")
            with self.assertRaisesRegex(ValueError, "Existing record differs"):
                assignment.save_frozen(path, b"changed")
            self.assertEqual(path.read_bytes(), b"original")
