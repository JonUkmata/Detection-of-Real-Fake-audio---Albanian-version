"""Exercise v1 identity checks and three-generator validation accounting."""

import hashlib
import unittest

import numpy as np

from scripts.baseline_cnn_training import select_threshold
from scripts.build_v1_cnn_manifest import check_identity, index_rows


class V1CNNTests(unittest.TestCase):
    def test_llafazani_matches_exact_original_text_and_voice(self):
        row = {"sentence": "Mirëmëngjes, Shqipëri!", "split": "validation"}
        entry = {
            "split": "validation", "voice": "Agon", "status": "generated",
            "text_sha256": hashlib.sha256(row["sentence"].encode("utf-8")).hexdigest(),
        }
        check_identity("Llafazani", entry, row, "Agon")
        with self.assertRaisesRegex(ValueError, "Llafazani text"):
            check_identity("Llafazani", entry, {**row, "sentence": row["sentence"].casefold()}, "Agon")
        with self.assertRaisesRegex(ValueError, "split differs"):
            check_identity("Llafazani", entry, {**row, "split": "train"}, "Agon")

    def test_duplicate_rows_are_reported_by_id(self):
        issues = []
        index_rows([{"sentence_id": "duplicate"}] * 2, "fixture", issues)
        self.assertEqual(issues, [{"source": "fixture", "sentence_id": "duplicate", "issue": "duplicate ID"}])

    def test_validation_threshold_counts_llafazani_alongside_the_baseline_sources(self):
        result = select_threshold(
            np.array([0.2, 0.03, 0.8, 0.7, 0.01]),
            np.array([0, 0, 1, 1, 1]),
            ["Common Voice", "Common Voice", "CosyVoice3", "MMS-TTS", "Llafazani"],
        )
        self.assertEqual(result["confusion_matrix"], [[2, 0], [1, 2]])
        self.assertEqual(result["synthetic_as_human"], {"CosyVoice3": 0, "Llafazani": 1, "MMS-TTS": 0})
