import unittest

from scripts.build_baseline_audio_manifest import MANIFEST_HASH, duration_summary, index_report


class BaselineAudioManifestTests(unittest.TestCase):
    def setUp(self):
        self.splits = {"one": "train", "two": "test"}
        self.report = {
            "status": "complete", "manifest_sha256": MANIFEST_HASH, "total_verified": 2,
            "missing_ids": [], "failed_ids": {},
            "samples": [{"text_id": key, "split": split} for key, split in self.splits.items()],
        }

    def test_preserves_verified_split_assignments(self):
        result = index_report(self.report, self.splits, "MMS-TTS")
        self.assertEqual({key: row["split"] for key, row in result.items()}, self.splits)
        self.report["samples"][1]["split"] = "train"
        with self.assertRaisesRegex(ValueError, "split mismatch for two"):
            index_report(self.report, self.splits, "MMS-TTS")

    def test_duplicate_sample_cannot_hide_a_missing_id(self):
        self.report["samples"][1] = self.report["samples"][0]
        with self.assertRaisesRegex(ValueError, "duplicate or mismatched"):
            index_report(self.report, self.splits, "CosyVoice3")

    def test_duration_distribution_uses_inclusive_percentiles(self):
        result = duration_summary([1.0, 2.0, 3.0, 4.0, 5.0])
        self.assertEqual(result["total"], 15)
        self.assertEqual((result["min"], result["p25"], result["median"], result["p75"], result["max"]),
                         (1, 2, 3, 4, 5))
