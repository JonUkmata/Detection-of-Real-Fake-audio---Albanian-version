"""Test the join and numeric validation for scores returned by the GPU notebook."""

import unittest

from scripts.compare_verispoof_validation import verified_scores


class VeriSpoofScoresTests(unittest.TestCase):
    def setUp(self):
        self.manifest = [
            {"sentence_id": "one", "source": "Common Voice", "sha256": "real"},
            {"sentence_id": "one", "source": "MMS-TTS", "sha256": "generated"},
        ]
        self.human = {"sentence_id": "one", "source": "Common Voice", "audio_sha256": "real",
                      "score": 0.0, "official_label": "bonafide"}
        self.generated = {"sentence_id": "one", "source": "MMS-TTS", "audio_sha256": "generated",
                          "score": 0.25, "official_label": "spoof"}

    def test_pairs_by_sentence_and_source_in_manifest_order(self):
        self.assertEqual(verified_scores([self.generated, self.human], self.manifest), [0.0, 0.25])

    def test_rejects_nonfinite_score_and_wrong_sign_label(self):
        for changes in ({"score": float("nan")}, {"official_label": "bonafide"}):
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, "Invalid official score"):
                verified_scores([self.human, {**self.generated, **changes}], self.manifest)

    def test_rejects_duplicate_ids_and_changed_hashes(self):
        for scores in ([self.human, self.human], [self.human, {**self.generated, "audio_sha256": "other"}]):
            with self.subTest(scores=scores), self.assertRaisesRegex(ValueError, "Unexpected or duplicate"):
                verified_scores(scores, self.manifest)


if __name__ == "__main__":
    unittest.main()
