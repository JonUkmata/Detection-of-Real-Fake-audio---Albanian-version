from copy import deepcopy
import unittest
from unittest.mock import patch

from scripts import build_final_split_5000 as final


class FinalManifestTests(unittest.TestCase):
    def setUp(self):
        self.raw = final.ROOT / "data/raw/common_voice_27_sq"
        for constant, value in (("TARGETS", {"train": 1, "validation": 1, "test": 1}),
                                ("HISTORICAL_TEST_SENTENCES", 1)):
            mock = patch.object(final, constant, value)
            mock.start()
            self.addCleanup(mock.stop)
        self.pool = {}
        self.rows = []
        for split in final.TARGETS:
            clip = {"sentence_id": f"sentence-{split}", "sentence": f"Text {split}",
                    "client_id": f"speaker-{split}", "path": f"{split}.mp3"}
            text = final.normalized_text(clip["sentence"])
            self.pool[text] = [clip]
            self.rows.append({
                **final.audio_fields(clip, self.raw), "normalized_text": text, "split": split,
                "historical_test": split == "test", "reusable_wav_candidates": [],
            })
        self.anchors = {row["normalized_text"]: {
            **row, "shared_test": row["split"] == "test", "pilot_text_id": "", "baseline": True,
        } for row in self.rows}
        self.candidates = {self.rows[0]["normalized_text"]: [
            {"source": "CosyVoice3", "path": "cosy.wav", "sha256": "a" * 64},
            {"source": "MMS-TTS", "path": "mms.wav", "sha256": "b" * 64},
        ]}
        self.rows[0]["reusable_wav_candidates"] = deepcopy(next(iter(self.candidates.values())))

    def verify(self):
        return final.verify(self.rows, self.raw, self.anchors, self.pool, self.candidates)

    def test_two_candidates_count_as_one_reusable_sentence(self):
        self.assertEqual(self.verify()["reusable_wav_sentences"], {"train": 1, "validation": 0, "test": 0})

    def test_rejects_cross_split_speaker_overlap(self):
        speaker = self.rows[0]["speaker_id"]
        row = self.rows[1]
        row["speaker_id"] = speaker
        self.pool[row["normalized_text"]][0]["client_id"] = speaker
        self.anchors[row["normalized_text"]]["speaker_id"] = speaker
        with self.assertRaisesRegex(ValueError, "Speaker overlap"):
            self.verify()

    def test_rejects_cross_split_text_overlap(self):
        self.rows[1] = {**self.rows[0], "split": "validation"}
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.verify()

    def test_rejects_moving_historical_test_to_training(self):
        self.rows[0]["split"], self.rows[2]["split"] = "test", "train"
        with self.assertRaisesRegex(ValueError, "historical baseline test"):
            self.verify()

    def test_rejects_changing_historical_audio_to_another_eligible_clip(self):
        row = self.rows[2]
        text = row["normalized_text"]
        alternate = {**self.pool[text][0], "path": "alternate.mp3"}
        self.pool[text].append(alternate)
        row.update(final.audio_fields(alternate, self.raw))
        with self.assertRaisesRegex(ValueError, "provisional real clip"):
            self.verify()

    def test_rejects_wrong_wav_candidate(self):
        self.rows[0]["reusable_wav_candidates"][0]["path"] = "another.wav"
        with self.assertRaisesRegex(ValueError, "WAV candidates differ"):
            self.verify()


if __name__ == "__main__":
    unittest.main()
