from collections import Counter
import unittest

from scripts.audit_gemini_train_review import overlap, sample_clips
from scripts.run_gemini_train_batch import ALL_VOICES, NEW_VOICES


class GeminiTrainReviewTests(unittest.TestCase):
    def test_overlap_flags_each_identity_independently(self):
        rows = [
            {"sentence_id": "same-id", "text": "Text i ri", "real_audio_path": "clips/a.mp3"},
            {"sentence_id": "same-text", "text": "ÇAJ   i ngrohtë", "real_audio_path": "clips/b.mp3"},
            {"sentence_id": "same-recording", "text": "Pyetje", "real_audio_path": "clips/c.mp3"},
        ]
        held_out = [
            {"sentence_id": "same-id", "sentence": "Tjetër", "real_audio_path": "clips/d.mp3"},
            {"sentence_id": "other-text", "sentence": "çaj i ngrohtë", "real_audio_path": "clips/e.mp3"},
            {"sentence_id": "other-recording", "sentence": "Një fjali", "real_audio_path": "raw/c.mp3"},
        ]
        self.assertEqual(overlap(rows, held_out), {
            "sentence_id": ["same-id"], "normalized_text": ["same-text"],
            "real_clip_id": ["same-recording"],
        })

    def test_seeded_sample_covers_all_voices_and_duration_thirds(self):
        rows = {f"{voice}-{index}": {"id": f"{voice}-{index}", "voice": voice, "frames": index}
                for voice in ALL_VOICES for index in range(45)}
        selected = sample_clips(rows)
        self.assertEqual(selected, sample_clips(dict(reversed(list(rows.items())))))
        self.assertEqual(Counter(row["voice"] for row in selected), dict.fromkeys(ALL_VOICES, 1))
        self.assertEqual(Counter(row["duration_third"] for row in selected),
                         {"short": 10, "middle": 10, "long": 10})
        self.assertEqual({row["voice"] for row in selected if row["new_voice"]}, set(NEW_VOICES))
        for row in selected:
            self.assertEqual(row["duration_third"], ("short", "middle", "long")[row["frames"] // 15])


if __name__ == "__main__":
    unittest.main()
