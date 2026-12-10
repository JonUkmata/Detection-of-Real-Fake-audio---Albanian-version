from collections import Counter
from math import nextafter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import soundfile as sf

from scripts.prepare_v1_final_test import balanced_groups, generator, verify_clip, waveform_metrics


class PrepareFinalTestTests(TestCase):
    def test_cosyvoice3_loader_receives_cache_as_text(self):
        settings = {"device": "cpu", "dtype": "float32", "revisions": {}, "defaults": {}}
        cache = Path("local_cache")
        with (patch("scripts.run_final_cosyvoice3.configuration", return_value=settings),
              patch("scripts.prepare_v1_final_test.load_cosy") as load_cosy,
              patch.dict("os.environ")):
            generator("CosyVoice3", {"settings": settings}, cache)
        load_cosy.assert_called_once_with(settings, str(cache))

    def test_clip_verification_tolerates_rms_rounding_only(self):
        stored = {"waveform": {"rms": 0.1, "sha256": "original"}}
        decoded = {"rms": nextafter(0.1, 1.0), "sha256": "original"}
        with (patch("scripts.prepare_v1_final_test.identity", return_value={}),
              patch("scripts.prepare_v1_final_test.load", return_value=stored),
              patch("scripts.prepare_v1_final_test.waveform_metrics", return_value=decoded.copy())):
            self.assertEqual(verify_clip({"sentence_id": "fixture", "generator": "CosyVoice3"}, "lock"), stored)
        for changes in ({"rms": 0.11}, {"sha256": "changed"}):
            with (patch("scripts.prepare_v1_final_test.identity", return_value={}),
                  patch("scripts.prepare_v1_final_test.load", return_value=stored),
                  patch("scripts.prepare_v1_final_test.waveform_metrics", return_value={**decoded, **changes})):
                with self.assertRaisesRegex(ValueError, "differ from saved metadata"):
                    verify_clip({"sentence_id": "fixture", "generator": "CosyVoice3"}, "lock")

    def test_equal_quotas_and_balanced_marginals_are_reproducible(self):
        rows = [{"sentence_id": str(i), "speaker_id": str(i // 3), "word_count": i % 4} for i in range(12)]
        groups = balanced_groups(rows, ("a", "b", "c"), "fixture")
        self.assertEqual(groups, balanced_groups(list(reversed(rows)), ("a", "b", "c"), "fixture"))
        self.assertEqual([len(group) for group in groups.values()], [4, 4, 4])
        for key in ("speaker_id", "word_count"):
            self.assertTrue(all(set(Counter(row[key] for row in group).values()) == {1}
                                for group in groups.values()))

    def test_quality_accepts_original_pcm_float_and_rejects_truncation(self):
        with TemporaryDirectory() as directory:
            wav = Path(directory) / "fixture.wav"
            wave = np.tile(np.array([0.125, -0.125], dtype=np.float32), 8_000)
            sf.write(wav, wave, 16000, subtype="FLOAT")
            self.assertEqual(waveform_metrics(wav, "MMS-TTS", expected=wave)["mel_frames"], 101)
            sf.write(wav, np.tile(wave, 14), 16000, subtype="FLOAT")
            with self.assertRaisesRegex(ValueError, "truncation"):
                waveform_metrics(wav, "MMS-TTS")

    def test_mp3_uses_the_decoded_sample_count(self):
        with TemporaryDirectory() as directory:
            mp3 = Path(directory) / "fixture.mp3"
            wave = np.sin(np.arange(16001) * 0.1).astype(np.float32) * 0.25
            sf.write(mp3, wave, 16000, format="MP3")
            decoded, _ = sf.read(mp3, dtype="float32")
            self.assertEqual(waveform_metrics(mp3)["frames"], len(decoded))
