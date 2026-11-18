"""Small artificial metadata/signals only; no real audio or model inference."""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from scripts.audit_real_pilot_audio import (
    audit_recordings, channel_measurements, duration_seconds, file_snapshot,
    inspect_recording, resolve_recordings, run, write_report,
)


def fixture_links():
    validated = [
        {"path": "a.wav", "sentence": "Synthetic ONE", "sentence_id": "s1", "client_id": "fixture-a"},
        {"path": "b.wav", "sentence": "synthetic one", "sentence_id": "s1", "client_id": "fixture-b"},
        {"path": "c.wav", "sentence": "Synthetic TWO", "sentence_id": "s2", "client_id": "fixture-c"},
    ]
    selected = [
        {"candidate_id": "fixture-1", "original_text": "Synthetic ONE", "normalized_text": "synthetic one", "review_status": "approved"},
        {"candidate_id": "fixture-2", "original_text": "Synthetic TWO", "normalized_text": "synthetic two", "review_status": "approved"},
    ]
    provenance = {
        "fixture-1": {"representative_path": "a.wav", "recordings": [
            {key: row[key] for key in ("path", "sentence_id", "client_id")} for row in validated[:2]]},
        "fixture-2": {"representative_path": "c.wav", "recordings": [
            {key: validated[2][key] for key in ("path", "sentence_id", "client_id")}]},
    }
    return selected, provenance, validated


class RealAudioAuditTests(unittest.TestCase):
    def test_links_preserve_all_recordings_and_input_order(self):
        selected, provenance, validated = fixture_links()
        links = resolve_recordings(selected, provenance, validated, 2, 3)
        self.assertEqual(links, [{"candidate_id": "fixture-1", "clip_path": "a.wav"},
                                 {"candidate_id": "fixture-1", "clip_path": "b.wav"},
                                 {"candidate_id": "fixture-2", "clip_path": "c.wav"}])

    def test_mismatched_counts_and_links_fail_before_decoding(self):
        original = fixture_links()
        for kind in ("groups", "recordings", "missing_candidate", "missing_link", "wrong_id",
                     "duplicate_path", "wrong_representative", "wrong_text", "unapproved"):
            selected, provenance, validated = copy.deepcopy(original)
            groups, recordings = 2, 3
            if kind == "groups": groups = 3
            elif kind == "recordings": recordings = 4
            elif kind == "missing_candidate": del provenance["fixture-1"]
            elif kind == "missing_link": provenance["fixture-1"]["recordings"].pop()
            elif kind == "wrong_id": provenance["fixture-1"]["recordings"][0]["client_id"] = "wrong"
            elif kind == "duplicate_path": provenance["fixture-1"]["recordings"].append(provenance["fixture-1"]["recordings"][0])
            elif kind == "wrong_representative": provenance["fixture-1"]["representative_path"] = "b.wav"
            elif kind == "wrong_text": selected[0]["normalized_text"] = "wrong"
            elif kind == "unapproved": selected[0]["review_status"] = "pending"
            with self.subTest(kind=kind), patch("scripts.audit_real_pilot_audio.sf.SoundFile") as decoder:
                with self.assertRaises(ValueError):
                    resolve_recordings(selected, provenance, validated, groups, recordings)
                decoder.assert_not_called()

    def test_explicit_milliseconds_and_invalid_metadata(self):
        self.assertEqual(duration_seconds(["clip", "duration[ms]"], [{"clip": "a", "duration[ms]": "1250"}]), {"a": 1.25})
        with self.assertRaises(ValueError):
            duration_seconds(["clip", "duration"], [])
        for value in ("NaN", "Infinity", "-1"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                duration_seconds(["clip", "duration[ms]"], [{"clip": "a", "duration[ms]": value}])

    def test_per_channel_peak_and_rms_known_signal(self):
        result = channel_measurements(np.array([[-0.5, 0], [0.5, 1]], dtype=np.float64))
        self.assertEqual([item["absolute_peak"] for item in result], [0.5, 1])
        self.assertAlmostEqual(result[0]["rms"], 0.5)
        self.assertAlmostEqual(result[1]["rms"], np.sqrt(0.5))
        self.assertEqual([item["channel_index"] for item in result], [0, 1])

    def test_empty_zero_and_nonfinite_channels_are_distinct(self):
        empty = channel_measurements(np.empty((0, 1)))[0]
        self.assertIsNone(empty["all_zero"])
        self.assertIsNone(empty["rms"])
        zero = channel_measurements(np.zeros((4, 1)))[0]
        self.assertTrue(zero["all_zero"])
        self.assertEqual((zero["absolute_peak"], zero["rms"]), (0, 0))
        invalid = channel_measurements(np.array([[np.nan, 0], [np.inf, 1]]))
        self.assertEqual(invalid[0]["nonfinite_samples"], 2)
        self.assertEqual(invalid[0]["status"], "invalid")
        self.assertIsNone(invalid[0]["absolute_peak"])
        self.assertIsNone(invalid[0]["rms"])
        self.assertEqual(invalid[1]["status"], "valid")
        json.dumps(invalid, allow_nan=False)

    def test_rms_does_not_overflow_for_large_finite_samples(self):
        result = channel_measurements(np.array([[1e308], [-1e308]]))[0]
        self.assertEqual(result["rms"], 1e308)

    def test_mono_stereo_decoding_preserves_rate_frames_and_bytes(self):
        with tempfile.TemporaryDirectory() as folder:
            for channels in (1, 2):
                path = Path(folder) / f"synthetic-{channels}.wav"
                samples = np.full((12, channels), 0.25)
                sf.write(path, samples, 48000, subtype="FLOAT")
                before = file_snapshot(path)
                result = inspect_recording(path, before, 0.001)
                self.assertEqual(result["status"], "decoded_finite_nonzero")
                self.assertEqual((result["sample_rate"], result["channels"], result["decoded_frames"]), (48000, channels, 12))
                self.assertEqual((result["decoder_format"], result["decoder_subtype"]), ("WAV", "FLOAT"))
                self.assertEqual(len(result["channel_measurements"]), channels)
                self.assertAlmostEqual(result["decoded_duration_seconds"], 12 / 48000)
                self.assertAlmostEqual(result["decoded_minus_metadata_seconds"], 12 / 48000 - 0.001)
                self.assertEqual(before, file_snapshot(path))

    def test_missing_empty_file_no_frames_and_zero_signal(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "synthetic.wav"
            self.assertEqual(inspect_recording(path, file_snapshot(path), 0)["status"], "missing_file")
            path.touch()
            self.assertEqual(inspect_recording(path, file_snapshot(path), 0)["status"], "empty_file")
            with sf.SoundFile(path, mode="w", samplerate=16000, channels=1, subtype="FLOAT"):
                pass
            self.assertGreater(path.stat().st_size, 0)
            self.assertEqual(inspect_recording(path, file_snapshot(path), 0)["status"], "no_decoded_frames")
            sf.write(path, np.zeros(4), 16000, subtype="FLOAT")
            self.assertEqual(inspect_recording(path, file_snapshot(path), 0)["status"], "all_zero_signal")

    def test_decoding_failure_does_not_interrupt_other_recordings(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            broken, valid = base / "broken.wav", base / "valid.wav"
            broken.write_bytes(b"not an audio file")
            sf.write(valid, np.array([0.25, -0.25]), 16000, subtype="FLOAT")
            paths = {"broken.wav": broken, "valid.wav": valid}
            links = [{"candidate_id": "fixture", "clip_path": name} for name in paths]
            with patch("scripts.audit_real_pilot_audio.PROJECT_ROOT", base):
                results = audit_recordings(links, paths, {k: file_snapshot(p) for k, p in paths.items()},
                                           {name: 1.0 for name in paths})
            self.assertEqual([item["status"] for item in results], ["decode_error", "decoded_finite_nonzero"])
            self.assertIn("not distinguished automatically", results[0]["decode_error"]["interpretation"])

    def test_output_never_overwrites_and_rejects_nonstandard_json(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "audit"
            with self.assertRaises(ValueError):
                write_report(output, {"invalid": float("nan")})
            self.assertFalse(output.exists())
            write_report(output, {"measurement": None})
            before = (output / "audit.json").read_bytes()
            with self.assertRaises(FileExistsError):
                write_report(output, {"changed": True})
            with self.assertRaises(FileExistsError):
                run(output)
            self.assertEqual((output / "audit.json").read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
