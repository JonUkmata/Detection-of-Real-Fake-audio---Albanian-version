from collections import Counter
from unittest import TestCase

import numpy as np

from scripts.audit_masked_cnn_validation import (
    MODELS, acoustic_features, make_pairs, outcome,
)


class MaskedValidationAuditTests(TestCase):
    def test_inactive_edges_and_internal_pause_are_counted_separately(self):
        waveform = np.tile(np.array([0.1, -0.1], dtype=np.float32), 8_000)
        waveform[:1_600] = 0
        waveform[-1_600:] = 0
        waveform[6_400:9_600] = 0
        native = waveform[:, None].copy()
        native[2_000, 0] = 1.0
        measured = acoustic_features(waveform, native, 16_000)
        self.assertEqual(measured["duration_s"], 1.0)
        self.assertEqual(measured["active_s"], 0.6)
        self.assertEqual(measured["pause_count"], 1)
        self.assertEqual(measured["internal_pause_s"], 0.2)
        self.assertEqual(measured["edge_quiet_s"], 0.2)
        self.assertTrue(measured["near_clip"])
        self.assertEqual(measured["near_clip_fraction"], 1 / 16_000)
        self.assertAlmostEqual(measured["active_rms_dbfs"], -20.0, places=5)

    def test_pair_outcome_and_ranking_use_each_model_scores(self):
        self.assertEqual([outcome(r, a) for a, r in ((0, 0), (0, 1), (1, 0), (1, 1))],
                         ["both_correct", "real_wrong_only", "mms_wrong_only", "both_wrong"])
        rows = []
        for i in range(150):
            for source in ("MMS-TTS", "Common Voice"):
                row = {"sentence_id": str(i), "source": source, "pair_generator": "MMS-TTS",
                       "text": "Fixture", "normalized_text": "fixture", "path": f"{source}/{i}", "duration_s": 3.0}
                for m in MODELS:
                    row[f"{m}_score"] = 0.4 if source == "Common Voice" else 0.3
                    row[f"{m}_wrong"] = source == "MMS-TTS"
                rows.append(row)
        pairs = make_pairs(rows)
        self.assertEqual(Counter(row[f"{MODELS[0]}_outcome"] for row in pairs), {"mms_wrong_only": 150})
        self.assertTrue(all(row[f"{MODELS[0]}_score_gap"] < 0 for row in pairs))
