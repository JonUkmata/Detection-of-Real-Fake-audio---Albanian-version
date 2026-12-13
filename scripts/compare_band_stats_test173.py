"""Freeze, score once and verify the approved 173-pair v1 test comparison."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from time import perf_counter

from scripts import compare_band_stats_test as preflight
from scripts.audit_common_voice import normalized_text
from scripts.compare_aasist_validation import (
    prediction, read_jsonl, require, sha256_file, write_json, write_jsonl,
)


ROOT = preflight.ROOT
OUT = ROOT / "runs/v1_band_stats_vs_app_test173_2026-12-13"
EXCLUDED_ID = "030dd51e3678e403de34c566015a5a55ebb3940e01afe2e6be72fbcdf70400c8"
PREFLIGHT_RECORD = preflight.OUT / "preflight_blocked.json"
PREFLIGHT_SHA256 = "eaedf3c7e7b62596875d22bbee79d7a3c8125c9cd21a9f794c440c316e60529f"
SUBSET = OUT / "test_pairs_173.jsonl"
LOCK = OUT / "pre_inference_lock.json"
STARTED = OUT / "inference_started.json"
PAIRED = OUT / "paired_predictions.jsonl"
SUMMARY = OUT / "summary.json"
SOURCE_COUNTS = {"Common Voice": 173, "MMS-TTS": 58, "CosyVoice3": 57, "Llafazani": 58}
THRESHOLDS = preflight.THRESHOLDS


def subset_lines():
    """Keep the original JSONL bytes, order and per-pair metadata."""
    lines = (ROOT / preflight.TEST).read_bytes().splitlines(keepends=True)
    require(len(lines) == 174, "Expected the original 174-pair manifest.")
    kept = [line for line in lines if json.loads(line)["sentence_id"] != EXCLUDED_ID]
    require(len(kept) == 173, "Approved exclusion must identify exactly one pair.")
    return b"".join(kept)


def freeze():
    preflight.verify_pins()
    require(sha256_file(PREFLIGHT_RECORD) == PREFLIGHT_SHA256, "Prior preflight modified.")
    prior = preflight.read_json(PREFLIGHT_RECORD)
    require(prior["status"] == "blocked_text_overlap" and prior["candidate_test_inference_passes"] == 0
            and prior["validation_replay_max_abs_difference"] == 0 and prior["thresholds"] == THRESHOLDS,
            "Prior validation replay or frozen operating points differ.")
    for path, digest in prior["code_sha256"].items():
        require(sha256_file(ROOT / path) == digest, f"Validated pipeline code differs: {path}")

    train_validation = read_jsonl(ROOT / preflight.MANIFEST)
    pairs = read_jsonl(ROOT / preflight.TEST)
    require(all(normalized_text(p["sentence"]) == p["normalized_text"] for p in pairs)
            and all(normalized_text(r["text"]) == r["normalized_text"] for r in train_validation),
            "Could not reproduce the normalized text fields from the raw text.")
    rows, intersections, speakers, collisions = preflight.test_rows(train_validation)
    require(collisions == prior["punctuation_insensitive_text_collisions"]
            and len(collisions) == 1 and collisions[0]["test_sentence_id"] == EXCLUDED_ID
            and collisions[0]["test_generator"] == "CosyVoice3",
            "Full-manifest text audit differed. Stopped before inference. Matches:\n"
            + json.dumps(collisions, indent=2, ensure_ascii=False))
    preflight.verify_application(rows)
    retained = [r for r in rows if r["sentence_id"] != EXCLUDED_ID]
    require(Counter(r["source"] for r in retained) == SOURCE_COUNTS, "Unexpected retained source counts.")
    excluded_rows = [r for r in rows if r["sentence_id"] == EXCLUDED_ID]
    code_paths = (*preflight.PIPELINE_PATHS, "scripts/audit_common_voice.py",
                  "scripts/compare_aasist_validation.py", "scripts/train_masked_cnn_gemini.py",
                  Path(__file__).relative_to(ROOT).as_posix())
    manifest_bytes = subset_lines()
    OUT.mkdir(parents=True)
    SUBSET.write_bytes(manifest_bytes)
    lock = {
        "status": "frozen_before_candidate_test_inference",
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": "Author-approved paired subset of the reused v1 test, excluding both clips of one overlapping pair.",
        "original_manifest": {"path": preflight.TEST.as_posix(), "sha256": preflight.PINS[preflight.TEST], "pairs": 174},
        "subset_manifest": {"path": SUBSET.relative_to(ROOT).as_posix(), "sha256": sha256_file(SUBSET), "pairs": 173},
        "prior_preflight": {"path": PREFLIGHT_RECORD.relative_to(ROOT).as_posix(), "sha256": PREFLIGHT_SHA256},
        "text_normalization": ("Unicode NFC, casefold, and collapse whitespace. Replace every Unicode P* "
                               "character with one space and collapse whitespace again. Retain diacritics."),
        "original_punctuation_insensitive_text_collisions": collisions,
        "retained_punctuation_insensitive_text_collisions": {"train": 0, "validation": 0},
        "original_exact_overlap_counts": intersections,
        "exclusion_reason": "Same wording as a train sentence after punctuation normalization.",
        "excluded_clips": excluded_rows,
        "clip_counts": SOURCE_COUNTS,
        "common_voice_speaker_ids": len({p["speaker_id"] for p in pairs if p["sentence_id"] != EXCLUDED_ID}),
        "original_common_voice_speaker_ids": speakers,
        **{key: prior[key] for key in ("candidate_run", "epoch", "configuration", "runtime", "preprocessing",
                                      "decision_rule", "validation_operating_points", "thresholds",
                                      "thresholds_binary64", "artifact_sha256")},
        "reference_run": "run_8xs77aw2",
        "code_sha256": {path: sha256_file(ROOT / path) for path in code_paths},
        "candidate_test_inference_passes": 0,
    }
    write_json(LOCK, lock)
    print(json.dumps({"pre_inference_lock_sha256": sha256_file(LOCK),
                      "subset_manifest_sha256": lock["subset_manifest"]["sha256"], "counts": SOURCE_COUNTS}))


def frozen_inputs():
    lock = preflight.read_json(LOCK)
    preflight.verify_pins()
    require(sha256_file(SUBSET) == lock["subset_manifest"]["sha256"] and SUBSET.read_bytes() == subset_lines()
            and lock["status"] == "frozen_before_candidate_test_inference"
            and lock["thresholds"] == THRESHOLDS and lock["clip_counts"] == SOURCE_COUNTS,
            "Frozen manifest, thresholds or counts differ.")
    for path, digest in lock["code_sha256"].items():
        require(sha256_file(ROOT / path) == digest, f"Frozen code differs: {path}")

    pair_indices = {p["sentence_id"]: i for i, p in enumerate(read_jsonl(ROOT / preflight.TEST), start=1)}
    rows = []
    for pair in read_jsonl(SUBSET):
        pair_index = pair_indices[pair["sentence_id"]]
        for offset, (kind, source, label) in enumerate((
            ("real", "Common Voice", "njeri"), ("synthetic", pair["generator"], "AI"),
        )):
            record = pair[kind]
            rows.append({"clip_index": 2 * pair_index - 1 + offset, "pair_index": pair_index,
                         "sentence_id": pair["sentence_id"], "source": source, "label": label,
                         "path": record["path"], "sha256": record["sha256"]})
    require(Counter(r["source"] for r in rows) == SOURCE_COUNTS, "Unexpected frozen cohort.")
    all_reference = read_jsonl(ROOT / preflight.ARCHIVE / "run_8xs77aw2_predictions.jsonl")
    reference = []
    for row in rows:
        match = all_reference[row["clip_index"] - 1]
        require(all(match[key] == value for key, value in row.items()), "Archive clip or pair ID differs.")
        reference.append(match)
    return rows, reference


def metrics(rows, point):
    decisions = [row["predictions"][point] for row in rows]
    counts = Counter((row["label"], pred) for row, pred in zip(rows, decisions, strict=True))
    tn, fp = counts["njeri", "njeri"], counts["njeri", "AI"]
    fn, tp = counts["AI", "njeri"], counts["AI", "AI"]
    fpr, recall = fp / (tn + fp), tp / (tp + fn)
    detected = Counter(r["source"] for r, pred in zip(rows, decisions, strict=True) if r["label"] == pred == "AI")
    changes = Counter((r["predictions"]["application"], pred)
                      for r, pred in zip(rows, decisions, strict=True) if r["label"] == "njeri")
    return {
        "threshold": THRESHOLDS[point], "confusion_matrix": [[tn, fp], [fn, tp]],
        "false_alarms": {"count": fp, "total": tn + fp, "rate": fpr},
        "synthetic_detected": {"count": tp, "total": tp + fn, "recall": recall},
        "balanced_accuracy": (tn / (tn + fp) + recall) / 2,
        "by_generator": {g: {"count": detected[g], "total": SOURCE_COUNTS[g],
                             "recall": detected[g] / SOURCE_COUNTS[g]} for g in preflight.GENERATORS},
        "human_transitions_vs_application": {
            "corrected": changes["AI", "njeri"], "new_alarms": changes["njeri", "AI"],
            "remained_correct": changes["njeri", "njeri"], "remained_false_alarms": changes["AI", "AI"],
        },
    }


def verify_saved(rows, reference):
    paired = read_jsonl(PAIRED)
    for row, app, stored in zip(rows, reference, paired, strict=True):
        require(all(stored[key] == value for key, value in row.items())
                and stored["application_score_ai"] == app["score_ai"], "Saved clip ID or archived score differs.")
        score = stored["candidate_score_ai"]
        require(math.isfinite(score) and 0 <= score <= 1, "Invalid saved candidate score.")
        expected = {point: prediction(app["score_ai"] if point == "application" else score, threshold)
                    for point, threshold in THRESHOLDS.items()}
        require(expected == stored["predictions"] and expected["application"] == app["prediction"],
                "Saved decision differs from the fixed threshold or reference archive.")
    return {point: metrics(paired, point) for point in THRESHOLDS}


def score():
    require(not any(path.exists() for path in (STARTED, PAIRED, SUMMARY)), "This frozen run already started.")
    rows, reference = frozen_inputs()
    for row in rows:
        require(sha256_file(ROOT / row["path"]) == row["sha256"], "Frozen audio hash differs.")
    model, config, _ = preflight.load_model()
    lock_digest = sha256_file(LOCK)
    with STARTED.open("x", encoding="utf-8") as marker:
        json.dump({"pre_inference_lock_sha256": lock_digest,
                   "started_at_utc": datetime.now(timezone.utc).isoformat()}, marker, indent=2)
    start = perf_counter()
    scores = preflight.infer(model, config, rows)
    elapsed = perf_counter() - start
    write_jsonl(PAIRED, [
        {**row, "application_score_ai": app["score_ai"], "candidate_score_ai": score,
         "predictions": {"application": app["prediction"], "main": prediction(score, THRESHOLDS["main"]),
                         "fewer_alarms": prediction(score, THRESHOLDS["fewer_alarms"])}}
        for row, app, score in zip(rows, reference, scores, strict=True)
    ])
    write_json(SUMMARY, {
        "pre_inference_lock_sha256": lock_digest, "paired_predictions_sha256": sha256_file(PAIRED),
        "candidate_test_inference_passes": 1, "candidate_inference_seconds": elapsed,
        "pairs": 173, "clips": len(rows), "confusion_matrix_label_order": ["njeri", "AI"],
        "operating_points": verify_saved(rows, reference),
    })


def verify():
    saved = preflight.read_json(SUMMARY)
    rows, reference = frozen_inputs()
    require(saved["pre_inference_lock_sha256"] == sha256_file(LOCK)
            == preflight.read_json(STARTED)["pre_inference_lock_sha256"]
            and saved["paired_predictions_sha256"] == sha256_file(PAIRED)
            and saved["operating_points"] == verify_saved(rows, reference), "Saved summary did not reproduce.")
    print(SUMMARY.read_text(encoding="utf-8"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("freeze", "score", "verify"))
    step = parser.parse_args().step
    {"freeze": freeze, "score": score, "verify": verify}[step]()
