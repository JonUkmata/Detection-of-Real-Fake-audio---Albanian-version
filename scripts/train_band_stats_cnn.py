"""Retrain the MMS-weighted v1 CNN with masked bandwise pooling only."""

from collections import Counter
import math
from pathlib import Path
import platform
from importlib.metadata import version
from time import perf_counter

from scripts import baseline_cnn_training as training
from scripts.band_stats_cnn import BandStatsCNN
from scripts import compare_aasist_validation as common
from scripts.compare_nes2net_validation import checked_sha256
from scripts.compare_verispoof_validation import load_references
from scripts.train_masked_cnn_gemini import EXPANDED, SOURCES, evaluate, frozen_jsonl, read_json
from scripts.train_masked_cnn_mms_weighted import (
    FALSE_ALARM_CAP, VALIDATION_COUNTS, mms_weights, read_predictions, scores_at_false_alarm_cap,
)
from scripts.train_v1_cnn import to_samples


OUTPUT = Path("runs/v1_cnn_band_stats_seed44_2026-12-13")
REFERENCE = Path("runs/v1_cnn_masked_gemini_mms_weighted_seeds43_44/seed_44/mms_weighted/run_8k4pk7d0")
HISTORY_HASH = "6b14dcbb4722d2257b1d3dd54c612838c73a17e8d1f58cf9941cc7e9a7df52c9"
REFERENCE_SCORES_HASH = "f7ca81be61b0680243de53d17cb729ae386dd0c5a3322a9c5326c2205eb117ac"
VERISPOOF = Path("runs/v1_verispoof_plus_comparison_2026-12-13")


def prepare(root):
    archived = root / REFERENCE
    history_path = archived / "training_history.json"
    checked_sha256(history_path, HISTORY_HASH)
    reference = read_json(history_path)
    config = training.TrainingConfig(**reference["configuration"])
    runtime = {"python": platform.python_version(), **{
        name: version(name) for name in ("torch", "numpy", "librosa", "soundfile", "scipy")
    }}
    common.require(runtime == reference["runtime"], "Runtime differs from the weighted CNN baseline.")
    digest = common.PINNED_HASHES[common.MANIFEST]
    common.require(reference["manifest_sha256"] == digest and EXPANDED == common.MANIFEST,
                   "Training manifest differs from baseline.")
    rows = frozen_jsonl(root / EXPANDED, digest)
    groups = {split: [row for row in rows if row["split"] == split] for split in ("train", "validation")}
    counts = {split: Counter(row["source"] for row in group) for split, group in groups.items()}
    common.require(sum(map(len, groups.values())) == len(rows)
                   and counts == {"train": SOURCES, "validation": VALIDATION_COUNTS},
                   "Unexpected train or validation membership.")
    for field in ("sentence_id", "path", "sha256", "normalized_text"):
        train_values, val_values = ({row[field] for row in groups[split]} for split in groups)
        common.require(train_values.isdisjoint(val_values), f"Train/validation overlap in {field}.")
    real_speakers = [{r["speaker_id"] for r in groups[split] if r["source"] == "Common Voice"}
                     for split in groups]
    common.require(all(all(speakers) for speakers in real_speakers)
                   and real_speakers[0].isdisjoint(real_speakers[1]),
                   "Common Voice speaker IDs overlap or are missing.")
    for row in rows:
        checked_sha256(root / row["path"], row["sha256"])
    samples = {split: to_samples(root, group) for split, group in groups.items()}
    weights, policy = mms_weights(samples["train"])
    comparison = read_json(archived.parent.parent / "comparison.json")
    common.require(comparison["arms"]["mms_weighted"]["configuration"]["weighting"] == policy,
                   "Training loss weights differ from reference.")
    return config, reference, groups, counts, digest, samples, weights, policy


def paired_results(root, validation, candidate):
    weighted_path = root / REFERENCE / "validation_cap65_predictions.jsonl"
    weighted = frozen_jsonl(weighted_path, REFERENCE_SCORES_HASH)
    matched_manifest, prior = load_references()
    verispoof_summary = read_json(root / VERISPOOF / "summary.json")
    verification = read_json(root / VERISPOOF / "verification.json")
    verispoof = frozen_jsonl(root / VERISPOOF / "paired_predictions.jsonl",
                            verification["paired_predictions_sha256"])
    caps = {"candidate": scores_at_false_alarm_cap(candidate, FALSE_ALARM_CAP),
            "weighted": scores_at_false_alarm_cap(weighted, FALSE_ALARM_CAP)}
    thresholds = {name: report["threshold"] for name, report in caps.items()}
    thresholds["verispoof"] = verispoof_summary["models"]["verispoof"]["threshold"]
    paired = []
    for clip, manifest, history, weighted_row, new, teacher in zip(
        validation, matched_manifest, prior, weighted, candidate, verispoof, strict=True
    ):
        common.require(all(clip[key] == row[key] for key in common.MATCH_FIELDS
                           for row in (manifest, history, weighted_row, new, teacher)),
                       "Validation prediction ID, source, label, path or SHA-256 mismatch.")
        scores = {"candidate": new["score_ai"], "weighted": weighted_row["score_ai"],
                  "verispoof": teacher["verispoof_score_ai"]}
        common.require(all(map(math.isfinite, scores.values())), "Nonfinite score.")
        paired.append({**{field: clip[field] for field in common.MATCH_FIELDS},
                       **{f"{name}_score_ai": score for name, score in scores.items()},
                       **{f"{name}_prediction": common.prediction(score, thresholds[name])
                          for name, score in scores.items()}})
        common.require(paired[-1]["weighted_prediction"] == weighted_row["prediction"]
                       and paired[-1]["verispoof_prediction"] == teacher["verispoof_prediction"],
                       "An archived operating point did not reproduce.")
    return paired, thresholds, caps


def verify_saved(path, thresholds):
    rows = common.read_jsonl(path)
    common.require(len(rows) == 900 and Counter(r["source"] for r in rows) == VALIDATION_COUNTS
                   and len({(r["sentence_id"], r["source"]) for r in rows}) == 900,
                   "Expected 900 unique validation predictions.")
    models = {}
    for name, threshold in thresholds.items():
        common.require(all(r[f"{name}_prediction"] == common.prediction(r[f"{name}_score_ai"], threshold)
                           for r in rows), f"Persisted decisions mismatch for {name}.")
        models[name] = common.metrics(rows, name, threshold)
        neg = [r[f"{name}_score_ai"] for r in rows if r["label"] == "njeri"]
        pos = [r[f"{name}_score_ai"] for r in rows if r["label"] == "AI"]
        ba = (sum(s < threshold for s in neg) + sum(s >= threshold for s in pos)) / 900
        auc = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (450 * 450)
        common.require(math.isclose(ba, models[name]["balanced_accuracy"])
                       and math.isclose(auc, models[name]["roc_auc"]),
                       f"Independent metric mismatch for {name}.")
    changes = {}
    for source in (*VALIDATION_COUNTS, "overall"):
        transitions = Counter((r["weighted_prediction"] != r["label"], r["candidate_prediction"] != r["label"])
                              for r in rows if source == "overall" or r["source"] == source)
        changes[source] = {"weighted_errors_corrected": transitions[True, False],
                           "candidate_errors_added": transitions[False, True]}
    return models, changes


def main():
    root = common.ROOT
    output = root / OUTPUT
    common.require(not output.exists(), f"Run directory already exists: {output}")
    start = perf_counter()
    config, reference, groups, counts, digest, samples, weights, weighting = prepare(root)
    output.mkdir(parents=True)
    print("Verified 8,950 train and 900 validation files and split separation.", flush=True)
    common.write_json(output / "protocol.json", {
        "candidate": "BandStatsCNN", "change": "masked bandwise mean/std pooling and corresponding linear input",
        "baseline": REFERENCE.as_posix(), "config": vars(config), "weighting": weighting,
        "manifest_sha256": digest, "split_counts": counts, "verified_audio": {k: len(v) for k, v in groups.items()},
        "false_alarm_cap": FALSE_ALARM_CAP, "test_audio_decoded": 0,
    })
    cache = {}
    with (output / "epoch_progress.jsonl").open("x", encoding="utf-8") as progress:
        import json

        def record(epoch):
            progress.write(json.dumps(epoch, allow_nan=False) + "\n")
            progress.flush()

        history, run_dir = training.train_baseline(
            root, config, output, EXPANDED, sample_weights=weights,
            manifest_loader=lambda *_: (samples, counts, digest),
            epoch_callback=record, model_factory=BandStatsCNN, include_lengths=True, mel_cache=cache,
        )
    for field in ("configuration", "preprocessing", "train_epoch_order_sha256", "manifest_sha256",
                  "optimizer", "loss", "checkpoint_selection", "threshold_selection", "split_counts_by_source"):
        common.require(history[field] == reference[field], f"Training control differs: {field}")
    validation = groups["validation"]
    checkpoint = (run_dir / "checkpoint.pt").relative_to(root)
    selected = history["selected"]
    replay = evaluate(root, checkpoint, config, validation, cache, selected, run_dir, model_factory=BandStatsCNN)
    candidate, _ = read_predictions(root, checkpoint, replay, validation, selected["threshold"])
    paired, thresholds, caps = paired_results(root, validation, candidate)
    paired_path = output / "paired_predictions.jsonl"
    common.write_jsonl(paired_path, paired)
    models, changes = verify_saved(paired_path, thresholds)
    for name, cap in caps.items():
        common.require(cap["common_voice_false_alarms"] == models[name]["common_voice_false_alarms"],
                       f"False-alarm count differs after rereading {name}.")
    summary = {
        "scope": "exploratory same-validation comparison; no test used",
        "checkpoint": checkpoint.as_posix(), "checkpoint_sha256": replay["checkpoint_sha256"],
        "candidate_selected": selected, "reference_selected": reference["selected"], "caps": caps,
        "models": models, "weighted_cnn_paired_errors": changes,
        "verified_rows": len(paired), "paired_predictions_sha256": common.sha256_file(paired_path),
        "wall_seconds": perf_counter() - start,
    }
    common.write_json(output / "summary.json", summary)
    print(f"Verified results saved to {output / 'summary.json'}.", flush=True)


if __name__ == "__main__":
    main()
