"""Verify local v1 validation inputs and compare returned VeriSpoof-Plus scores."""

import argparse
from collections import Counter
import json
from math import isclose, isfinite
from pathlib import Path

import numpy as np
import soundfile as sf

from scripts import compare_aasist_validation as prior
from scripts.compare_nes2net_validation import AASIST_THRESHOLD, checked_sha256, load_archives


COMMIT = "cd98143d59bdf0e90276ab792e8df240cd76020b"
REVISION = "ef5b12112da17e0949b5e19fe0f9f198c9570fd9"
QWEN_REVISION = "bcd2b5b7f32b480ab5790554cfa8347f246a14f3"
NES_ARCHIVE = Path("runs/v1_nes2net_comparison_2026-12-12/paired_predictions.jsonl")
NES_SHA = "12a14217a818dc5108d32299dd24eb3bdb6a321141aac486b2866594804d2cfc"
THRESHOLDS = {"cnn": prior.CNN_THRESHOLD, "aasist": AASIST_THRESHOLD, "nes2net": -4.067438125610351}
RUN = prior.ROOT / "runs/v1_verispoof_plus_preflight_2026-12-12"


def load_references():
    manifest, archived = load_archives()
    nes_path = prior.ROOT / NES_ARCHIVE
    checked_sha256(nes_path, NES_SHA)
    nes = prior.read_jsonl(nes_path)
    for clip, archive, row in zip(manifest, archived, nes, strict=True):
        prior.require(all(clip[field] == row[field] for field in prior.MATCH_FIELDS),
                      "Nes2Net archive ID or audio mismatch.")
        for model in ("cnn", "aasist"):
            prior.require(all(row[f"{model}_{field}"] == archive[f"{model}_{field}"]
                              for field in ("score_ai", "prediction")), f"Conflicting {model} archives.")
        for model, threshold in THRESHOLDS.items():
            score = row[f"{model}_score_ai"]
            prior.require(isfinite(score) and row[f"{model}_prediction"] == prior.prediction(score, threshold),
                          f"Invalid archived {model} decision.")
    return manifest, nes


def prepare():
    manifest, reference = load_references()
    profile = Counter()
    bytes_total = 0
    rows = []
    for clip in manifest:
        path = prior.ROOT / clip["path"]
        checked_sha256(path, clip["sha256"])
        audio, rate = sf.read(path, dtype="float32", always_2d=True)
        prior.require(audio.size > 0 and rate > 0 and np.isfinite(audio).all() and np.any(audio),
                      f"Invalid waveform: {clip['path']}")
        profile[(clip["source"], rate, audio.shape[1])] += 1
        bytes_total += path.stat().st_size
        rows.append({**{field: clip[field] for field in prior.MATCH_FIELDS}, "split": "validation"})

    RUN.mkdir(parents=True, exist_ok=False)
    handoff = RUN / "validation_manifest.jsonl"
    prior.write_jsonl(handoff, rows)
    preflight = {
        "status": "local inputs verified; GPU inference pending",
        "scope": "v1 validation only",
        "official_repository": "https://github.com/swagshaw/verispoof",
        "official_commit": COMMIT,
        "checkpoint": "AustinXiao/VeriSpoof-Plus",
        "checkpoint_revision": REVISION,
        "qwen_preprocessing_revision": QWEN_REVISION,
        "project_manifest_sha256": prior.PINNED_HASHES[prior.MANIFEST],
        "validation_manifest_sha256": prior.sha256_file(handoff),
        "validation_clips_verified_and_decoded": len(rows),
        "audio_total_bytes": bytes_total,
        "source_formats": [{"source": source, "sample_rate": rate, "channels": channels, "clips": count}
                           for (source, rate, channels), count in sorted(profile.items())],
        "archived_reference_metrics": {name: prior.metrics(reference, name, threshold)
                                       for name, threshold in THRESHOLDS.items()},
    }
    prior.write_json(RUN / "preflight.json", preflight)
    print(json.dumps(preflight, indent=2))


def verified_scores(rows, expected):
    expected_ids = {(row["sentence_id"], row["source"]): row for row in expected}
    found = {}
    for row in rows:
        key = row["sentence_id"], row["source"]
        clip = expected_ids.get(key)
        prior.require(clip is not None and key not in found
                      and row["audio_sha256"] == clip["sha256"], f"Unexpected or duplicate score ID: {key}")
        score = row["score"]
        prior.require(type(score) in (float, int) and isfinite(score)
                      and row["official_label"] == ("spoof" if score > 0 else "bonafide"),
                      f"Invalid official score or label: {key}")
        found[key] = float(score)
    prior.require(len(found) == len(expected_ids), "Incorrect score coverage.")
    return [found[(row["sentence_id"], row["source"])] for row in expected]


def verify_paired(path, report):
    """Independently check the published scores and metrics after JSONL serialization."""
    rows = prior.read_jsonl(path)
    negative = [row for row in rows if row["label"] == "njeri"]
    positive = [row for row in rows if row["label"] == "AI"]
    prior.require(len(negative) == len(positive) == 450, "Unbalanced or incomplete paired results.")
    for model, metrics in report["models"].items():
        score = f"{model}_score_ai"
        pred = f"{model}_prediction"
        for row in rows:
            prior.require(row[pred] == prior.prediction(row[score], metrics["threshold"]),
                          f"Persisted {model} decision mismatch.")
        false_alarms = sum(row[pred] == "AI" for row in negative)
        hits = Counter(row["source"] for row in positive if row[pred] == "AI")
        auc = sum((p[score] > n[score]) + 0.5 * (p[score] == n[score])
                  for p in positive for n in negative) / (450 * 450)
        prior.require(false_alarms == metrics["common_voice_false_alarms"]
                      and isclose((450 - false_alarms + hits.total()) / 900, metrics["balanced_accuracy"])
                      and isclose(auc, metrics["roc_auc"])
                      and all(hits[src] == value["detected"] for src, value in metrics["recall_by_generator"].items()),
                      f"Independent metric mismatch for {model}.")
    cap = report["verispoof_cap"]
    lower = sum(row["verispoof_score_ai"] >= cap["immediately_lower_threshold"] for row in negative)
    prior.require(cap["common_voice_false_alarms"] <= 65 < lower
                  and lower == cap["false_alarms_at_immediately_lower_threshold"], "Threshold minimum mismatch.")
    for source, counts in report["cnn_error_changes"].items():
        subset = [row for row in rows if row["source"] == source or source == "overall"]
        corrected = sum(row["cnn_prediction"] != row["label"] == row["verispoof_prediction"] for row in subset)
        added = sum(row["verispoof_prediction"] != row["label"] == row["cnn_prediction"] for row in subset)
        prior.require(counts == {"corrected": corrected, "added": added}, f"Wrong error changes for {source}.")
    return {"verified_rows": len(rows), "paired_predictions_sha256": prior.sha256_file(path)}


def compare(returned, output):
    manifest, reference = load_references()
    returned_run = json.loads((returned / "run.json").read_text(encoding="utf-8"))
    local_preflight = json.loads((RUN / "preflight.json").read_text(encoding="utf-8"))
    for key in ("official_commit", "checkpoint_revision", "qwen_preprocessing_revision", "validation_manifest_sha256"):
        prior.require(returned_run[key] == local_preflight[key], f"Returned run has wrong {key}.")
    prior.require(returned_run["native_bf16"] is True and returned_run["smoke_count"] == 8
                  and returned_run["full_count"] == 900, "Returned GPU run is incomplete.")
    smoke_expected = [row for source in prior.COUNTS
                      for row in [clip for clip in manifest if clip["source"] == source][:2]]
    for name in ("smoke_scores.jsonl", "verispoof_scores.jsonl"):
        checked_sha256(returned / name, returned_run["artifact_sha256"][name])
    smoke = verified_scores(prior.read_jsonl(returned / "smoke_scores.jsonl"), smoke_expected)
    scores = verified_scores(prior.read_jsonl(returned / "verispoof_scores.jsonl"), manifest)

    cap = prior.scores_at_false_alarm_cap([{"source": row["source"], "score_ai": score}
                                          for row, score in zip(manifest, scores, strict=True)], prior.FALSE_ALARM_CAP)
    threshold = cap["threshold"]
    paired = [{**row, "verispoof_score_ai": score, "verispoof_prediction": prior.prediction(score, threshold)}
              for row, score in zip(reference, scores, strict=True)]
    changes = {}
    for source in (*prior.COUNTS, "overall"):
        counts = Counter((row["cnn_prediction"] != row["label"], row["verispoof_prediction"] != row["label"])
                         for row in paired if row["source"] == source or source == "overall")
        changes[source] = {"corrected": counts[True, False], "added": counts[False, True]}
    by_id = {(row["sentence_id"], row["source"]): score for row, score in zip(manifest, scores, strict=True)}
    report = {
        "scope": "exploratory v1 validation; threshold selection and evaluation use the same validation set",
        "models": {name: prior.metrics(paired, name, thr)
                   for name, thr in {**THRESHOLDS, "verispoof": threshold}.items()},
        "verispoof_cap": cap,
        "cnn_error_changes": changes,
        "smoke_vs_full_max_abs_score_difference": max(
            abs(value - by_id[(row["sentence_id"], row["source"])])
            for row, value in zip(smoke_expected, smoke, strict=True)),
        "gpu_run": returned_run,
    }
    output.mkdir(parents=True, exist_ok=False)
    path = output / "paired_predictions.jsonl"
    prior.write_jsonl(path, paired)
    verification = verify_paired(path, report)
    prior.write_json(output / "verification.json", verification)
    prior.write_json(output / "summary.json", report)
    print(json.dumps(report["models"], indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    commands.add_parser("prepare")
    comparison = commands.add_parser("compare")
    comparison.add_argument("returned", type=Path)
    comparison.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare()
    else:
        compare(args.returned, args.output)


if __name__ == "__main__":
    main()
