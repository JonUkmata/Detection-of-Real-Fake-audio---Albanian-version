"""Run and independently verify seed-42 SmallCNN on v1 train and validation."""

from collections import Counter
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from scripts import baseline_cnn_training as baseline
from scripts.baseline_cnn import (
    AudioSample, PROJECT_ROOT, SmallCNN, prepare_training_batch, train_one_pass,
)
from scripts.build_v1_cnn_manifest import (
    AUDIT, BATCHES, MANIFEST, OUTPUT, QUOTA, json_bytes, sha256_file, write_file,
)


RUNS = Path("runs/v1_cnn_seed42")


def load_manifest(root, manifest_path=MANIFEST):
    content = (root / manifest_path).read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    audit = json.loads((root / AUDIT).read_text(encoding="utf-8"))
    if audit["status"] != "verified" or digest != audit["manifest_sha256"]:
        raise ValueError("The joined manifest requires a matching, passing audit.")
    rows = {split: [] for split in QUOTA}
    counts = {split: Counter() for split in QUOTA}
    source_labels = {"Common Voice": "njeri", **dict.fromkeys(BATCHES, "AI")}
    for line in content.splitlines():
        row = json.loads(line)
        if row["split"] not in rows or source_labels.get(row["source"]) != row["label"]:
            raise ValueError(f"Unexpected manifest split, source or label: {row['sentence_id']}")
        rows[row["split"]].append(row)
        counts[row["split"]][row["source"]] += 1
    if counts != audit["counts"] or {split: len(group) for split, group in rows.items()} != {
        "train": 7200, "validation": 900
    }:
        raise ValueError("The audited manifest counts differ from the training quotas.")
    return rows, counts, digest, audit


def to_samples(root, rows):
    return [AudioSample(root / item["path"], item["source"], int(item["label"] == "AI")) for item in rows]


def smoke(root, rows, config, digest):
    """Decode three matched pairs, then perform one optimizer step on train."""
    picked = {}
    for row in rows:
        picked.setdefault(row["pair_generator"], row["sentence_id"])
    probe_rows = [row for row in rows if row["sentence_id"] in picked.values()]
    torch.set_num_threads(config.cpu_threads)
    features, labels, sources = prepare_training_batch(to_samples(root, probe_rows))
    if len(probe_rows) != 6 or sum(labels.tolist()) != 3 or len({x[0] for x in sources}) != 4:
        raise ValueError("The smoke batch did not cover all four audio sources.")
    padding = torch.full((len(labels), 1, features.shape[2], config.mel_frames), -1.0)
    padding[..., :features.shape[-1]] = features
    result = train_one_pass(padding, labels, batch_size=config.batch_size)
    if len(result.losses) != 1:
        raise ValueError("The smoke test did not run exactly one training batch.")
    report = {
        "status": "passed", "manifest_sha256": digest, "sample_ids": sorted(set(picked.values())),
        "decoded_by_source_and_original_rate": [
            {"source": source, "rate_hz": rate, "count": count}
            for (source, rate), count in sorted(sources.items())
        ],
        "tensor_shape": list(padding.shape), **asdict(result),
    }
    print("Smoke test passed:", json.dumps(report, ensure_ascii=True), flush=True)
    return report


def verify_checkpoint(root, run_dir, rows, result):
    path = run_dir / "checkpoint.pt"
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if any(checkpoint[key] != result[key] for key in ("manifest_sha256", "configuration", "selected")):
        raise ValueError("Checkpoint metadata differs from the training report.")
    config = baseline.TrainingConfig(**checkpoint["configuration"])
    model = SmallCNN().to(memory_format=torch.channels_last)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    samples = to_samples(root, rows)
    labels, batches = baseline._make_batches(samples, config.mel_frames, config.batch_size)
    scores = []
    with torch.inference_mode():
        for features, _ in batches(torch.arange(len(labels))):
            scores.extend(torch.sigmoid(model(features).squeeze(1).double()).tolist())
    selected = result["selected"]
    threshold = selected["threshold"]
    predicted = np.array(scores) >= threshold
    truth = labels.numpy().astype(bool)
    matrix = [[int(((truth == actual) & (predicted == guess)).sum()) for guess in (False, True)]
              for actual in (False, True)]
    hits = Counter(row["source"] for item, row in enumerate(rows) if predicted[item] and truth[item])
    denominators = Counter(row["source"] for row in rows if row["label"] == "AI")
    recalls = {source: {"detected": hits[source], "total": total}
               for source, total in sorted(denominators.items())}
    if matrix != selected["confusion_matrix"] or any(
        c["total"] - c["detected"] != selected["synthetic_as_human"][source] for source, c in recalls.items()
    ):
        raise ValueError("Reloaded validation predictions differ from the selected epoch.")
    [(tn, fp), (fn, tp)] = matrix
    if (tn / (tn + fp) + tp / (tp + fn)) / 2 != selected["balanced_accuracy"]:
        if not np.isclose((tn / (tn + fp) + tp / (tp + fn)) / 2, selected["balanced_accuracy"],
                          rtol=0, atol=1e-15):
            raise ValueError("Reloaded validation balanced accuracy differs.")
    rows_with_predictions = [
        {**{field: row[field] for field in ("sentence_id", "path", "source", "label")},
         "score_ai": score, "prediction": baseline.LABEL_ORDER[int(guess)]}
        for row, score, guess in zip(rows, scores, predicted, strict=True)
    ]
    predictions = b"".join((json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8")
                           for row in rows_with_predictions)
    write_file(run_dir / "validation_predictions.jsonl", predictions)
    return {
        "checkpoint_sha256": sha256_file(path), "validation_predictions_sha256": hashlib.sha256(predictions).hexdigest(),
        "validation_examples": len(rows), "confusion_matrix": matrix, "human_false_positives": fp,
        "human_total": tn + fp, "ai_detected_by_generator": recalls,
    }


def train_v1(root=PROJECT_ROOT):
    started = perf_counter()
    rows, counts, digest, audit = load_manifest(root)
    config = baseline.TrainingConfig(seed=42)
    config = replace(config, mel_frames=max(config.mel_frames, audit["max_mel_frames"]))
    smoke_record = smoke(root, rows["train"], config, digest)
    write_file(root / OUTPUT / "smoke.json", json_bytes(smoke_record))
    launcher_dir = root / RUNS
    launcher_dir.mkdir(parents=True, exist_ok=True)
    progress = launcher_dir / "epoch_progress.jsonl"

    def verified_loader(project_root, manifest_path):
        loaded, audited_counts, actual, _ = load_manifest(project_root, manifest_path)
        if actual != digest:
            raise ValueError("Training manifest changed after the smoke test.")
        return {split: to_samples(project_root, group) for split, group in loaded.items()}, audited_counts, actual

    print(f"Starting seed-42 run, manifest SHA-256 {digest}, configuration {asdict(config)}", flush=True)
    training_started = perf_counter()
    with progress.open("a", encoding="utf-8") as log:
        def record_epoch(record):
            event = {**record, "run_started_at_perf_counter": training_started,
                     "elapsed_train_seconds": perf_counter() - training_started}
            log.write(json.dumps(event, allow_nan=False) + "\n")
            log.flush()

        result, run_dir = baseline.train_baseline(
            root, config, launcher_dir, MANIFEST,
            manifest_loader=verified_loader, epoch_callback=record_epoch,
        )
    training_seconds = perf_counter() - training_started
    verification = verify_checkpoint(root, run_dir, rows["validation"], result)
    report = {
        "run_directory": run_dir.relative_to(root).as_posix(), "manifest_sha256": digest,
        "configuration": result["configuration"], "counts": counts, "selected": result["selected"],
        "training_seconds_including_log_mel": training_seconds,
        "total_seconds_including_smoke_and_verification": perf_counter() - started,
        "smoke": smoke_record, "verification": verification, "test_audio_decoded": 0,
    }
    write_file(run_dir / "verified_summary.json", json_bytes(report))
    write_file(launcher_dir / "latest_verified_run.json", json_bytes(report), replace=True)
    print(json.dumps(report, indent=2), flush=True)
    return report


if __name__ == "__main__":
    train_v1()
