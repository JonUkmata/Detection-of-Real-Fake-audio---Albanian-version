"""Train the masked v1 CNN and compare both checkpoints on validation only."""

from dataclasses import asdict
from functools import partial
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from scripts.audio_features import DB_FLOOR, pad_log_mels
from scripts.audit_v1_cnn_errors import (
    CHECKPOINT_HASH, MANIFEST_HASH, RUN, THRESHOLD, csv_bytes, load_frozen_validation,
    read_validation_audio, threshold_result, verify_replay,
)
from scripts.baseline_cnn import PROJECT_ROOT
from scripts.baseline_cnn_training import TrainingConfig, train_baseline
from scripts.build_v1_cnn_manifest import MANIFEST, json_bytes, sha256_file, write_file
from scripts.compare_v1_cnn_padding import (
    BASE_FRAMES, LONG_FRAMES, PADDING_VALUE, checked_long_padding, compare_by_source, predictions,
)
from scripts.masked_v1_cnn import MaskedSmallCNN, time_mask
from scripts.train_v1_cnn import load_manifest, to_samples


OUTPUT = Path("runs/v1_cnn_masked_seed42")
LOGIT_TOLERANCE = 1e-5
ROW_FIELDS = ("sentence_id", "path", "source", "label")


def load_samples(root, manifest_path):
    rows, counts, digest, _ = load_manifest(root, manifest_path)
    if digest != MANIFEST_HASH:
        raise ValueError("Expected the frozen v1 manifest.")
    return {split: to_samples(root, group) for split, group in rows.items()}, counts, digest


def validation_batches(root, rows, config, *, mel_cache=None):
    for start in range(0, len(rows), config.batch_size):
        batch = rows[start:start + config.batch_size]
        if mel_cache is None:
            mels = [read_validation_audio(root, row)[2] for row in batch]
        else:
            mels = [mel_cache[root / row["path"]] for row in batch]
        lengths = torch.tensor([mel.shape[-1] for mel in mels])
        if (lengths < 2).any():
            raise ValueError("Each clip must contain a complete two-frame pooling window.")
        base = pad_log_mels(mels, frames=BASE_FRAMES)
        longer = checked_long_padding(mels, base)
        inputs = [torch.from_numpy(x).contiguous(memory_format=torch.channels_last) for x in (base, longer)]
        yield batch, lengths, inputs


def signed_difference(activations, lengths):
    left, right = activations
    difference = left - right[..., :left.shape[-1]]
    return difference.masked_fill(~time_mask(left, lengths), 0).abs().amax(dim=(1, 2, 3)).tolist()


@torch.inference_mode()
def probe(root, rows, config, output):
    torch.manual_seed(config.seed)
    model = MaskedSmallCNN(mask_before_second=False).to(memory_format=torch.channels_last).eval()
    records = []
    for batch, lengths, inputs in validation_batches(root, rows, config):
        pooled_lengths = lengths // model[2].stride
        pooled = [model.first_block(features) for features in inputs]
        model.mask_before_second = False
        projected = [model.second_block(features, pooled_lengths) for features in pooled]
        model.mask_before_second = True
        masked = [model.second_block(features, pooled_lengths) for features in pooled]
        differences = {
            "max_abs_valid_activation_delta_after_maxpool": signed_difference(pooled, pooled_lengths),
            "max_abs_valid_activation_delta_after_conv2_final_mask_only": signed_difference(
                projected, pooled_lengths
            ),
            "max_abs_valid_activation_delta_after_conv2_with_boundary_mask": signed_difference(
                masked, pooled_lengths
            ),
        }
        for key, activations in (("final_mask_only", projected), ("with_boundary_mask", masked)):
            left, right = (model.classify(x, pooled_lengths).squeeze(1) for x in activations)
            differences[f"logit_delta_{key}"] = (right.double() - left.double()).tolist()
        for index, row in enumerate(batch):
            records.append({**{key: row[key] for key in ROW_FIELDS},
                            "valid_input_frames": int(lengths[index]),
                            **{key: values[index] for key, values in differences.items()}})
    fields = [key for key in records[0] if key.startswith(("max_abs_", "logit_delta_"))]
    use_boundary_mask = max(abs(row["logit_delta_final_mask_only"]) for row in records) > LOGIT_TOLERANCE
    summary = {
        "manifest_sha256": MANIFEST_HASH, "configuration": asdict(config),
        "checkpoint": "untrained seed-42 initialization in eval mode",
        "validation_clips": len(records), "shared_frames_bitwise_verified_clips": len(records),
        "absolute_logit_tolerance": LOGIT_TOLERANCE,
        "max_absolute_deltas": {key: max(abs(row[key]) for row in records) for key in fields},
        "clips_above_logit_tolerance": {
            key: sum(abs(row[key]) > LOGIT_TOLERANCE for row in records)
            for key in fields if key.startswith("logit_delta_")
        },
        "largest_final_only_logit_delta_clip": max(
            records, key=lambda row: abs(row["logit_delta_final_mask_only"])
        ),
        "train_with_boundary_mask": use_boundary_mask,
    }
    write_file(output / "pretraining_probe.csv", csv_bytes(records, tuple(records[0])))
    write_file(output / "pretraining_probe.json", json_bytes(summary))
    print(json.dumps(summary, indent=2), flush=True)
    if summary["max_absolute_deltas"]["logit_delta_with_boundary_mask"] > LOGIT_TOLERANCE:
        raise ValueError("Boundary mask did not resolve pre-training padding sensitivity.")
    return use_boundary_mask


def save_comparison(output, records, threshold):
    report = {"threshold": threshold}
    tagged = []
    for row in records:
        tagged.append({
            **row,
            "delta_logit": row["logit_1601"] - row["logit_1337"],
            "delta_probability": row["probability_1601"] - row["probability_1337"],
            **{f"prediction_{width}": "AI" if row[f"probability_{width}"] >= threshold else "njeri"
               for width in (BASE_FRAMES, LONG_FRAMES)},
        })
    for width in (BASE_FRAMES, LONG_FRAMES):
        report[f"metrics_{width}"] = threshold_result([
            {"source": row["source"], "score_ai": row[f"probability_{width}"]} for row in tagged
        ], threshold)
    report["by_source"] = compare_by_source(tagged)
    report["max_absolute_logit_delta"] = max(abs(row["delta_logit"]) for row in tagged)
    report["max_absolute_probability_delta"] = max(abs(row["delta_probability"]) for row in tagged)
    data = csv_bytes(tagged, tuple(tagged[0]))
    write_file(output, data)
    report["per_clip_csv_sha256"] = hashlib.sha256(data).hexdigest()
    return report


@torch.inference_mode()
def padding_predictions(root, validation, config, models, *, mel_cache=None):
    """Evaluate both widths on the same batches for each checkpoint."""
    records_by_model = {name: [] for name in models}
    for batch, lengths, inputs in validation_batches(root, validation, config, mel_cache=mel_cache):
        for name, (model, include_lengths) in models.items():
            args = (lengths,) if include_lengths else ()
            logits = [model(features, *args).squeeze(1).double() for features in inputs]
            if not all(torch.isfinite(values).all() for values in logits):
                raise ValueError("Nonfinite validation scores.")
            probabilities = [torch.sigmoid(values) for values in logits]
            for index, row in enumerate(batch):
                records_by_model[name].append({
                    **{key: row[key] for key in ROW_FIELDS}, "audio_sha256": row["sha256"],
                    "valid_input_frames": int(lengths[index]),
                    **{f"{field}_{width}": float(values[column][index])
                       for field, values in (("logit", logits), ("probability", probabilities))
                       for column, width in enumerate((BASE_FRAMES, LONG_FRAMES))},
                })
    return records_by_model


def evaluate(root, output, validation, archived, baseline, masked, config, selected):
    records = padding_predictions(root, validation, config, {"baseline": (baseline, False), "masked": (masked, True)})
    baseline_rows, masked_rows = records["baseline"], records["masked"]
    archive_error = verify_replay(
        predictions(validation, [row["probability_1337"] for row in baseline_rows]), archived
    )
    baseline_report = save_comparison(output / "baseline_padding.csv", baseline_rows, THRESHOLD)
    masked_report = save_comparison(output / "masked_padding.csv", masked_rows, selected["threshold"])
    if masked_report["metrics_1337"]["confusion_matrix"] != selected["confusion_matrix"]:
        raise ValueError("Reloaded masked checkpoint does not reproduce the selected validation matrix.")
    return archive_error, baseline_report, masked_report


def main(root=PROJECT_ROOT):
    started = perf_counter()
    output = root / OUTPUT
    output.mkdir(parents=True, exist_ok=True)
    validation, archived, baseline, baseline_config = load_frozen_validation(root)
    config = TrainingConfig(**baseline_config)
    if config != TrainingConfig(mel_frames=BASE_FRAMES):
        raise ValueError("Unexpected v1 baseline training budget.")
    print("Running the pre-training padding probe on 900 validation clips.", flush=True)
    boundary = probe(root, validation, config, output)
    model_factory = partial(MaskedSmallCNN, mask_before_second=boundary)
    training_started = perf_counter()
    with (output / "epoch_progress.jsonl").open("a", encoding="utf-8") as stream:
        def record_epoch(epoch):
            event = {**epoch, "elapsed_train_seconds": perf_counter() - training_started}
            stream.write(json.dumps(event, allow_nan=False) + "\n")
            stream.flush()

        result, run_dir = train_baseline(
            root, config, output, MANIFEST, manifest_loader=load_samples, epoch_callback=record_epoch,
            model_factory=model_factory, include_lengths=True,
        )
    training_seconds = perf_counter() - training_started
    baseline_history = json.loads((root / RUN / "training_history.json").read_bytes())
    control_fields = ("initial_state_sha256", "train_epoch_order_sha256", "split_counts_by_source",
                      "configuration", "manifest_sha256", "preprocessing", "optimizer", "loss",
                      "threshold_selection", "checkpoint_selection", "runtime")
    for key in control_fields:
        if result[key] != baseline_history[key]:
            raise ValueError(f"Masked and baseline training differ in {key}.")
    checkpoint_path = run_dir / "checkpoint.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    masked = model_factory().to(memory_format=torch.channels_last).eval()
    masked.load_state_dict(checkpoint["model_state_dict"])
    archive_error, baseline_report, masked_report = evaluate(
        root, run_dir, validation, archived, baseline, masked, config, checkpoint["selected"]
    )
    if sha256_file(root / RUN / "checkpoint.pt") != CHECKPOINT_HASH:
        raise ValueError("Frozen baseline checkpoint changed.")
    report = {
        "run_directory": run_dir.relative_to(root).as_posix(),
        "manifest_sha256": MANIFEST_HASH, "configuration": asdict(config), "matched_baseline_fields": control_fields,
        "baseline_checkpoint_sha256": CHECKPOINT_HASH, "masked_checkpoint_sha256": sha256_file(checkpoint_path),
        "baseline_archive_max_score_error": archive_error, "masked_selected": checkpoint["selected"],
        "train_with_boundary_mask": boundary, "validation_clips": len(validation),
        "shared_frames_bitwise_verified_clips": len(validation),
        "shared_frames_per_clip": BASE_FRAMES, "extra_right_padding_frames_per_clip": LONG_FRAMES - BASE_FRAMES,
        "pad_value_db": DB_FLOOR, "normalized_pad_value": PADDING_VALUE,
        "training_seconds_including_log_mel": training_seconds, "total_seconds": perf_counter() - started,
        "test_audio_decoded": 0, "baseline": baseline_report, "masked": masked_report,
    }
    write_file(run_dir / "comparison.json", json_bytes(report))
    write_file(output / "latest_comparison.json", json_bytes(report), replace=True)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
