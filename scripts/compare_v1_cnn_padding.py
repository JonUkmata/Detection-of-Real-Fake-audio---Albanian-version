"""Measure a right-padding-only intervention on the frozen v1 validation run."""

from collections import Counter
import hashlib
import json

import numpy as np
import torch

from scripts.audio_features import DB_FLOOR, N_MELS, pad_log_mels
from scripts.audit_v1_cnn_errors import (
    ARCHIVE_HASH, CHECKPOINT_HASH, EXPECTED_COUNTS, MANIFEST_HASH, RUN, THRESHOLD,
    csv_bytes, load_frozen_validation, read_validation_audio, threshold_result, verify_replay,
)
from scripts.baseline_cnn import PROJECT_ROOT
from scripts.build_v1_cnn_manifest import json_bytes, write_file


OUTPUT = RUN / "validation_padding_comparison"
BASE_FRAMES = 1337
LONG_FRAMES = 1601
PADDING_VALUE = DB_FLOOR / abs(DB_FLOOR)


def checked_long_padding(spectrograms, base):
    extended = pad_log_mels(spectrograms, frames=LONG_FRAMES)
    if base.shape != (len(spectrograms), 1, N_MELS, BASE_FRAMES):
        raise ValueError("Unexpected baseline input shape.")
    if not np.array_equal(base.view(np.uint32), extended[..., :BASE_FRAMES].view(np.uint32)):
        raise ValueError("Shared feature frames differ bitwise.")
    if not np.all(extended[..., BASE_FRAMES:] == PADDING_VALUE):
        raise ValueError("The extra suffix contains a value other than normalized padding.")
    return extended


def infer(model, features):
    with torch.inference_mode():
        inputs = torch.from_numpy(features).contiguous(memory_format=torch.channels_last)
        logits = model(inputs).squeeze(1).double()
        scores = torch.sigmoid(logits).tolist()
    if len(scores) != len(features) or not np.isfinite(scores).all():
        raise ValueError("Expected one finite probability per clip.")
    return scores


def predictions(rows, scores):
    return [
        {**{field: row[field] for field in ("sentence_id", "path", "source", "label")},
         "score_ai": score, "prediction": "AI" if score >= THRESHOLD else "njeri"}
        for row, score in zip(rows, scores, strict=True)
    ]


def compare_by_source(rows):
    counts = {}
    for source in ("All", *EXPECTED_COUNTS):
        subset = rows if source == "All" else [row for row in rows if row["source"] == source]
        changes = Counter((row["prediction_1337"], row["prediction_1601"]) for row in subset)
        delta = np.array([row["delta_probability"] for row in subset])
        counts[source] = {
            "clips": len(subset), "njeri_to_ai": changes["njeri", "AI"],
            "ai_to_njeri": changes["AI", "njeri"],
            "flagged_ai_1337": changes["AI", "njeri"] + changes["AI", "AI"],
            "flagged_ai_1601": changes["njeri", "AI"] + changes["AI", "AI"],
            "score_increased": int((delta > 0).sum()), "score_decreased": int((delta < 0).sum()),
            "score_unchanged": int((delta == 0).sum()),
            "mean_delta": float(delta.mean()), "median_delta": float(np.median(delta)),
            "mean_absolute_delta": float(np.abs(delta).mean()),
            "min_delta": float(delta.min()), "max_delta": float(delta.max()),
        }
    return counts


def main():
    root = PROJECT_ROOT
    output = root / OUTPUT
    output.mkdir(exist_ok=True)
    validation, archived, model, config = load_frozen_validation(root)
    mel_batches, base_scores = [], []
    for start in range(0, len(validation), config["batch_size"]):
        batch = validation[start:start + config["batch_size"]]
        spectrograms = [read_validation_audio(root, row)[2] for row in batch]
        mel_batches.append((spectrograms, pad_log_mels(spectrograms, frames=BASE_FRAMES)))
        base_scores.extend(infer(model, mel_batches[-1][1]))
    baseline = predictions(validation, base_scores)
    max_error = verify_replay(baseline, archived)
    metrics_1337 = threshold_result(baseline, THRESHOLD)
    print(f"Verified baseline matrix: {metrics_1337['confusion_matrix']}, maximum score difference {max_error:g}",
          flush=True)

    extended_scores = []
    try:
        for spectrograms, base in mel_batches:
            extended_scores.extend(infer(model, checked_long_padding(spectrograms, base)))
    except RuntimeError as error:
        write_file(output / "baseline.csv", csv_bytes(baseline, tuple(baseline[0])))
        write_file(output / "execution_failure.json", json_bytes({
            "variant_frames": LONG_FRAMES, "verified_baseline": metrics_1337,
            "checkpoint_sha256": CHECKPOINT_HASH, "error": str(error),
        }))
        raise

    extended = predictions(validation, extended_scores)
    rows = []
    for base, longer, source in zip(baseline, extended, validation, strict=True):
        rows.append({
            **{field: base[field] for field in ("sentence_id", "path", "source", "label")},
            "audio_sha256": source["sha256"], "probability_1337": base["score_ai"],
            "probability_1601": longer["score_ai"],
            "delta_probability": longer["score_ai"] - base["score_ai"],
            "prediction_1337": base["prediction"], "prediction_1601": longer["prediction"],
        })
    data = csv_bytes(rows, tuple(rows[0]))
    report = {
        "checkpoint_sha256": CHECKPOINT_HASH, "manifest_sha256": MANIFEST_HASH,
        "archived_predictions_sha256": ARCHIVE_HASH, "threshold": THRESHOLD,
        "baseline_max_absolute_difference_from_archive": max_error,
        "validation_clips": len(rows), "shared_frames_bitwise_verified_clips": len(rows),
        "shared_frames_per_clip": BASE_FRAMES, "extra_right_padding_frames_per_clip": LONG_FRAMES - BASE_FRAMES,
        "pad_value_before_normalization_db": DB_FLOOR, "pad_value_after_normalization": PADDING_VALUE,
        "metrics_1337": metrics_1337, "metrics_1601": threshold_result(extended, THRESHOLD),
        "by_source": compare_by_source(rows), "per_clip_csv_sha256": hashlib.sha256(data).hexdigest(),
    }
    write_file(output / "per_clip.csv", data)
    write_file(output / "summary.json", json_bytes(report))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
