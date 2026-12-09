"""Replay the frozen v1 CNN on validation and describe its classification errors."""

from collections import Counter
import csv
import io
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

from scripts.audio_features import SAMPLE_RATE, load_mono_16khz, log_mel, pad_log_mels
from scripts.baseline_cnn import PROJECT_ROOT, SmallCNN
from scripts.build_v1_cnn_manifest import MANIFEST, json_bytes, sha256_file, write_file


RUN = Path("runs/v1_cnn_seed42/run_yuy15c1v")
OUTPUT = RUN / "validation_error_audit"
MANIFEST_HASH = "661dce4ac43b4f8f518f7927292ae4aca46f4de434a37b7adb424990046cbe6b"
CHECKPOINT_HASH = "c969ba71d2bf9a394d4e1a8fbb9cac1b7dbe300c6f0be4e3cc964cf6785cc4ca"
ARCHIVE_HASH = "61c7414cbf91d7c1ff98b926a9e3d2ac3bc9a5a64e4b70568af472ab3b97c1f3"
THRESHOLD = 0.5282939757316055
OPERATING_POINTS = (THRESHOLD, 0.54, 0.56, 0.58, 0.60, 0.62, 0.65, 0.70)
EXPECTED_COUNTS = {"Common Voice": 450, "CosyVoice3": 150, "Llafazani": 150, "MMS-TTS": 150}
DESCRIPTORS = ("duration_seconds", "low_energy_fraction", "padding_fraction")
ENERGY_FRAME = SAMPLE_RATE // 50
ENERGY_DB_BELOW_PEAK = 40


def low_energy_fraction(waveform):
    """Fraction of samples in nonoverlapping frames at least 40 dB below peak frame RMS."""
    starts = np.arange(0, len(waveform), ENERGY_FRAME)
    lengths = np.diff(np.r_[starts, len(waveform)])
    power = np.add.reduceat(np.square(waveform, dtype=np.float64), starts) / lengths
    cutoff = power.max() * 10 ** (-ENERGY_DB_BELOW_PEAK / 10)
    return float(lengths[power <= cutoff].sum() / len(waveform))


def threshold_result(rows, score_cutoff):
    predictions = Counter((row["source"], row["score_ai"] >= score_cutoff) for row in rows)
    fp = predictions["Common Voice", True]
    tn = predictions["Common Voice", False]
    detected = {source: predictions[source, True] for source in EXPECTED_COUNTS if source != "Common Voice"}
    tp = sum(detected.values())
    fn = len(rows) - fp - tn - tp
    return {
        "threshold": float(score_cutoff), "human_false_positives": fp,
        "human_false_positive_rate": fp / (tn + fp), "ai_detected": tp,
        "balanced_accuracy": (tn / (tn + fp) + tp / (tp + fn)) / 2,
        "confusion_matrix": [[tn, fp], [fn, tp]], **detected,
    }


def load_frozen_validation(root):
    paths = {
        root / MANIFEST: MANIFEST_HASH, root / RUN / "checkpoint.pt": CHECKPOINT_HASH,
        root / RUN / "validation_predictions.jsonl": ARCHIVE_HASH,
    }
    for path, digest in paths.items():
        if sha256_file(path) != digest:
            raise ValueError(f"Frozen input SHA-256 mismatch: {path}")
    manifest = map(json.loads, (root / MANIFEST).read_bytes().splitlines())
    validation = [row for row in manifest if row["split"] == "validation"]
    archived = list(map(json.loads, (root / RUN / "validation_predictions.jsonl").read_bytes().splitlines()))
    if (Counter(row["source"] for row in validation) != EXPECTED_COUNTS
            or len({row["path"] for row in validation}) != 900
            or len(archived) != len(validation)):
        raise ValueError("Unexpected validation membership.")
    checkpoint = torch.load(root / RUN / "checkpoint.pt", map_location="cpu", weights_only=True)
    config = checkpoint["configuration"]
    if (checkpoint["manifest_sha256"] != MANIFEST_HASH or checkpoint["selected"]["epoch"] != 8
            or checkpoint["selected"]["threshold"] != THRESHOLD or config["mel_frames"] != 1337):
        raise ValueError("Unexpected checkpoint provenance or configuration.")
    torch.set_num_threads(config["cpu_threads"])
    torch.use_deterministic_algorithms(True)
    model = SmallCNN().to(memory_format=torch.channels_last)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return validation, archived, model, config


def read_validation_audio(root, row):
    path = root / row["path"]
    if sha256_file(path) != row["sha256"]:
        raise ValueError(f"Validation audio SHA-256 mismatch: {row['sentence_id']} {row['path']}")
    waveform, rate = load_mono_16khz(path)
    mel = log_mel(waveform)
    if not np.isfinite(mel).all():
        raise ValueError(f"Invalid validation features: {row['sentence_id']}")
    return waveform, rate, mel


def replay(root):
    validation, archived, model, config = load_frozen_validation(root)
    output = []
    for start in range(0, len(validation), config["batch_size"]):
        batch = []
        spectrograms = []
        for row in validation[start:start + config["batch_size"]]:
            waveform, rate, mel = read_validation_audio(root, row)
            padding = config["mel_frames"] - mel.shape[1]
            if padding < 0:
                raise ValueError(f"Invalid validation features: {row['sentence_id']}")
            batch.append({
                **{field: row[field] for field in ("sentence_id", "path", "source", "label", "sha256")},
                "source_sample_rate": rate, "duration_seconds": len(waveform) / SAMPLE_RATE,
                "low_energy_fraction": low_energy_fraction(waveform), "mel_frames": mel.shape[1],
                "manifest_mel_frames": row["mel_frames"],
                "padding_frames": padding, "padding_fraction": padding / config["mel_frames"],
            })
            spectrograms.append(mel)
        features = pad_log_mels(spectrograms, frames=config["mel_frames"])
        with torch.inference_mode():
            logits = model(torch.from_numpy(features).contiguous(memory_format=torch.channels_last)).squeeze(1).double()
            scores = torch.sigmoid(logits).tolist()
        for row, logit, score in zip(batch, logits.tolist(), scores, strict=True):
            label = "AI" if score >= THRESHOLD else "njeri"
            output.append({**row, "logit": logit, "score_ai": score, "prediction": label,
                           "correct": label == row["label"]})
        if start % (5 * config["batch_size"]) == 0:
            print(f"Replayed {len(output)}/900 validation clips.", flush=True)
    return output, verify_replay(output, archived)


def verify_replay(output, archived):
    error = 0.0
    for actual, prior in zip(output, archived, strict=True):
        for field in ("sentence_id", "path", "source", "label", "prediction"):
            if actual[field] != prior[field]:
                raise ValueError(f"Replay differs from archived {field}: {actual['sentence_id']}")
        error = max(error, abs(actual["score_ai"] - prior["score_ai"]))
    if error > 1e-6 or threshold_result(output, THRESHOLD)["confusion_matrix"] != [[282, 168], [81, 369]]:
        raise ValueError(f"Frozen replay failed: maximum score difference {error:g}")
    return error


def describe(rows):
    groups, associations = {}, {}
    for source in EXPECTED_COUNTS:
        members = [row for row in rows if row["source"] == source]
        groups[source] = {}
        for correct, name in ((True, "correct"), (False, "incorrect")):
            subset = [row for row in members if row["correct"] == correct]
            summary = {"n": len(subset)}
            for field in DESCRIPTORS:
                quartiles = np.quantile([row[field] for row in subset], [0.25, 0.5, 0.75]) if subset else ()
                summary[field] = dict(zip(("q1", "median", "q3"), quartiles, strict=True)) if subset else None
            groups[source][name] = summary
        associations[source] = {
            field: float(spearmanr([row[field] for row in members], [row["score_ai"] for row in members]).statistic)
            for field in DESCRIPTORS
        }
    return groups, associations


def listening_list(rows):
    selected = []
    for source in ("Common Voice", "MMS-TTS"):
        errors = sorted((row for row in rows if row["source"] == source and not row["correct"]),
                        key=lambda row: (abs(row["score_ai"] - THRESHOLD), row["sentence_id"]))
        positions = np.linspace(0, len(errors) - 1, min(5, len(errors))).round().astype(int)
        for position in positions:
            row = errors[position]
            selected.append(row)
    return selected


def csv_bytes(rows, fields):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def main():
    root = PROJECT_ROOT
    dest = root / OUTPUT
    dest.mkdir(exist_ok=True)
    rows, deviation = replay(root)
    points = [threshold_result(rows, cutoff) for cutoff in OPERATING_POINTS]
    # Each distinct score can change a decision when the cutoff rises just above it.
    cutoffs = sorted(set(OPERATING_POINTS) | {1.0} | {
        float(np.nextafter(row["score_ai"], np.inf)) for row in rows if row["score_ai"] >= THRESHOLD
    })
    sweep = [threshold_result(rows, cutoff) for cutoff in cutoffs]
    summary, associations = describe(rows)
    listening = listening_list(rows)
    write_file(dest / "per_clip.jsonl", b"".join(
        (json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8") for row in rows
    ))
    write_file(dest / "threshold_sweep.csv", csv_bytes(sweep, tuple(sweep[0])))
    write_file(dest / "listening_errors.csv", csv_bytes(listening, (
        "sentence_id", "source", "path", "label", "prediction", "score_ai", *DESCRIPTORS,
    )))
    report = {
        "checkpoint_sha256": CHECKPOINT_HASH, "manifest_sha256": MANIFEST_HASH,
        "archived_predictions_sha256": ARCHIVE_HASH, "baseline_threshold": THRESHOLD,
        "audio_counts": EXPECTED_COUNTS, "max_absolute_score_difference": deviation,
        "low_energy_definition": "20 ms nonoverlapping windows at least 40 dB below the clip's peak frame RMS, weighted by window length",
        "padding_definition": "Fraction of the 1,337 log-Mel frames inserted after waveform feature extraction",
        "header_frame_estimate_mismatches": dict(Counter(
            row["source"] for row in rows if row["manifest_mel_frames"] != row["mel_frames"]
        )),
        "operating_points": points, "group_quartiles": summary, "spearman_with_score_by_source": associations,
        "listening_sampling": "Five errors per source at evenly spaced ranks of absolute distance to the threshold",
        "output_sha256": {name: sha256_file(dest / name) for name in
                          ("per_clip.jsonl", "threshold_sweep.csv", "listening_errors.csv")},
    }
    write_file(dest / "summary.json", json_bytes(report))
    print(json.dumps({"max_absolute_score_difference": deviation, "operating_points": points}, indent=2), flush=True)


if __name__ == "__main__":
    main()
