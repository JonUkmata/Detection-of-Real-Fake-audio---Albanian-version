"""Reproduce the duration weights and compare the two saved CNNs on validation."""

from collections import Counter
from fractions import Fraction
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import torch

from scripts.baseline_cnn import SmallCNN
from scripts.baseline_cnn_training import (
    LABEL_ORDER, MANIFEST, MANIFEST_SHA256, SOURCE_LABELS, _make_batches, load_audio_manifest,
)


# Counts by Common Voice, MMS-TTS, CosyVoice3 from the verified Experiments table.
VERIFIED_COUNTS = (
    (0, 2, 9), (0, 34, 63), (21, 63, 99), (69, 86, 86), (73, 66, 65),
    (89, 59, 21), (53, 25, 7), (27, 11, 0), (12, 4, 0), (2, 0, 0),
    (3, 0, 0), (0, 0, 0), (1, 0, 0),
)
VERIFIED_SHARED_WEIGHTS = (
    ("2.7413", "0.6115"), ("1.2242", "0.8452"), ("1.0214", "0.9795"),
    ("0.7612", "1.4573"), ("0.6754", "1.9251"), ("0.6184", "2.6121"),
    ("0.5968", "3.0814"),
)


def duration_weights(root: Path) -> tuple[dict[Path, float], dict]:
    """Use the frozen train counts and the symmetric within-overlap target."""
    raw = (root / MANIFEST).read_bytes()
    if sha256(raw).hexdigest() != MANIFEST_SHA256:
        raise ValueError("The audio manifest differs from the verified proposal.")
    train = [row for row in map(json.loads, raw.splitlines()) if row["split"] == "train"]
    if len(train) != 1050 or len({row["path"] for row in train}) != len(train):
        raise ValueError("Expected 1,050 distinct train paths.")

    counts = Counter()
    bins_by_path = {}
    for row in train:
        frames, rate = row["frames"], row["sample_rate_hz"]
        if min(frames, rate) <= 0 or row["audio_seconds"] != frames / rate:
            raise ValueError(f"Decoded duration mismatch for {row['path']}.")
        bin_start = frames // rate
        bins_by_path[row["path"]] = bin_start
        counts[bin_start, row["source"]] += 1
    table = [tuple(counts[b, source] for source in SOURCE_LABELS)
             for b in range(max(bins_by_path.values()) + 1)]
    if tuple(table) != VERIFIED_COUNTS:
        raise ValueError(f"Train duration counts differ from Experiments: {table}")

    totals = [(human, mms + cosy) for human, mms, cosy in table]
    overlap = [(human, ai) for human, ai in totals if human and ai]
    human_overlap = sum(human for human, _ in overlap)
    ai_overlap = sum(ai for _, ai in overlap)
    if (human_overlap, ai_overlap) != (344, 592):
        raise ValueError(f"Unexpected overlap counts: {human_overlap}, {ai_overlap}")
    by_bin = []
    for human, ai in totals:
        if human and ai:
            ph, pa = Fraction(human, human_overlap), Fraction(ai, ai_overlap)
            target = (ph + pa) / 2
            by_bin.append((target / ph, target / pa))
        else:
            by_bin.append((Fraction(1) if human else None, Fraction(1) if ai else None))
    shared_display = tuple(tuple(f"{float(weight):.4f}" for weight in pair)
                           for pair in by_bin if None not in pair)
    used = [weight for pair in by_bin for weight in pair if weight is not None]
    if shared_display != VERIFIED_SHARED_WEIGHTS or f"{float(max(used)):.4f}" != "3.0814":
        raise ValueError(f"Weight table differs from Experiments: {by_bin}")
    for (human, ai), (human_weight, ai_weight) in zip(totals, by_bin, strict=True):
        if (human and not ai and human_weight != 1) or (ai and not human and ai_weight != 1):
            raise ValueError("An occupied single-class bin did not retain unit weight.")

    weighted_totals = dict.fromkeys(SOURCE_LABELS, Fraction())
    weights = {}
    for row in train:
        source, label = row["source"], row["label"]
        if SOURCE_LABELS[source] != label:
            raise ValueError(f"Source and label disagree for {row['path']}.")
        weight = by_bin[bins_by_path[row["path"]]][int(label == "AI")]
        weights[root / row["path"]] = float(weight)
        weighted_totals[source] += weight
    if (
        weighted_totals["Common Voice"] != 350
        or weighted_totals["MMS-TTS"] + weighted_totals["CosyVoice3"] != 700
    ):
        raise ValueError(f"Unexpected class weight totals: {weighted_totals}")
    report = {
        "manifest": MANIFEST.as_posix(),
        "manifest_sha256": MANIFEST_SHA256,
        "rule": "within overlap: q=(p_njeri+p_AI)/2, weight=q/p_class; single class: weight=1",
        "overlap_counts": {"njeri": human_overlap, "AI": ai_overlap},
        "max_weight": float(max(used)),
        "source_weight_totals": {source: float(total) for source, total in weighted_totals.items()},
        "bins": [
            {"start_seconds": b, "end_seconds_exclusive": b + 1,
             "counts": dict(zip(SOURCE_LABELS, counts_row, strict=True)),
             "weight_njeri": float(wh) if wh is not None else None,
             "weight_ai": float(wa) if wa is not None else None}
            for b, (counts_row, (wh, wa)) in enumerate(zip(table, by_bin, strict=True))
        ],
        "weights_by_audio_path": {path.relative_to(root).as_posix(): value for path, value in weights.items()},
    }
    return weights, report


def compare_validation(root: Path, checkpoints: dict[str, Path]) -> dict:
    """Reload both model states and apply each saved threshold to the same WAVs/MP3s."""
    samples, _, digest = load_audio_manifest(root)
    data = {name: path.read_bytes() for name, path in checkpoints.items()}
    models = {name: torch.load(BytesIO(raw), map_location="cpu", weights_only=True)
              for name, raw in data.items()}
    configuration = models["baseline"]["configuration"]
    invariant = ("configuration", "runtime", "preprocessing", "manifest_sha256", "model",
                 "device", "optimizer", "label_order", "decision_rule", "threshold_selection",
                 "checkpoint_selection")
    if any(model[key] != models["baseline"][key] for model in models.values() for key in invariant):
        raise ValueError("The checkpoints differ in settings other than the sample weights.")
    if models["baseline"]["manifest_sha256"] != digest:
        raise ValueError("Validation manifest does not match the checkpoints.")

    torch.set_num_threads(configuration["cpu_threads"])
    torch.use_deterministic_algorithms(True)
    validation = samples["validation"]
    labels, batches = _make_batches(validation, configuration["mel_frames"], configuration["batch_size"])
    order = torch.arange(len(labels))
    paths = [sample.path.relative_to(root).as_posix() for sample in validation]
    rows = {
        row["path"]: row for row in map(json.loads, (root / MANIFEST).read_bytes().splitlines())
        if row["split"] == "validation"
    }
    predictions = {path: {key: rows[path][key] for key in ("source", "label", "text_id", "sentence_id")}
                   for path in paths}
    metrics = {}
    for name, saved in models.items():
        model = SmallCNN().cpu().to(memory_format=torch.channels_last)
        model.load_state_dict(saved["model_state_dict"])
        model.eval()
        with torch.inference_mode():
            scores = torch.cat([torch.sigmoid(model(features).squeeze(1).double())
                                for features, _ in batches(order)])
        if not torch.isfinite(scores).all():
            raise ValueError(f"Nonfinite validation scores for {name}.")
        chosen = saved["selected"]
        threshold = chosen["threshold"]
        classes = (scores >= threshold).tolist()
        matrix = [[0, 0], [0, 0]]
        correct = dict.fromkeys(SOURCE_LABELS, 0)
        for path, sample, score, is_ai in zip(paths, validation, scores.tolist(), classes, strict=True):
            predicted = int(is_ai)
            matrix[sample.label][predicted] += 1
            correct[sample.source] += int(predicted == sample.label)
            predictions[path][name] = {"score_ai": score, "prediction": LABEL_ORDER[predicted]}
        (tn, fp), (fn, tp) = matrix
        accuracy = (tn + tp) / len(paths)
        balanced = (tn * (fn + tp) + tp * (tn + fp)) / (2 * (tn + fp) * (fn + tp))
        if (
            matrix != chosen["confusion_matrix"] or balanced != chosen["balanced_accuracy"]
            or accuracy != chosen["accuracy"]
            or any(correct[source] != 75 - errors for source, errors in chosen["synthetic_as_human"].items())
        ):
            raise ValueError(f"Stored validation metrics could not be reproduced for {name}.")
        metrics[name] = {"epoch": chosen["epoch"], "threshold": threshold, "confusion_matrix": matrix,
                         "balanced_accuracy": balanced, "accuracy": accuracy,
                         "correct_by_source": correct}
    return {
        "split": "validation", "manifest_sha256": digest, "label_order": LABEL_ORDER,
        "checkpoint_sha256": {name: sha256(raw).hexdigest() for name, raw in data.items()},
        "metrics": metrics, "predictions_by_audio_path": predictions,
    }
