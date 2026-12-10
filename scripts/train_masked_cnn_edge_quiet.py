"""Run the seed-42 Gemini CNN with randomized train-only edge quiet."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
import msvcrt
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from scripts import baseline_cnn_training as training
from scripts.audio_features import HOP_LENGTH, SAMPLE_RATE, load_mono_16khz, log_mel, pad_log_mels
from scripts.audit_masked_cnn_validation import (
    ABSOLUTE_GATE_DBFS, ENERGY_DB_BELOW_PEAK, ENERGY_FRAME,
    OUTPUT as DIAGNOSTICS, RUN as BASELINE_RUN, load_inputs, make_pairs, measure_groups, write_csv,
)
from scripts.baseline_cnn import PROJECT_ROOT
from scripts.build_v1_cnn_manifest import json_bytes, sha256_file, write_file
from scripts.masked_v1_cnn import MaskedSmallCNN
from scripts.train_masked_cnn_gemini import (
    EXPANDED, SOURCES, encode_rows, evaluate, frozen_jsonl, read_json, require, weights_for,
)
from scripts.train_v1_cnn import to_samples


RUN = Path("runs/v1_cnn_masked_gemini_edge_quiet_seed42")
MANIFEST_HASH = "617c695fac25bbfff4bfce030cc17679c5f779ed64e93a849486a5a93aa79f28"
CHECKPOINT_HASH = "3346664813e056ec0e66acf664dbc6a67c7a3c9460ff481a3618fd8e7c817c8b"
HISTORY_HASH = "ee63853fc0973bba84f5a3f894976390fb4ba3a751b6e42df66c03758704f268"
DIAGNOSTIC_HASHES = {
    "summary.json": "1431fe8375fd728d46187e4e06f932257ce59a1f06c5dbbc54cdd822b1ba55b2",
    "per_clip.csv": "cde8b2ed4f228cea37bb4595b8380a0047f5fdb0a5a331475c5f47be4be5e3c8",
    "mms_pairs.csv": "3ac085dcd8a087f2cbbeef52473a45c957d183d0b0f4bb0ae68fd4f387cfafde",
    "stratified_error_rates.csv": "c3cf2550e2d5878c6d866383a8b7df2c117bc70f6f0a0c7165e12a406f7a3614",
}
GUARD = SAMPLE_RATE // 10
PEAK_GUARD_DBFS = -45
MAX_QUIET_HOPS = 50
AUGMENTED = "randomized_edge_quiet"
MODELS = ("with_gemini", AUGMENTED)


def protected_bounds(waveform: np.ndarray) -> tuple[int, int]:
    """Locate the interval that contains activity, transients and their margins."""
    starts = np.arange(0, len(waveform), ENERGY_FRAME)
    stops = np.r_[starts[1:], len(waveform)]
    power = np.add.reduceat(np.square(waveform, dtype=np.float64), starts) / (stops - starts)
    peak = np.maximum.reduceat(np.abs(waveform), starts)
    gate = max(power.max() * 10 ** (-ENERGY_DB_BELOW_PEAK / 10), 10 ** (ABSOLUTE_GATE_DBFS / 10))
    active = np.flatnonzero((power > gate) | (peak > 10 ** (PEAK_GUARD_DBFS / 20)))
    if not active.size:
        return 0, len(waveform)
    return max(0, int(starts[active[0]]) - GUARD), min(len(waveform), int(stops[active[-1]]) + GUARD)


def replace_edges(protected: np.ndarray, leading: int, trailing: int) -> np.ndarray:
    """Insert digital silence around the unmodified contiguous interior."""
    waveform = np.zeros(leading + len(protected) + trailing, dtype=protected.dtype)
    waveform[leading:leading + len(protected)] = protected
    return waveform


def draw_edges(config, clips: int, max_hops: int) -> np.ndarray:
    """Draw from a single bounded distribution without class or source inputs."""
    rng = np.random.Generator(np.random.PCG64(config.seed))
    return rng.integers(0, max_hops + 1, (config.epochs, clips, 2), dtype=np.int32) * HOP_LENGTH


def prepare_train(root, rows, config, output):
    protected_audio, boundaries = [], []
    for index, row in enumerate(rows, 1):
        path = root / row["path"]
        require(sha256_file(path) == row["sha256"], f"Train audio hash mismatch: {path}")
        waveform, _ = load_mono_16khz(path)
        start, stop = protected_bounds(waveform)
        protected_audio.append(waveform[start:stop].copy())
        boundaries.append({"path": row["path"], "source": row["source"], "label": row["label"],
                           "original_samples": len(waveform), "protected_start": start,
                           "protected_stop_exclusive": stop, "leading_removed": start,
                           "trailing_removed": len(waveform) - stop})
        if index % 2000 == 0:
            print(f"Verified and located train edges for {index}/{len(rows)} clips.", flush=True)

    longest = max(map(len, protected_audio))
    max_samples = config.mel_frames * HOP_LENGTH - 1
    max_hops = min(MAX_QUIET_HOPS, (max_samples - longest) // (2 * HOP_LENGTH))
    require(max_hops > 0, "No shared nonzero padding range fits the fixed input width.")
    draws = draw_edges(config, len(rows), max_hops)
    max_frames = 0
    for epoch_draws in draws:
        for protected, (leading, trailing) in zip(protected_audio, epoch_draws, strict=True):
            transformed = replace_edges(protected, leading, trailing)
            stop = leading + len(protected)
            frames = len(transformed) // HOP_LENGTH + 1
            require(len(transformed) == stop + trailing and 2 <= frames <= config.mel_frames
                    and not transformed[:leading].any() and not transformed[stop:].any()
                    and np.array_equal(transformed[leading:stop].view(np.uint32), protected.view(np.uint32)),
                    "Train edge transform failed the silence, interior or length check.")
            max_frames = max(max_frames, frames)
    changed_across_epochs = np.any(draws != draws[:1], axis=(0, 2))
    require(changed_across_epochs.all(), "A clip received the same padding in every epoch.")
    draw_stats = {}
    for label in training.LABEL_ORDER:
        is_class = np.array([row["label"] == label for row in rows])
        values = draws[:, is_class, :]
        draw_stats[label] = {
            "clips": int(is_class.sum()),
            "mean_added_ms": (values.mean(axis=(0, 1)) * 1000 / SAMPLE_RATE).tolist(),
            "count_by_added_hop": [np.bincount((edge // HOP_LENGTH).ravel(), minlength=max_hops + 1).tolist()
                                   for edge in (values[..., 0], values[..., 1])],
            "clips_with_original_edge_removed": sum(
                bool(row["leading_removed"] or row["trailing_removed"]) for row in boundaries if row["label"] == label
            ),
        }
    audit = {
        "status": "verified_before_training", "manifest_sha256": MANIFEST_HASH,
        "train_audio_hashes_verified": len(rows),
        "verified_transforms": int(draws.shape[0] * draws.shape[1]),
        "checks": ["zero-valued replacement edges", "bitwise-identical protected samples and internal pauses",
                   "valid Mel width without truncation", "at least two distinct padding draws per clip"],
        "sample_rate_hz": SAMPLE_RATE, "gate_window_samples": ENERGY_FRAME,
        "gate_absolute_dbfs": ABSOLUTE_GATE_DBFS, "gate_relative_below_peak_db": ENERGY_DB_BELOW_PEAK,
        "peak_guard_dbfs": PEAK_GUARD_DBFS, "speech_margin_samples": GUARD,
        "shared_distribution": {"generator": "NumPy PCG64", "seed": config.seed,
                                "unit_samples": HOP_LENGTH, "uniform_integer_hops_inclusive": [0, max_hops],
                                "independent_leading_and_trailing": True},
        "train_draw_sha256_by_epoch": [sha256(epoch.tobytes()).hexdigest() for epoch in draws],
        "longest_protected_samples": longest, "max_augmented_mel_frames": max_frames,
        "draws_by_class": draw_stats, "validation_transforms": 0, "test_audio_decoded": 0,
    }
    write_csv(output / "train_edge_bounds.csv", boundaries)
    write_file(output / "transform_audit.json", json_bytes(audit))
    print(f"Verified {audit['verified_transforms']} transforms. Shared uniform range: 0–{max_hops * 10} ms per edge.",
          flush=True)
    return protected_audio, draws, audit


def augmented_batch_factory(protected_audio, draws):
    def prepare(samples, config):
        labels = torch.tensor([sample.label for sample in samples], dtype=torch.float32)

        def batches(order, epoch):
            for indices in order.split(config.batch_size):
                mels = [log_mel(replace_edges(protected_audio[index], *draws[epoch - 1, index]))
                        for index in indices.tolist()]
                require(all(np.isfinite(mel).all() for mel in mels), "Nonfinite augmented Mel features.")
                features = torch.from_numpy(pad_log_mels(mels, frames=config.mel_frames))
                lengths = torch.tensor([mel.shape[-1] for mel in mels])
                yield features.contiguous(memory_format=torch.channels_last), labels[indices], lengths

        return labels, batches

    return prepare


def validation_comparison(root, output, rows, predictions, baseline_predictions):
    with (root / DIAGNOSTICS / "per_clip.csv").open(encoding="utf-8-sig", newline="") as stream:
        acoustic_rows = list(csv.DictReader(stream))
    measured = []
    for row, pred, original in zip(rows, predictions, acoustic_rows, strict=True):
        require(all(pred[key] == row[key] == original[key] for key in ("sentence_id", "path", "sha256", "label", "source"))
                and float(original["with_gemini_score"]) == row["with_gemini_score"]
                and (original["with_gemini_wrong"] == "True") == row["with_gemini_wrong"],
                f"Validation evidence differs: {row['path']}")
        acoustics = {key: float(original[key]) for key in ("duration_s", "edge_quiet_s")}
        measured.append({**row, **acoustics, f"{AUGMENTED}_score": pred["score_ai"],
                         f"{AUGMENTED}_wrong": row["label"] != pred["prediction"]})
    pairs = make_pairs(measured, models=MODELS)
    order = {}
    for model in MODELS:
        gaps = np.array([pair[f"{model}_score_gap"] for pair in pairs])
        order[model] = {
            "mms_score_higher": int((gaps > 0).sum()), "real_score_higher": int((gaps < 0).sum()),
            "ties": int((gaps == 0).sum()), "median_mms_minus_real_score": float(np.median(gaps)),
            "outcomes": dict(Counter(pair[f"{model}_outcome"] for pair in pairs)),
        }
        for pair in pairs:
            gap = pair[f"{model}_score_gap"]
            pair[f"{model}_higher_score"] = "MMS-TTS" if gap > 0 else "Common Voice" if gap < 0 else "tie"
    order["transitions"] = [
        {"with_gemini": old, AUGMENTED: new, "count": count}
        for (old, new), count in sorted(Counter(
            (pair["with_gemini_higher_score"], pair[f"{AUGMENTED}_higher_score"]) for pair in pairs
        ).items())
    ]
    diagnostic_summary = read_json(root / DIAGNOSTICS / "summary.json")
    require(order["with_gemini"] == diagnostic_summary["mms_pairs"]["with_gemini"],
            "Recomputed baseline pair results differ from diagnostics.")
    require(baseline_predictions == [row["with_gemini_score"] for row in measured],
            "Replayed baseline scores differ from the pair inputs.")
    write_csv(output / "mms_pairs.csv", pairs)

    # Use the same source-specific quartiles and median split as the archived diagnostics.
    _, strata, cutoffs = measure_groups(measured, models=MODELS, descriptors=("edge_quiet_s",))
    require(cutoffs == diagnostic_summary["duration_quartile_cutoffs_s"], "Duration cutoffs changed.")
    strata = [band for band in strata if band["duration_quartile"] != "all"]
    with (root / DIAGNOSTICS / "stratified_error_rates.csv").open(encoding="utf-8-sig", newline="") as stream:
        old_bands = {(row["source"], int(row["duration_quartile"]), row["band"]): row
                     for row in csv.DictReader(stream) if row["model"] == "with_gemini"
                     and row["duration_quartile"] != "all" and row["feature"] == "edge_quiet_s"}
    for row in strata:
        if row["model"] == "with_gemini":
            old = old_bands[row["source"], row["duration_quartile"], row["band"]]
            require(all(str(row[key]) == old[key] for key in ("n", "errors"))
                    and row["median_or_binary_cutoff"] == float(old["median_or_binary_cutoff"]),
                    "Recomputed baseline quiet strata differ from diagnostics.")
    write_csv(output / "edge_quiet_stratified_error_rates.csv", strata)
    gaps = []
    for source in cutoffs:
        for quartile in range(1, 5):
            gap = {"source": source, "duration_quartile": quartile}
            for model in MODELS:
                rates = {row["band"]: row["error_rate"] for row in strata if row["source"] == source
                         and row["duration_quartile"] == quartile and row["model"] == model}
                gap[f"{model}_low_minus_high_pp"] = (100 * (rates["low"] - rates["high"])
                                                   if None not in rates.values() else None)
            old, new = (gap[f"{model}_low_minus_high_pp"] for model in MODELS)
            gap["absolute_gap_change_pp"] = abs(new) - abs(old) if old is not None and new is not None else None
            gaps.append(gap)
    write_csv(output / "edge_quiet_error_gaps.csv", gaps)
    return order, gaps


def run(root, output, prepare_only):
    started = perf_counter()
    for name, digest in DIAGNOSTIC_HASHES.items():
        require(sha256_file(root / DIAGNOSTICS / name) == digest, f"Diagnostic hash differs: {name}")
    validation, metadata, validation_digest = load_inputs(root)
    baseline = read_json(root / BASELINE_RUN / "comparison.json")["arms"]["with_gemini"]
    require(metadata["with_gemini"]["checkpoint_sha256"] == CHECKPOINT_HASH, "Baseline checkpoint differs.")
    history_path = root / baseline["run"] / "training_history.json"
    require(sha256_file(history_path) == HISTORY_HASH, "Baseline history differs.")
    archived = read_json(history_path)
    config = training.TrainingConfig(**archived["configuration"])
    rows = frozen_jsonl(root / EXPANDED, MANIFEST_HASH)
    train = [row for row in rows if row["split"] == "train"]
    require(encode_rows(rows[len(train):]) == encode_rows([
        {key: value for key, value in row.items() if key not in
         ("with_gemini_score", "with_gemini_wrong", "control_no_gemini_score", "control_no_gemini_wrong")}
        for row in validation
    ]) and Counter(row["source"] for row in train) == SOURCES, "Expanded split membership or order differs.")
    # Use manifest rows without diagnostic annotations for all evaluation calls.
    original_validation = rows[len(train):]
    require(sha256(encode_rows(original_validation)).hexdigest() == validation_digest, "Validation digest differs.")
    samples = {"train": to_samples(root, train), "validation": to_samples(root, original_validation)}
    weights, weighting = weights_for(samples["train"])
    require(weighting == baseline["weighting"], "Baseline weighting differs.")

    protected, draws, audit = prepare_train(root, train, config, output)
    for row in original_validation:
        require(sha256_file(root / row["path"]) == row["sha256"], f"Validation audio changed: {row['path']}")
    print("Verified all 900 original validation hashes.", flush=True)
    if prepare_only:
        return

    torch.set_num_threads(config.cpu_threads)
    torch.use_deterministic_algorithms(True)
    cache = {}
    baseline_output = output / "baseline_replay_default_threads"
    baseline_output.mkdir(exist_ok=True)
    baseline_replay = evaluate(root, Path(baseline["checkpoint"]), config, original_validation,
                               cache, archived["selected"], baseline_output)
    require(baseline_replay == baseline["verification"], "Baseline replay differs from archived evidence.")
    print("Replayed with-Gemini checkpoint: all 900 prediction records match the archive.", flush=True)

    counts = {"train": Counter(row["source"] for row in train),
              "validation": Counter(row["source"] for row in original_validation)}
    saved = list(output.glob("run_*/training_history.json"))
    require(len(saved) <= 1, "Multiple augmented training histories found.")
    if saved:
        run_dir = saved[0].parent
        history = read_json(saved[0])
    else:
        with (output / "epoch_progress.jsonl").open("w", encoding="utf-8") as progress:
            def record_epoch(epoch):
                progress.write(json.dumps(epoch, allow_nan=False) + "\n")
                progress.flush()

            history, run_dir = training.train_baseline(
                root, config, output, EXPANDED, sample_weights=weights,
                manifest_loader=lambda *_: (samples, counts, MANIFEST_HASH), epoch_callback=record_epoch,
                model_factory=MaskedSmallCNN, include_lengths=True, mel_cache=cache,
                train_batch_factory=augmented_batch_factory(protected, draws),
            )
    matched = ("model", "configuration", "initial_state_sha256", "train_epoch_order_sha256", "loss",
               "optimizer", "preprocessing", "manifest_sha256", "threshold_selection", "checkpoint_selection")
    require(all(history[key] == archived[key] for key in matched), "Training controls differ from the baseline.")
    checkpoint = (run_dir / "checkpoint.pt").relative_to(root)
    augmented_replay = evaluate(root, checkpoint, config, original_validation, cache, history["selected"], run_dir)
    original_predictions = [row["score_ai"] for row in frozen_jsonl(
        baseline_output / "validation_predictions.jsonl", baseline_replay["predictions_sha256"]
    )]
    predictions = frozen_jsonl(run_dir / "validation_predictions.jsonl", augmented_replay["predictions_sha256"])
    pair_order, gaps = validation_comparison(root, output, validation, predictions, original_predictions)
    require(sha256_file(root / baseline["checkpoint"]) == CHECKPOINT_HASH, "Baseline checkpoint changed.")
    report = {
        "status": "verified", "measurement_split": "validation", "validation_examples": len(validation),
        "validation_rows_sha256": validation_digest, "manifest_sha256": MANIFEST_HASH,
        "diagnostic_files_sha256": DIAGNOSTIC_HASHES, "matched_controls": matched, "weighting": weighting,
        "transform_audit_sha256": sha256_file(output / "transform_audit.json"),
        "augmentation": audit["shared_distribution"],
        "models": {
            "with_gemini": {"checkpoint": baseline["checkpoint"], "selected": archived["selected"],
                            "verification": baseline_replay},
            AUGMENTED: {"checkpoint": checkpoint.as_posix(), "selected": history["selected"],
                        "verification": augmented_replay},
        },
        "mms_pairs": pair_order, "edge_quiet_error_gaps": gaps,
        "validation_transforms": 0, "test_audio_decoded": 0, "wall_seconds": perf_counter() - started,
    }
    write_file(output / "comparison.json", json_bytes(report), replace=True)
    print(f"Saved verified comparison to {output / 'comparison.json'}.", flush=True)


def main(root=PROJECT_ROOT):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    output = root / RUN
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        run(root, output, args.prepare_only)


if __name__ == "__main__":
    main()
