"""Train the seed-42 Gemini masked CNN with the approved train-only edge trim."""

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
from scripts.audio_features import HOP_LENGTH, SAMPLE_RATE, load_mono_16khz, log_mel
from scripts.audit_masked_cnn_validation import (
    ABSOLUTE_GATE_DBFS, ENERGY_DB_BELOW_PEAK, ENERGY_FRAME, write_csv,
)
from scripts.baseline_cnn import PROJECT_ROOT
from scripts.build_v1_cnn_manifest import json_bytes, sha256_file, write_file
from scripts.masked_v1_cnn import MaskedSmallCNN
from scripts.train_masked_cnn_edge_quiet import (
    GUARD, HISTORY_HASH, MANIFEST_HASH, PEAK_GUARD_DBFS, RUN as EDGE_QUIET_RUN, protected_bounds,
)
from scripts.train_masked_cnn_gemini import (
    EXPANDED, SOURCES, encode_rows, evaluate, frozen_jsonl, read_json, require, weights_for,
)
from scripts.train_masked_cnn_mms_weighted import (
    FALSE_ALARM_CAP, VALIDATION_COUNTS, read_predictions, scores_at_false_alarm_cap,
)
from scripts.train_v1_cnn import to_samples


RUN = Path("runs/v1_cnn_masked_gemini_trim_seed42")
PREFLIGHT_HASH = "2e57117a951a454a65b8a85605ddcf88cee0bf6bd73ead5aa2c31b5a38159053"


def trim_edges(waveform: np.ndarray) -> tuple[np.ndarray, int, int]:
    """Retain the original contiguous samples between the protected bounds."""
    start, stop = protected_bounds(waveform)
    return waveform[start:stop], start, stop


def prepare_train(root, train, config, output, pilot):
    prior_file = root / EDGE_QUIET_RUN / "train_edge_bounds.csv"
    with prior_file.open(encoding="utf-8-sig", newline="") as stream:
        prior = {row["path"]: row for row in csv.DictReader(stream)}
    require(len(prior) == len(train), "The archived edge-boundary audit differs from train.")
    cache, cuts = {}, []
    shortened = Counter()
    maximum_frames = 0
    for index, row in enumerate(train, 1):
        path = root / row["path"]
        require(sha256_file(path) == row["sha256"], f"Train audio hash changed: {path}")
        wave, _ = load_mono_16khz(path)
        trimmed, start, stop = trim_edges(wave)
        archived = prior[row["path"]]
        original_length = len(wave)
        removed = start + original_length - stop
        require(row["split"] == "train" and row["source"] == archived["source"] and
                (original_length, start, stop) == (int(archived["original_samples"]),
                    int(archived["protected_start"]), int(archived["protected_stop_exclusive"])),
                f"Trim does not reproduce the audited protected interval: {path}")
        mel = log_mel(trimmed)
        require(2 <= mel.shape[1] <= config.mel_frames and mel.shape[1] == len(trimmed) // HOP_LENGTH + 1
                and np.isfinite(mel).all(),
                f"Trimmed Mel features do not fit the original configuration: {path}")
        cache[path] = mel
        maximum_frames = max(maximum_frames, mel.shape[1])
        shortened[row["source"]] += bool(removed)
        cuts.append({"path": row["path"], "sha256": row["sha256"], "source": row["source"],
                     "original_samples": original_length, "retained_start": start, "retained_stop_exclusive": stop,
                     "leading_removed_samples": start, "trailing_removed_samples": original_length - stop,
                     "trimmed_mel_frames": mel.shape[1]})
        if index % 2000 == 0:
            print(f"Verified audio and calculated trimmed log-Mel for {index}/{len(train)} train clips.", flush=True)
    by_path = {clip["path"]: clip for clip in cuts}
    for example in pilot:
        clip = by_path[example["train_path"]]
        require(clip["leading_removed_samples"] * 1000 / SAMPLE_RATE == example["leading_removed_ms"]
                and clip["trailing_removed_samples"] * 1000 / SAMPLE_RATE == example["trailing_removed_ms"]
                and clip["trimmed_mel_frames"] == example["trimmed_mel_frames"], "Preflight clip differs.")
    audit = {"status": "verified_before_training", "train_audio_hashes_verified": len(train),
             "clips_shortened": sum(shortened.values()), "shortened_by_source": {
                 source: {"shortened": shortened[source], "total": total} for source, total in SOURCES.items()
             }, "preflight_examples_reproduced": len(pilot), "max_trimmed_mel_frames": maximum_frames,
             "archived_bounds_sha256": sha256_file(prior_file), "validation_clips_trimmed": 0,
             "test_audio_decoded": 0}
    write_csv(output / "train_trim_bounds.csv", cuts)
    write_file(output / "trim_audit.json", json_bytes(audit))
    return cache, audit


def run(root, output):
    started = perf_counter()
    preflight_path = output / "preflight" / "preflight.json"
    require(sha256_file(preflight_path) == PREFLIGHT_HASH, "The approved preflight changed.")
    preflight = read_json(preflight_path)
    rule = {key: value for key, value in preflight["proposed_rule"].items() if key != "status"}
    require(rule == {
        "split": "train", "time_of_application": "after mono 16 kHz conversion, before log-Mel",
        "frame_ms": ENERGY_FRAME * 1000 / SAMPLE_RATE, "rms_gate_absolute_dbfs": ABSOLUTE_GATE_DBFS,
        "rms_gate_db_below_clip_peak": ENERGY_DB_BELOW_PEAK, "sample_peak_guard_dbfs": PEAK_GUARD_DBFS,
        "margin_ms_each_side": GUARD * 1000 / SAMPLE_RATE, "no_activity_rule": "keep whole clip",
        "interior": "original contiguous samples", "replacement_padding": None,
    } and rule["margin_ms_each_side"] == 100, "The code no longer implements the approved trim.")
    control = preflight["control"]
    base_checkpoint = Path(control["checkpoint"])
    archive_path = root / control["training_history"]
    require(sha256_file(root / base_checkpoint) == control["checkpoint_sha256"]
            and sha256_file(archive_path) == HISTORY_HASH, "The control checkpoint or history changed.")
    archive = read_json(archive_path)
    config = training.TrainingConfig(**control["configuration"])
    require(config.seed == 42 and archive["configuration"] == vars(config), "The control configuration changed.")
    rows = frozen_jsonl(root / EXPANDED, MANIFEST_HASH)
    train = [row for row in rows if row["split"] == "train"]
    validation = [row for row in rows if row["split"] == "validation"]
    counts = {"train": Counter(row["source"] for row in train), "validation": Counter(row["source"] for row in validation)}
    digest = sha256(encode_rows(validation)).hexdigest()
    require(len(train) + len(validation) == len(rows) and counts == {"train": SOURCES, "validation": VALIDATION_COUNTS}
            and digest == control["validation_rows_sha256"], "The dataset membership or validation order changed.")
    control_rows, control_path = read_predictions(root, base_checkpoint, control, validation, archive["selected"]["threshold"])
    control_cap = scores_at_false_alarm_cap(control_rows, FALSE_ALARM_CAP)
    require(control_cap["threshold"] == control["operating_point"]["threshold"]
            and control_cap["balanced_accuracy"] == control["operating_point"]["balanced_accuracy"]
            and control_cap["common_voice_false_alarms"] == 65
            and control_cap["recall_by_generator"]["MMS-TTS"]["detected"] == 70,
            "The archived control operating point changed.")
    samples = {split: to_samples(root, group) for split, group in (("train", train), ("validation", validation))}
    weights, policy = weights_for(samples["train"])
    require(policy == control["weighting"], "Training and validation BCE differ from the control.")
    configuration = {"training": vars(config), "training_loss": archive["loss"], "weighting": policy,
                     "train_transform": rule, "validation_transform": None, "manifest": EXPANDED.as_posix(),
                     "manifest_sha256": MANIFEST_HASH, "validation_rows_sha256": digest,
                     "checkpoint_selection": archive["checkpoint_selection"],
                     "threshold_selection": archive["threshold_selection"], "validation_false_alarm_cap": FALSE_ALARM_CAP,
                     "approved_preflight_sha256": PREFLIGHT_HASH}
    write_file(output / "configuration.json", json_bytes(configuration))
    for row in validation:
        require(sha256_file(root / row["path"]) == row["sha256"], f"Validation audio hash changed: {row['path']}")
    print("Verified the control configuration, 900 original validation hashes, and the 70/150 control at 65 false alarms.",
          flush=True)

    torch.set_num_threads(config.cpu_threads)
    torch.use_deterministic_algorithms(True)
    saved = list(output.glob("run_*/training_history.json"))
    require(len(saved) <= 1, "More than one run was found.")
    if saved:
        run_dir = saved[0].parent
        history = read_json(saved[0])
        audit = read_json(output / "trim_audit.json")
        cache = {}
    else:
        cache, audit = prepare_train(root, train, config, output, preflight["pilot"]["clips"])
        require(cache.keys() == {sample.path for sample in samples["train"]}
                and cache.keys().isdisjoint(sample.path for sample in samples["validation"]),
                "Trimmed features must cover exactly train.")
        print(f"Pre-training trim audit passed. Shortened {audit['clips_shortened']} of {len(train)} clips.", flush=True)
        with (output / "epoch_progress.jsonl").open("w", encoding="utf-8") as progress:
            def record_epoch(epoch):
                progress.write(json.dumps(epoch, allow_nan=False) + "\n")
                progress.flush()

            history, run_dir = training.train_baseline(
                root, config, output, EXPANDED, sample_weights=weights, epoch_callback=record_epoch,
                manifest_loader=lambda *_: (samples, counts, MANIFEST_HASH), model_factory=MaskedSmallCNN,
                include_lengths=True, mel_cache=cache,
            )
    matched = ("model", "device", "configuration", "initial_state_sha256", "train_epoch_order_sha256", "runtime",
               "loss", "optimizer", "preprocessing", "manifest_sha256", "threshold_selection", "checkpoint_selection")
    require(all(history[key] == archive[key] for key in matched), "Training controls differ from the archive.")
    checkpoint = (run_dir / "checkpoint.pt").relative_to(root)
    replay = evaluate(root, checkpoint, config, validation, cache, history["selected"], run_dir)
    predictions, path = read_predictions(root, checkpoint, replay, validation, history["selected"]["threshold"])
    trim_cap = scores_at_false_alarm_cap(predictions, FALSE_ALARM_CAP)
    cap_predictions = encode_rows([{**row, "prediction": "AI" if row["score_ai"] >= trim_cap["threshold"] else "njeri"}
                                   for row in predictions])
    cap_path = run_dir / "validation_cap65_predictions.jsonl"
    write_file(cap_path, cap_predictions)
    require(sha256_file(root / base_checkpoint) == control["checkpoint_sha256"], "The control checkpoint changed.")
    report = {
        "status": "verified", "analysis": "exploratory validation", "validation_examples": len(validation),
        "configuration": configuration, "matched_controls": matched, "trim_audit": audit,
        "train_trim_bounds_sha256": sha256_file(output / "train_trim_bounds.csv"), "test_audio_decoded": 0,
        "models": {
            "control": {"checkpoint": base_checkpoint.as_posix(), "checkpoint_sha256": control["checkpoint_sha256"],
                        "predictions": control_path.as_posix(), "predictions_sha256": control["predictions_sha256"],
                        "selected": archive["selected"], "at_cap65": control_cap},
            "trimmed": {"checkpoint": checkpoint.as_posix(), "selected": history["selected"], "verification": replay,
                        "predictions": path.as_posix(), "predictions_at_cap65": cap_path.relative_to(root).as_posix(),
                        "predictions_at_cap65_sha256": sha256(cap_predictions).hexdigest(), "at_cap65": trim_cap},
        },
        "wall_seconds": perf_counter() - started,
    }
    write_file(output / "comparison.json", json_bytes(report), replace=True)
    print(f"Saved verified comparison to {output / 'comparison.json'}.", flush=True)


def main(root=PROJECT_ROOT):
    output = root / RUN
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        run(root, output)


if __name__ == "__main__":
    main()
