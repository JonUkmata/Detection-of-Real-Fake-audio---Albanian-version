"""Compare paired v1 CNN runs over seeds 42, 43 and 44 using validation only."""

from dataclasses import replace
import json
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter

import torch

from scripts.audit_v1_cnn_errors import CHECKPOINT_HASH, MANIFEST_HASH, RUN
from scripts.baseline_cnn import PROJECT_ROOT, SmallCNN
from scripts.baseline_cnn_training import TrainingConfig, train_baseline
from scripts.build_v1_cnn_manifest import MANIFEST, json_bytes, sha256_file, write_file
from scripts.compare_masked_v1_cnn import BASE_FRAMES, LONG_FRAMES, padding_predictions, save_comparison
from scripts.masked_v1_cnn import MaskedSmallCNN
from scripts.train_v1_cnn import load_manifest, to_samples


OUTPUT = Path("runs/v1_cnn_masked_seed_comparison")
SEED42_RUN = Path("runs/v1_cnn_masked_seed42/run_bucx2blu")
SEED42_MASKED_HASH = "894dc1777224d7a673596a8c03c6d60fe22638a4f7fa4adfae5d9f67c8d45697"
MODELS = {"baseline": SmallCNN, "masked": MaskedSmallCNN}
CONTROL_FIELDS = ("configuration", "manifest_sha256", "initial_state_sha256", "train_epoch_order_sha256",
                  "split_counts_by_source", "decoded_counts", "preprocessing", "optimizer", "loss",
                  "threshold_selection", "checkpoint_selection", "runtime")
SOURCE_METRICS = ("human_false_positives", "MMS-TTS", "CosyVoice3", "Llafazani")


def read_json(path):
    return json.loads(path.read_bytes())


def archived_seed42(root):
    comparison = read_json(root / SEED42_RUN / "comparison.json")
    locations = {"baseline": (RUN, CHECKPOINT_HASH), "masked": (SEED42_RUN, SEED42_MASKED_HASH)}
    arms = {}
    for name, (directory, digest) in locations.items():
        path = directory / "checkpoint.pt"
        if sha256_file(root / path) != digest:
            raise ValueError(f"Frozen seed-42 checkpoint changed: {path}")
        history = read_json(root / directory / "training_history.json")
        arms[name] = {**comparison[name], "checkpoint": path.as_posix(), "checkpoint_sha256": digest,
                      "selected": history["selected"]}
    if comparison["manifest_sha256"] != MANIFEST_HASH or not comparison["train_with_boundary_mask"]:
        raise ValueError("Unexpected archived seed-42 comparison.")
    return {"seed": 42, "arms": arms, "comparison": (SEED42_RUN / "comparison.json").as_posix()}


def verify_pair(histories, config):
    baseline, masked = (histories[name] for name in MODELS)
    for field in CONTROL_FIELDS:
        if baseline[field] != masked[field]:
            raise ValueError(f"Paired training differs in {field} for seed {config.seed}.")
    if baseline["configuration"] != vars(config) or baseline["manifest_sha256"] != MANIFEST_HASH:
        raise ValueError(f"Unexpected training configuration for seed {config.seed}.")
    if any(result["test_audio_decoded"] != 0 or len(result["history"]) != config.epochs
           for result in histories.values()):
        raise ValueError(f"Unexpected split or training budget for seed {config.seed}.")


def verify_selected(report, selected):
    metrics = report[f"metrics_{BASE_FRAMES}"]
    if (metrics["confusion_matrix"] != selected["confusion_matrix"]
            or abs(metrics["balanced_accuracy"] - selected["balanced_accuracy"]) > 1e-15
            or any(metrics[source] != 150 - misses
                   for source, misses in selected["synthetic_as_human"].items())):
        raise ValueError("Reloaded checkpoint does not reproduce its selected validation result.")


def run_arm(root, output, name, factory, config, load_samples, mel_cache):
    started = perf_counter()
    locator = output / name / "completed.json"
    if locator.exists():
        recorded = read_json(locator)
        checkpoint_path = root / recorded["checkpoint"]
        if sha256_file(checkpoint_path) != recorded["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint hash differs: {checkpoint_path}")
        print(f"Reloading completed seed {config.seed} {name} run.", flush=True)
        return read_json(checkpoint_path.with_name("training_history.json")), recorded

    print(f"Starting seed {config.seed} {name}.", flush=True)
    with (output / "epoch_progress.jsonl").open("a", encoding="utf-8") as progress:
        def record_epoch(epoch):
            event = {"seed": config.seed, "model": name,
                     "elapsed_seconds": perf_counter() - started, **epoch}
            progress.write(json.dumps(event, allow_nan=False) + "\n")
            progress.flush()

        history, directory = train_baseline(
            root, config, output / name, MANIFEST, manifest_loader=load_samples, epoch_callback=record_epoch,
            model_factory=factory, include_lengths=name == "masked", mel_cache=mel_cache,
        )
    checkpoint_path = directory / "checkpoint.pt"
    recorded = {
        "checkpoint": checkpoint_path.relative_to(root).as_posix(),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "training_seconds": perf_counter() - started,
    }
    write_file(locator, json_bytes(recorded))
    print(f"Saved seed {config.seed} {name} at {checkpoint_path}.", flush=True)
    return history, recorded


def run_seed(root, output, config, validation, load_samples, mel_cache):
    directory = output / f"seed_{config.seed}"
    directory.mkdir(parents=True, exist_ok=True)
    existing = directory / "comparison.json"
    histories, recorded, models = {}, {}, {}
    for name, factory in MODELS.items():
        histories[name], recorded[name] = run_arm(root, directory, name, factory, config, load_samples, mel_cache)
        checkpoint = torch.load(root / recorded[name]["checkpoint"], map_location="cpu", weights_only=True)
        if any(checkpoint[key] != histories[name][key] for key in (*CONTROL_FIELDS, "selected")):
            raise ValueError(f"Checkpoint metadata differs from training history for seed {config.seed} {name}.")
        model = factory().cpu().to(memory_format=torch.channels_last).eval()
        model.load_state_dict(checkpoint["model_state_dict"])
        models[name] = (model, name == "masked")
    verify_pair(histories, config)
    if existing.exists():
        report = read_json(existing)
        if report["seed"] != config.seed or report["manifest_sha256"] != MANIFEST_HASH:
            raise ValueError(f"Invalid saved comparison: {existing}")
        for name, arm in report["arms"].items():
            verify_selected(arm, histories[name]["selected"])
            if (arm["checkpoint_sha256"] != recorded[name]["checkpoint_sha256"]
                    or sha256_file(directory / f"{name}_padding.csv") != arm["per_clip_csv_sha256"]):
                raise ValueError(f"Invalid saved artifacts for seed {config.seed} {name}.")
        return report

    torch.set_num_threads(config.cpu_threads)
    torch.use_deterministic_algorithms(True)
    # If both checkpoints were resumed without a feature cache, decode validation directly.
    cache = mel_cache if mel_cache else None
    records = padding_predictions(root, validation, config, models, mel_cache=cache)
    arms = {}
    for name, history in histories.items():
        selected = history["selected"]
        metrics = save_comparison(directory / f"{name}_padding.csv", records[name], selected["threshold"])
        verify_selected(metrics, selected)
        arms[name] = {**recorded[name], **metrics, "selected": selected}
    report = {
        "seed": config.seed, "manifest_sha256": MANIFEST_HASH, "train_with_boundary_mask": True,
        "matched_fields": CONTROL_FIELDS, "initial_state_sha256": histories["baseline"]["initial_state_sha256"],
        "train_epoch_order_sha256": histories["baseline"]["train_epoch_order_sha256"],
        "validation_clips": len(validation), "shared_frames_bitwise_verified_clips": len(validation),
        "frame_widths": [BASE_FRAMES, LONG_FRAMES], "test_audio_decoded": 0,
        "arms": arms, "comparison": existing.relative_to(root).as_posix(),
    }
    write_file(existing, json_bytes(report))
    print(f"Saved paired padding comparison for seed {config.seed}.", flush=True)
    return report


def summarize(reports):
    deltas = {}
    for report in reports:
        baseline, masked = (report["arms"][name][f"metrics_{BASE_FRAMES}"] for name in MODELS)
        deltas[str(report["seed"])] = {
            "balanced_accuracy_percentage_points": 100 * (masked["balanced_accuracy"] - baseline["balanced_accuracy"]),
            **{metric: masked[metric] - baseline[metric] for metric in SOURCE_METRICS},
        }
    summary = {}
    for metric in next(iter(deltas.values())):
        values = [run[metric] for run in deltas.values()]
        summary[metric] = {"mean": mean(values), "sample_standard_deviation": stdev(values)}
    return deltas, summary


def main(root=PROJECT_ROOT):
    started = perf_counter()
    output = root / OUTPUT
    output.mkdir(parents=True, exist_ok=True)
    rows, counts, digest, _ = load_manifest(root)
    if digest != MANIFEST_HASH:
        raise ValueError("Expected the frozen v1 manifest.")
    existing = archived_seed42(root)
    print("Verifying audio hashes for 7,200 train and 900 validation clips.", flush=True)
    for group in rows.values():
        for row in group:
            if sha256_file(root / row["path"]) != row["sha256"]:
                raise ValueError(f"Audio hash mismatch: {row['sentence_id']} {row['path']}")
    samples = {split: to_samples(root, group) for split, group in rows.items()}

    def load_samples(project_root, manifest_path):
        if project_root != root or manifest_path != MANIFEST or sha256_file(root / MANIFEST) != digest:
            raise ValueError("The v1 manifest changed or does not match the cached samples.")
        return samples, counts, digest

    config = TrainingConfig(mel_frames=BASE_FRAMES)
    mel_cache = {}
    reports = [existing]
    for seed in (43, 44):
        reports.append(run_seed(root, output, replace(config, seed=seed), rows["validation"], load_samples, mel_cache))
    if archived_seed42(root) != existing:
        raise ValueError("Seed-42 artifacts changed during the comparison.")
    deltas, summary = summarize(reports)
    report = {
        "manifest_sha256": MANIFEST_HASH, "frame_widths": [BASE_FRAMES, LONG_FRAMES],
        "test_audio_decoded": 0, "reports": reports, "deltas_masked_minus_baseline_1337": deltas,
        "paired_delta_summary": summary, "elapsed_seconds": perf_counter() - started,
    }
    write_file(output / "summary.json", json_bytes(report), replace=True)
    print(json.dumps({"deltas": deltas, "summary": summary}, indent=2), flush=True)


if __name__ == "__main__":
    main()
