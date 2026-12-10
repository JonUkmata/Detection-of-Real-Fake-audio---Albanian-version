"""Compare paired Gemini masked CNNs with and without MMS-TTS training weights."""

from collections import Counter
from dataclasses import replace
from hashlib import sha256
import json
import msvcrt
from pathlib import Path
from statistics import mean
from time import perf_counter

from scripts import baseline_cnn_training as training
from scripts.baseline_cnn import PROJECT_ROOT
from scripts.build_v1_cnn_manifest import json_bytes, sha256_file, write_file
from scripts.masked_v1_cnn import MaskedSmallCNN
from scripts.train_masked_cnn_gemini import (
    EXPANDED, RUNS as CONTROL_RUN, SOURCES, encode_rows, evaluate, frozen_jsonl, read_json, require, weights_for,
)
from scripts.train_masked_cnn_mms_weighted import (
    FALSE_ALARM_CAP, RUN as WEIGHTED_RUN, VALIDATION_COUNTS, mms_weights, read_predictions, scores_at_false_alarm_cap,
)
from scripts.train_v1_cnn import to_samples


RUN = Path("runs/v1_cnn_masked_gemini_mms_weighted_seeds43_44")
SEEDS = (43, 44)
ARMS = ("control", "mms_weighted")
SEED42_HISTORY_HASH = "ee63853fc0973bba84f5a3f894976390fb4ba3a751b6e42df66c03758704f268"
FIXED_FIELDS = ("model", "device", "runtime", "optimizer", "loss", "preprocessing", "manifest_sha256",
                "checkpoint_selection", "threshold_selection")


def cap_metrics(report):
    recalls = report["recall_by_generator"]
    return {"common_voice_false_alarms": report["common_voice_false_alarms"],
            "mms_tts_detected": recalls["MMS-TTS"]["detected"], "mms_tts_recall": recalls["MMS-TTS"]["recall"],
            "cosyvoice3_recall": recalls["CosyVoice3"]["recall"], "llafazani_recall": recalls["Llafazani"]["recall"],
            "balanced_accuracy": report["balanced_accuracy"]}


def summarize(seed_pairs):
    """Average within-seed differences and each arm's metrics over the same seeds."""
    arm_metrics = [{arm: cap_metrics(pair["arms"][arm]["at_cap65"]) for arm in ARMS} for pair in seed_pairs]
    difference_rows = []
    for pair, metrics in zip(seed_pairs, arm_metrics, strict=True):
        difference_rows.append({"seed": pair["seed"], **{
            key: metrics["mms_weighted"][key] - value for key, value in metrics["control"].items()
        }})
    keys = arm_metrics[0]["control"]
    return {
        "difference_direction": "mms_weighted minus control",
        "differences_by_seed": difference_rows,
        "mean_difference": {key: mean(row[key] for row in difference_rows) for key in keys},
        "mean_by_arm": {arm: {key: mean(row[arm][key] for row in arm_metrics) for key in keys} for arm in ARMS},
    }


def run_arm(root, output, name, config, load_samples, weights, policy, archive, validation, cache):
    location = output / name
    location.mkdir(exist_ok=True)
    completed_path = location / "verified_summary.json"
    configuration = {"training": vars(config), "augmentation": None, "weighting": policy,
                     "manifest_sha256": archive["manifest_sha256"], "false_alarm_cap": FALSE_ALARM_CAP}
    write_file(location / "configuration.json", json_bytes(configuration))
    saved = list(location.glob("run_*/training_history.json"))
    require(len(saved) <= 1, f"Multiple training histories under {location}.")
    if saved:
        run_dir = saved[0].parent
        history = read_json(saved[0])
    else:
        print(f"Seed {config.seed}, {name}: starting training.", flush=True)
        with (location / "epoch_progress.jsonl").open("w", encoding="utf-8") as progress:
            def record_epoch(epoch):
                progress.write(json.dumps(epoch, allow_nan=False) + "\n")
                progress.flush()

            history, run_dir = training.train_baseline(
                root, config, location, EXPANDED, sample_weights=weights, manifest_loader=load_samples,
                epoch_callback=record_epoch, model_factory=MaskedSmallCNN, include_lengths=True, mel_cache=cache,
            )
    require(history["configuration"] == vars(config) and len(history["history"]) == config.epochs
            and all(history[field] == archive[field] for field in FIXED_FIELDS),
            f"Seed {config.seed}, {name}: training controls differ from seed 42.")
    checkpoint = (run_dir / "checkpoint.pt").relative_to(root)
    if completed_path.exists():
        expected = read_json(completed_path)
        require(expected["configuration"] == configuration and expected["checkpoint"] == checkpoint.as_posix()
                and expected["selected"] == history["selected"], "Saved arm summary differs from training history.")

    replay = evaluate(root, checkpoint, config, validation, cache, history["selected"], run_dir)
    predictions, path = read_predictions(root, checkpoint, replay, validation, history["selected"]["threshold"])
    cap_report = scores_at_false_alarm_cap(predictions, FALSE_ALARM_CAP)
    threshold = cap_report["threshold"]
    cap_predictions = encode_rows([{**row, "prediction": "AI" if row["score_ai"] >= threshold else "njeri"}
                                   for row in predictions])
    cap_path = run_dir / "validation_cap65_predictions.jsonl"
    write_file(cap_path, cap_predictions)
    result = {"configuration": configuration, "checkpoint": checkpoint.as_posix(),
              "predictions": path.as_posix(), "predictions_at_cap65": cap_path.relative_to(root).as_posix(),
              "predictions_at_cap65_sha256": sha256(cap_predictions).hexdigest(),
              "selected": history["selected"], "verification": replay, "at_cap65": cap_report,
              "initial_state_sha256": history["initial_state_sha256"],
              "train_epoch_order_sha256": history["train_epoch_order_sha256"]}
    write_file(completed_path, json_bytes(result))
    print(f"Seed {config.seed}, {name}: verified cap-65 results {cap_metrics(cap_report)}.", flush=True)
    return result


def run(root, output):
    started = perf_counter()
    comparison42_path = root / WEIGHTED_RUN / "comparison.json"
    verification42 = read_json(root / WEIGHTED_RUN / "independent_verification.json")
    require(verification42["status"] == "independently_verified"
            and sha256_file(comparison42_path) == verification42["comparison_sha256"], "Seed-42 evidence changed.")
    previous = read_json(comparison42_path)
    archive_path = root / Path(previous["models"]["control"]["checkpoint"]).parent / "training_history.json"
    require(archive_path.is_relative_to(root / CONTROL_RUN) and sha256_file(archive_path) == SEED42_HISTORY_HASH,
            "Seed-42 control history changed.")
    archive = read_json(archive_path)
    reference = training.TrainingConfig(**previous["configuration"]["training"])
    require(reference.seed == 42 and previous["configuration"]["augmentation"] is None
            and vars(reference) == archive["configuration"], "Seed-42 configuration differs.")
    digest = archive["manifest_sha256"]
    rows = frozen_jsonl(root / EXPANDED, digest)
    groups = {split: [row for row in rows if row["split"] == split] for split in ("train", "validation")}
    counts = {split: Counter(row["source"] for row in group) for split, group in groups.items()}
    validation = groups["validation"]
    validation_hash = sha256(encode_rows(validation)).hexdigest()
    require(sum(map(len, groups.values())) == len(rows)
            and counts == {"train": SOURCES, "validation": VALIDATION_COUNTS}
            and validation_hash == previous["configuration"]["validation_rows_sha256"],
            "Train or validation differs from seed 42.")
    for row in rows:
        require(sha256_file(root / row["path"]) == row["sha256"], f"Audio hash mismatch: {row['path']}")
    write_file(output / "audio_verification.json", json_bytes({
        "manifest_sha256": digest, "validation_rows_sha256": validation_hash,
        "verified_audio": {split: len(group) for split, group in groups.items()}, "test_audio_decoded": 0,
    }))
    print("Verified all 8,950 train and 900 validation audio hashes.", flush=True)
    samples = {split: to_samples(root, group) for split, group in groups.items()}
    policies = {"control": weights_for(samples["train"]), "mms_weighted": mms_weights(samples["train"])}
    require(policies["mms_weighted"][1] == previous["configuration"]["weighting"],
            "Weighted training policy differs from seed 42.")
    source_control = read_json(root / CONTROL_RUN / "comparison.json")["arms"]["with_gemini"]
    require(policies["control"][1] == source_control["weighting"], "Control training policy differs from seed 42.")
    cache = {}
    pairs = []
    for seed in SEEDS:
        seed_output = output / f"seed_{seed}"
        seed_output.mkdir(exist_ok=True)
        config = replace(reference, seed=seed)
        arms = {
            name: run_arm(root, seed_output, name, config, lambda *_: (samples, counts, digest),
                          *policies[name], archive, validation, cache)
            for name in ARMS
        }
        require(all(arms["control"][key] == arms["mms_weighted"][key]
                    for key in ("initial_state_sha256", "train_epoch_order_sha256")),
                f"Seed {seed} does not have matching paired initialization and shuffles.")
        pair = {"seed": seed, "arms": arms}
        write_file(seed_output / "comparison.json", json_bytes(pair))
        pairs.append(pair)
        print(f"Seed {seed}: matching initial state and all epoch shuffles verified.", flush=True)
    require(len(cache) == len(rows) or len(cache) == len(validation), "Unexpected feature cache membership.")
    write_file(output / "comparison.json", json_bytes({
        "status": "verified", "analysis": "exploratory paired validation comparison", "manifest_sha256": digest,
        "validation_rows_sha256": validation_hash, "validation_examples": len(validation), "false_alarm_cap": FALSE_ALARM_CAP,
        "test_audio_decoded": 0, "seed_pairs": pairs, "statistics": summarize(pairs), "wall_seconds": perf_counter() - started,
    }), replace=True)
    print(f"Saved paired comparison to {output / 'comparison.json'}.", flush=True)


def main(root=PROJECT_ROOT):
    output = root / RUN
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        run(root, output)


if __name__ == "__main__":
    main()
