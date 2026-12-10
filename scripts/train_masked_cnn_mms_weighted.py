"""Train the seed-42 Gemini masked CNN with a 2:1 MMS-TTS training BCE weight."""

from collections import Counter
from hashlib import sha256
import json
from math import fsum, inf, isclose, nextafter
import msvcrt
from pathlib import Path
from statistics import median
from time import perf_counter

from scripts import baseline_cnn_training as training
from scripts.audit_masked_cnn_validation import write_csv
from scripts.baseline_cnn import PROJECT_ROOT
from scripts.build_v1_cnn_manifest import json_bytes, sha256_file, write_file
from scripts.masked_v1_cnn import MaskedSmallCNN
from scripts.train_masked_cnn_gemini import (
    EXPANDED, RUNS as BASELINE_RUN, SOURCES, encode_rows, evaluate, frozen_jsonl, read_json, require, weights_for,
)
from scripts.train_v1_cnn import to_samples


RUN = Path("runs/v1_cnn_masked_gemini_mms_weighted_seed42")
CAP_REPORT = Path("runs/v1_cnn_masked_gemini_edge_quiet_seed42/validation_false_alarm_cap65.json")
CAP_REPORT_HASH = "9d7518b6de28be7d6bb025503a47985b2b89b0a8e2dac48d54af2e92baeb3767"
FALSE_ALARM_CAP = 65
GENERATORS = ("MMS-TTS", "CosyVoice3", "Llafazani")
VALIDATION_COUNTS = {"Common Voice": 450, **dict.fromkeys(GENERATORS, 150)}


def mms_weights(samples):
    """Keep the control's human weights and redistribute its total AI weight."""
    weights, control = weights_for(samples)
    positive = [sample for sample in samples if sample.label == 1]
    relative = {sample.path: 2.0 if sample.source == "MMS-TTS" else 1.0 for sample in positive}
    require(2.0 in relative.values(), "MMS-TTS is missing from the AI training class.")
    target = control["total_weight_per_class"]["AI"]
    ai_scale = target / sum(relative.values())
    weights.update({path: value * ai_scale for path, value in relative.items()})
    totals = {name: fsum(weights[sample.path] for sample in samples if sample.label == label)
              for label, name in enumerate(training.LABEL_ORDER)}
    require(all(isclose(total, target, rel_tol=1e-12) for total in totals.values()),
            "The weighted classes do not have the expected totals.")
    policy = {
        "loss": "sample-weighted BCEWithLogitsLoss, divide by sum of batch weights",
        "validation_loss": control["validation_loss"],
        "train_class_count": control["train_class_count"],
        "relative_ai_weights": {"MMS-TTS": 2.0, "other_AI": 1.0},
        "ai_relative_weight_sum": sum(relative.values()),
        "ai_normalization_factor": ai_scale,
        "weight_per_clip": {"njeri": control["weight_per_clip"]["njeri"],
                            "MMS-TTS": 2 * ai_scale, "other_AI": ai_scale},
        "target_weight_per_class": target,
        "total_weight_per_class": totals,
    }
    return weights, policy


def scores_at_false_alarm_cap(predictions, cap):
    """Apply the smallest binary64 threshold meeting the Common Voice cap."""
    human_scores = sorted((row["score_ai"] for row in predictions if row["source"] == "Common Voice"),
                          reverse=True)
    require(0 <= cap < len(human_scores), "Cap must be smaller than the number of Common Voice clips.")
    boundary = human_scores[cap]
    threshold = nextafter(boundary, inf)
    prior_false_alarms = sum(score >= boundary for score in human_scores)
    counts = Counter(row["source"] for row in predictions)
    hits = Counter(row["source"] for row in predictions if row["score_ai"] >= threshold)
    false_alarms = hits["Common Voice"]
    real = counts["Common Voice"]
    synthetic = len(predictions) - real
    require(synthetic and false_alarms <= cap < prior_false_alarms, "Could not verify the minimum threshold.")
    tn, tp = real - false_alarms, hits.total() - false_alarms
    return {
        "threshold": threshold, "threshold_binary64_hex": threshold.hex(),
        "immediately_lower_threshold": boundary, "false_alarms_at_immediately_lower_threshold": prior_false_alarms,
        "common_voice_false_alarms": false_alarms, "common_voice_examples": real,
        "balanced_accuracy": (tn * synthetic + tp * real) / (2 * real * synthetic),
        "confusion_matrix": [[tn, false_alarms], [synthetic - tp, tp]],
        "recall_by_generator": {source: {"detected": hits[source], "total": counts[source],
                                        "recall": hits[source] / counts[source]}
                                for source in GENERATORS if counts[source]},
    }


def read_predictions(root, checkpoint, evidence, validation, threshold):
    path = checkpoint.parent / "validation_predictions.jsonl"
    rows = frozen_jsonl(root / path, evidence["predictions_sha256"])
    for row, pred in zip(validation, rows, strict=True):
        require(all(row[key] == pred[key] for key in ("sentence_id", "path", "sha256", "label", "source")),
                f"Prediction does not match validation manifest: {pred['path']}")
        score = pred["score_ai"]
        require(0 < score < 1 and pred["prediction"] == ("AI" if score >= threshold else "njeri"),
                f"Invalid saved prediction: {pred['path']}")
    return rows, path


def compare_pairs(validation, predictions_by_model):
    members = {}
    for index, row in enumerate(validation):
        if row["pair_generator"] == "MMS-TTS":
            pair = members.setdefault(row["sentence_id"], {})
            require(row["source"] not in pair, "Duplicate source inside a pair.")
            pair[row["source"]] = index
    require(len(members) == 150, "Expected 150 MMS-TTS/Common Voice pairs.")
    pairs = []
    for sentence, pair in members.items():
        require(pair.keys() == {"Common Voice", "MMS-TTS"}, f"Incomplete pair: {sentence}")
        real, mms = pair["Common Voice"], pair["MMS-TTS"]
        require(validation[real]["normalized_text"] == validation[mms]["normalized_text"], "Pair text differs.")
        item = {"sentence_id": sentence, "real_path": validation[real]["path"], "mms_path": validation[mms]["path"]}
        for model, rows in predictions_by_model.items():
            real_score, mms_score = rows[real]["score_ai"], rows[mms]["score_ai"]
            gap = mms_score - real_score
            item.update({f"{model}_real_score": real_score, f"{model}_mms_score": mms_score,
                         f"{model}_score_gap": gap,
                         f"{model}_higher_score": "MMS-TTS" if gap > 0 else "Common Voice" if gap < 0 else "tie"})
        pairs.append(item)
    rankings = {}
    for model in predictions_by_model:
        counts = Counter(pair[f"{model}_higher_score"] for pair in pairs)
        rankings[model] = {"mms_higher": counts["MMS-TTS"], "common_voice_higher": counts["Common Voice"],
                           "ties": counts["tie"],
                           "median_mms_minus_real_score": median(pair[f"{model}_score_gap"] for pair in pairs)}
    changes = Counter((pair["control_higher_score"], pair["mms_weighted_higher_score"]) for pair in pairs)
    rankings["transitions"] = [{"control": old, "mms_weighted": new, "count": count}
                               for (old, new), count in sorted(changes.items())]
    return pairs, rankings


def run(root, output):
    started = perf_counter()
    require(sha256_file(root / CAP_REPORT) == CAP_REPORT_HASH, "Prior cap comparison changed.")
    pinned_control = read_json(root / CAP_REPORT)["models"]["with_gemini"]
    baseline = read_json(root / BASELINE_RUN / "comparison.json")["arms"]["with_gemini"]
    base_checkpoint = Path(baseline["checkpoint"])
    require(base_checkpoint.as_posix() == pinned_control["checkpoint"]
            and sha256_file(root / base_checkpoint) == pinned_control["checkpoint_sha256"],
            "The existing no-augmentation control checkpoint differs.")
    archived = read_json(root / base_checkpoint.parent / "training_history.json")
    config = training.TrainingConfig(**archived["configuration"])
    require(config.seed == 42 and archived["selected"] == baseline["selected"]
            and baseline["manifest_sha256"] == archived["manifest_sha256"],
            "The control's training configuration is inconsistent.")
    digest = archived["manifest_sha256"]
    rows = frozen_jsonl(root / EXPANDED, digest)
    train = [row for row in rows if row["split"] == "train"]
    validation = [row for row in rows if row["split"] == "validation"]
    counts = {"train": Counter(row["source"] for row in train),
              "validation": Counter(row["source"] for row in validation)}
    validation_digest = sha256(encode_rows(validation)).hexdigest()
    require(len(train) + len(validation) == len(rows) and counts == {"train": SOURCES, "validation": VALIDATION_COUNTS}
            and validation_digest == read_json(root / CAP_REPORT)["validation_rows_sha256"],
            "Unexpected train/validation membership or order.")
    control, control_path = read_predictions(root, base_checkpoint, baseline["verification"], validation,
                                             archived["selected"]["threshold"])
    control_cap = scores_at_false_alarm_cap(control, FALSE_ALARM_CAP)
    require(all(control_cap[key] == pinned_control[key] for key in (
        "threshold", "confusion_matrix", "common_voice_false_alarms", "balanced_accuracy"
    )) and control_cap["recall_by_generator"]["MMS-TTS"]["detected"] == pinned_control["mms_tts_detected"] == 70,
            "Control predictions do not reproduce the prior cap analysis.")

    samples = {split: to_samples(root, group) for split, group in (("train", train), ("validation", validation))}
    weights, policy = mms_weights(samples["train"])
    configuration = {"training": vars(config), "augmentation": None, "weighting": policy,
                     "manifest": EXPANDED.as_posix(), "manifest_sha256": digest,
                     "validation_rows_sha256": validation_digest,
                     "checkpoint_selection": archived["checkpoint_selection"],
                     "threshold_selection": archived["threshold_selection"], "validation_false_alarm_cap": FALSE_ALARM_CAP}
    write_file(output / "configuration.json", json_bytes(configuration))
    saved = list(output.glob("run_*/training_history.json"))
    require(len(saved) <= 1, "Multiple saved weighted runs require review.")
    cache = {}
    if saved:
        run_dir = saved[0].parent
        history = read_json(saved[0])
        checked = read_json(output / "audio_verification.json")
        require(checked == {"manifest_sha256": digest, "verified_audio": {"train": len(train), "validation": len(validation)},
                            "test_audio_decoded": 0}, "Saved audio verification differs.")
    else:
        for row in rows:
            require(sha256_file(root / row["path"]) == row["sha256"], f"Audio hash mismatch: {row['path']}")
        write_file(output / "audio_verification.json", json_bytes({
            "manifest_sha256": digest, "verified_audio": {"train": len(train), "validation": len(validation)},
            "test_audio_decoded": 0,
        }))
        print(f"Verified {len(train)} train and {len(validation)} validation files. Training weights: {policy}", flush=True)
        with (output / "epoch_progress.jsonl").open("w", encoding="utf-8") as progress:
            def record_epoch(epoch):
                progress.write(json.dumps(epoch, allow_nan=False) + "\n")
                progress.flush()

            history, run_dir = training.train_baseline(
                root, config, output, EXPANDED, sample_weights=weights, epoch_callback=record_epoch,
                manifest_loader=lambda *_: (samples, counts, digest), model_factory=MaskedSmallCNN,
                include_lengths=True, mel_cache=cache,
            )
    matched = ("model", "configuration", "initial_state_sha256", "train_epoch_order_sha256", "runtime", "loss",
               "optimizer", "preprocessing", "manifest_sha256", "threshold_selection", "checkpoint_selection")
    require(all(history[key] == archived[key] for key in matched), "Training controls differ from the baseline.")
    checkpoint = (run_dir / "checkpoint.pt").relative_to(root)
    replay = evaluate(root, checkpoint, config, validation, cache, history["selected"], run_dir)
    weighted, predictions_path = read_predictions(root, checkpoint, replay, validation, history["selected"]["threshold"])
    weighted_cap = scores_at_false_alarm_cap(weighted, FALSE_ALARM_CAP)
    pairs, rankings = compare_pairs(validation, {"control": control, "mms_weighted": weighted})
    require(rankings["control"]["mms_higher"] == 128 and rankings["control"]["ties"] == 0, "Control pair results differ.")
    write_csv(output / "mms_pairs.csv", pairs)
    cap_predictions = encode_rows([{**row, "prediction": "AI" if row["score_ai"] >= weighted_cap["threshold"] else "njeri"}
                                   for row in weighted])
    cap_path = run_dir / "validation_cap65_predictions.jsonl"
    write_file(cap_path, cap_predictions)
    report = {
        "status": "verified", "analysis": "exploratory validation operating point",
        "validation_examples": len(validation), "configuration": configuration, "matched_controls": matched,
        "decision_rule": "score_ai >= threshold", "test_audio_decoded": 0,
        "mms_pairs": rankings,
        "models": {
            "control": {"checkpoint": base_checkpoint.as_posix(), "predictions": control_path.as_posix(),
                        "selected": archived["selected"], "verification": baseline["verification"], "at_cap65": control_cap},
            "mms_weighted": {"checkpoint": checkpoint.as_posix(), "predictions": predictions_path.as_posix(),
                             "selected": history["selected"], "verification": replay, "at_cap65": weighted_cap,
                             "predictions_at_cap65": cap_path.relative_to(root).as_posix(),
                             "predictions_at_cap65_sha256": sha256(cap_predictions).hexdigest()},
        },
        "wall_seconds": perf_counter() - started,
    }
    write_file(output / "comparison.json", json_bytes(report), replace=True)
    print(f"Verified comparison saved to {output / 'comparison.json'}.", flush=True)


def main(root=PROJECT_ROOT):
    output = root / RUN
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        run(root, output)


if __name__ == "__main__":
    main()
