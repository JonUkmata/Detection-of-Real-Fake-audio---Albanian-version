"""Train the seed-42 masked CNN on Gemini-extended train and a matched v1 control."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import msvcrt
from pathlib import Path
from time import perf_counter

import numpy as np
import soundfile as sf
import torch

from scripts import baseline_cnn_training as training
from scripts.audio_features import HOP_LENGTH, SAMPLE_RATE
from scripts.audit_common_voice import normalized_text
from scripts.audit_gemini_train_review import (
    MANIFEST as SENTENCES, MANIFEST_HASH as GEMINI_HASH, MANIFEST_SHA256 as SENTENCE_HASH,
    OUTPUT as GEMINI, REVIEW, jsonl, overlap, real_id,
)
from scripts.baseline_cnn import PROJECT_ROOT
from scripts.build_v1_cnn_manifest import MANIFEST as V1, json_bytes, sha256_file, write_file
from scripts.compare_masked_v1_cnn_seeds import SEED42_MASKED_HASH
from scripts.masked_v1_cnn import MaskedSmallCNN
from scripts.train_v1_cnn import load_manifest, to_samples

DATA = Path("data/interim/v1_cnn_gemini_001")
EXPANDED = DATA / "audio_manifest.jsonl"
ARCHIVE_HISTORY_SHA256 = "984374bcdb577c883801671b83297d632fd5189bba573d82f20b5dc32c0e5cfa"
RUNS = Path("runs/v1_cnn_masked_gemini_seed42")
SOURCES = {"Common Voice": 4000, "MMS-TTS": 1200, "CosyVoice3": 1200,
           "Llafazani": 1200, "Gemini": 1350}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_bytes())


def frozen_jsonl(path, expected):
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == expected, f"SHA-256 mismatch: {path}")
    return jsonl(raw)


def encode_rows(rows):
    return b"".join((json.dumps(row, ensure_ascii=False) + "\n").encode() for row in rows)


def verify_audio(root, row, frames):
    path = root / row["path"]
    require(sha256_file(path) == row["sha256"], f"Audio SHA-256 mismatch: {path}")
    with sf.SoundFile(path) as stream:
        info = {"source_frames": stream.frames, "source_sample_rate": stream.samplerate}
    resampled = (info["source_frames"] * SAMPLE_RATE + info["source_sample_rate"] - 1) // info["source_sample_rate"]
    info["mel_frames"] = resampled // HOP_LENGTH + 1
    require(2 <= info["mel_frames"] <= frames, f"Audio outside mask/width bounds: {path}: {info}")
    require(all(row.get(name, value) == value for name, value in info.items()),
            f"Audio shape differs from manifest: {path}")
    return {**row, **info}


def row_from_link(gemini, link, real=False):
    row = {
        "sentence_id": gemini["sentence_id"], "text_id": gemini["sentence_id"], "text": gemini["text"],
        "normalized_text": gemini["normalized_text"], "split": "train", "speaker_id": gemini["speaker_id"],
        "pair_generator": "Gemini", "source": "Common Voice" if real else "Gemini",
        "label": "njeri" if real else "AI",
        "path": link["real_audio_path"] if real else (DATA / "gemini_wav" / f"{gemini['sentence_id']}.wav").as_posix(),
        "sha256": link["real_sha256"] if real else link["gemini_sha256"],
    }
    if not real:
        row["source_audio_path"] = (GEMINI.relative_to(PROJECT_ROOT) / link["gemini_audio"]).as_posix()
    return row


def build(root, v1, baseline_digest, frames):
    report_path = REVIEW / "audit_report.json"
    report = read_json(report_path)
    require(report["passing_clips"] == 1350 and not report["issues"] and
            report["gemini_manifest_sha256"] == GEMINI_HASH and report["joined_manifest_sha256"] == baseline_digest
            and report["v1_manifest_sha256"] == SENTENCE_HASH, "Gemini provenance audit is missing or inconsistent")
    gemini = frozen_jsonl(GEMINI / "manifest.jsonl", GEMINI_HASH)
    cv = frozen_jsonl(root / SENTENCES, SENTENCE_HASH)
    links = {row["sentence_id"]: row for row in jsonl((REVIEW / "real_synthetic_links.jsonl").read_bytes())}
    require(len(links) == len(gemini) == len({row["sentence_id"] for row in gemini}) == 1350,
            "Gemini manifest or provenance links have wrong ID cardinality")
    real = {row["sentence_id"]: row for row in v1["train"] if row["label"] == "njeri"}
    synthetic = {row["sentence_id"]: row["source"] for row in v1["train"] if row["label"] == "AI"}
    sizes = Counter(row["split"] for row in cv)
    require(sizes == {"train": 4000, "validation": 500, "test": 500}, "Unexpected frozen v1 split size")
    parents = {row["sentence_id"]: row for row in cv if row["split"] == "train"}
    existing = Counter()
    added = []
    for row in gemini:
        key = row["sentence_id"]
        parent, link = parents[key], links[key]
        prior = synthetic.get(key)
        require(row["split"] == "train" and row["id"] == key and not link["issues"]
                and row["text"] == parent["sentence"]
                and row["speaker_id"] == parent["speaker_id"]
                and row["normalized_text"] == parent["normalized_text"] == link["normalized_text"]
                and row["real_audio_path"] == parent["real_audio_path"] == link["real_audio_path"]
                and link["real_clip_id"] == real_id(parent["real_audio_path"])
                and link["gemini_audio"] == f"clips/{key}/audio.wav"
                and link["existing_generator"] == row["existing_generator"] == prior,
                f"Inconsistent Gemini provenance: {key}")
        existing[prior or "unpaired"] += 1
        if prior:
            require((real[key]["path"], real[key]["sha256"]) ==
                    (link["real_audio_path"], link["real_sha256"]), f"Shared real recording mismatch: {key}")
        else:
            require(key not in real, f"Unpaired sentence unexpectedly in joined train: {key}")
            added.append(row_from_link(row, link, real=True))
        added.append(row_from_link(row, link))
    require(dict(existing) == report["previous_synthetic_by_generator"], "Prior generator counts differ from audit")
    expanded = v1["train"] + added
    actual = Counter(row["source"] for row in expanded)
    real_rows = [row for row in expanded if row["label"] == "njeri"]
    require(actual == SOURCES and len(expanded) == 8950 and len(real_rows) == 4000 and
            len({real_id(row["path"]) for row in real_rows}) == 4000 and
            len({row["sha256"] for row in real_rows}) == 4000, "Expanded train count or real deduplication failed")
    require(len({row["path"] for row in expanded + v1["validation"]}) == 9850, "A clip path is repeated")
    require(v1["validation"] and len(v1["validation"]) == 900, "Unexpected validation size")

    overlaps = {split: overlap(real_rows_with_path(real_rows), [row for row in cv if row["split"] == split])
                for split in ("validation", "test")}
    require(set(row["sentence_id"] for row in real_rows) == parents.keys(), "Missing v1 train sentence")
    require(all(parent["normalized_text"] == normalized_text(parent["sentence"]) for parent in cv),
            "Frozen normalized text differs")
    require(not any(ids for group in overlaps.values() for ids in group.values()), f"Split overlap: {overlaps}")
    require(len({row["normalized_text"] for row in real_rows}) == 4000, "Repeated train text")
    print("Split and count checks passed. Checking SHA-256 and frame limits for train and validation.", flush=True)
    expanded = [verify_audio(root, row, frames) for row in expanded]
    validation = [verify_audio(root, row, frames) for row in v1["validation"]]
    require(validation == v1["validation"], "Validation rows changed")
    content = encode_rows(expanded + validation)
    expanded_digest = sha256(content).hexdigest()
    write_file(root / EXPANDED, content)
    audit = {
        "status": "verified", "manifest_sha256": expanded_digest, "baseline_manifest_sha256": baseline_digest,
        "gemini_manifest_sha256": GEMINI_HASH, "gemini_audit_sha256": sha256_file(report_path),
        "v1_split_manifest_sha256": SENTENCE_HASH,
        "split_counts_by_source": {"train": dict(actual), "validation": dict(Counter(x["source"] for x in validation))},
        "validation_rows_sha256": sha256(encode_rows(validation)).hexdigest(), "overlap_ids": overlaps,
        "prior_synthetic_by_generator": dict(existing), "test_audio_decoded": 0,
        "real_unique": len(real_rows), "synthetic": len(expanded) - len(real_rows),
        "max_mel_frames": max(row["mel_frames"] for row in expanded + validation),
    }
    write_file(root / DATA / "audit.json", json_bytes(audit))
    print(f"Verified 8,950 train and the same 900 validation audio files. Manifest: {expanded_digest}", flush=True)
    return {"train": expanded, "validation": validation}, audit


def real_rows_with_path(rows):
    return [{**row, "real_audio_path": row["path"]} for row in rows]


def weights_for(samples):
    counts = Counter(sample.label for sample in samples)
    require(counts.keys() == {0, 1}, "Both classes are required in train")
    weights = {label: len(samples) / (2 * count) for label, count in counts.items()}
    names = training.LABEL_ORDER
    return {sample.path: weights[sample.label] for sample in samples}, {
        "rule": "N/(2*n_class), weighted mean within batch, train only",
        "train_class_count": {names[label]: counts[label] for label in (0, 1)},
        "weight_per_clip": {names[label]: weights[label] for label in (0, 1)},
        "total_weight_per_class": {names[label]: weights[label] * counts[label] for label in (0, 1)},
        "validation_loss": "unweighted BCEWithLogitsLoss",
    }


def evaluate(root, checkpoint_path, config, validation, cache, selected, output, *, model_factory=MaskedSmallCNN):
    checkpoint = torch.load(root / checkpoint_path, map_location="cpu", weights_only=True)
    require(checkpoint["selected"] == selected and checkpoint["configuration"] == vars(config), "Checkpoint metadata differs from history")
    model = model_factory().to(memory_format=torch.channels_last)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    labels, batches = training._make_batches(to_samples(root, validation), config.mel_frames, config.batch_size,
                                            include_lengths=True, mel_cache=cache)
    probabilities = []
    with torch.inference_mode():
        for features, _, lengths in batches(torch.arange(len(labels))):
            probabilities.extend(torch.sigmoid(model(features, lengths).squeeze(1).double()).tolist())
    scores = np.array(probabilities)
    replay = training.select_threshold(scores, labels.numpy(), [row["source"] for row in validation])
    require(all(selected[key] == value for key, value in replay.items()),
            "Reloaded checkpoint did not reproduce validation selection")
    detected = {}
    for source in ("MMS-TTS", "CosyVoice3", "Llafazani"):
        subset = [(row, score) for row, score in zip(validation, scores, strict=True) if row["source"] == source]
        hits = sum(int(score >= selected["threshold"]) for _, score in subset)
        detected[source] = {"detected": hits, "total": len(subset), "recall": hits / len(subset)}
    predictions = encode_rows([
        {**{name: row[name] for name in ("sentence_id", "path", "sha256", "label", "source")},
         "score_ai": float(score), "prediction": training.LABEL_ORDER[int(score >= selected["threshold"])]}
        for row, score in zip(validation, scores, strict=True)
    ])
    write_file(output / "validation_predictions.jsonl", predictions)
    return {"validation_examples": len(validation), "checkpoint_sha256": sha256_file(root / checkpoint_path),
            "predictions_sha256": sha256(predictions).hexdigest(),
            "common_voice_false_positives": replay["confusion_matrix"][0][1], "common_voice_total": 450,
            "recall_by_generator": detected, "metrics": replay}


def arm(root, name, config, groups, manifest, digest, archived, cache):
    output = root / RUNS / name
    output.mkdir(parents=True, exist_ok=True)
    samples = {key: to_samples(root, group) for key, group in groups.items()}
    counts = {key: Counter(row["source"] for row in group) for key, group in groups.items()}
    weights, policy = weights_for(samples["train"])
    write_file(output / "weighting.json", json_bytes(policy))
    completed = output / "verified_summary.json"
    if completed.exists():
        saved = read_json(completed)
        require(saved["manifest_sha256"] == digest and saved["weighting"] == policy and
                sha256_file(root / saved["checkpoint"]) == saved["verification"]["checkpoint_sha256"],
                f"Cannot reuse {name}: evidence differs")
        return saved
    started = perf_counter()
    print(f"{name}: {policy}", flush=True)

    def loader(project_root, manifest_path):
        require(sha256_file(project_root / manifest_path) == digest, "Manifest changed before training")
        return samples, counts, digest

    saved_runs = [history.parent for history in output.glob("run_*/training_history.json")
                  if (history.parent / "checkpoint.pt").is_file()]
    require(len(saved_runs) <= 1, f"Multiple saved runs require reconciliation: {name}")
    if saved_runs:
        run_dir = saved_runs[0]
        result = read_json(run_dir / "training_history.json")
        print(f"{name}: recovering completed training from {run_dir}", flush=True)
    else:
        with (output / "epoch_progress.jsonl").open("a", encoding="utf-8") as progress:
            def epoch_callback(epoch):
                progress.write(json.dumps(epoch, allow_nan=False) + "\n")
                progress.flush()

            result, run_dir = training.train_baseline(
                root, config, output, manifest, sample_weights=weights, manifest_loader=loader,
                epoch_callback=epoch_callback, model_factory=MaskedSmallCNN, include_lengths=True, mel_cache=cache,
            )
    require(result["manifest_sha256"] == digest and result["model"] == "MaskedSmallCNN"
            and result["loss"] == "sample-weighted BCEWithLogitsLoss (train only)"
            and len(result["history"]) == config.epochs, f"Saved training evidence differs: {name}")
    require(all(result[key] == archived[key] for key in ("configuration", "initial_state_sha256", "preprocessing",
            "optimizer", "checkpoint_selection", "threshold_selection")), "Experiment differs from saved v1 controls")
    if name == "control_no_gemini":
        require(result["train_epoch_order_sha256"] == archived["train_epoch_order_sha256"], "Control shuffle changed")
    checkpoint_path = (run_dir / "checkpoint.pt").relative_to(root)
    verification = evaluate(root, checkpoint_path, config, groups["validation"], cache, result["selected"], run_dir)
    summary = {"checkpoint": checkpoint_path.as_posix(), "run": run_dir.relative_to(root).as_posix(),
               "manifest_sha256": digest, "configuration": result["configuration"], "weighting": policy,
               "selected": result["selected"], "verification": verification,
               "last_epoch_training_seconds": result["history"][-1]["elapsed_training_seconds"],
               "verification_or_run_seconds": perf_counter() - started, "test_audio_decoded": 0}
    write_file(completed, json_bytes(summary))
    print(f"{name}: checkpoint verified at {checkpoint_path}", flush=True)
    return summary


def main(root=PROJECT_ROOT):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    (root / RUNS).mkdir(parents=True, exist_ok=True)
    with (root / RUNS / ".lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        archive = root / DATA / "v1_seed42_training_history.json"
        require(sha256_file(archive) == ARCHIVE_HISTORY_SHA256, "Archived seed-42 history hash changed")
        archived = read_json(archive)
        config = training.TrainingConfig(**archived["configuration"])
        require(config.seed == 42 and config.mel_frames == 1337 and config.epochs == 8 and
                archived["model"] == "MaskedSmallCNN" and archived["loss"] == "BCEWithLogitsLoss",
                "Expected archived seed-42 masked v1 configuration")
        v1, _, digest, _ = load_manifest(root)
        require(archived["manifest_sha256"] == digest, "Archived training manifest differs")
        expanded, audit = build(root, v1, digest, config.mel_frames)
        if args.prepare_only:
            return
        cache = {}
        results = {
            "with_gemini": arm(root, "with_gemini", config, expanded, EXPANDED, audit["manifest_sha256"], archived, cache),
            "control_no_gemini": arm(root, "control_no_gemini", config, v1, V1, digest, archived, cache),
        }
        require(len(cache) in (0, 900, 8100, 9850), "Unexpected feature cache path count")
        report = {"status": "verified", "validation_rows_sha256": audit["validation_rows_sha256"],
                  "archive": {"checkpoint_sha256": SEED42_MASKED_HASH, "selected": archived["selected"],
                              "loss": archived["loss"], "weight_per_clip": {"njeri": 1.0, "AI": 1.0}},
                  "test_audio_decoded": 0, "arms": results}
        write_file(root / RUNS / "comparison.json", json_bytes(report))
        print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
