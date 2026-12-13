"""Compare two frozen CNNs on the existing 174-pair v1 test package."""

from collections import Counter, defaultdict
from importlib.metadata import version
import math
from pathlib import Path
import platform
from unicodedata import category

import numpy as np
import torch

from scripts import audio_features as audio
from scripts import baseline_cnn_training as training
from scripts.band_stats_cnn import BandStatsCNN
from scripts.baseline_cnn import AudioSample
from scripts.compare_aasist_validation import (
    CNN_RUN, CNN_THRESHOLD, MANIFEST, MATCH_FIELDS, PINNED_HASHES, ROOT,
    prediction, read_jsonl, require, sha256_file, write_json,
)
from scripts.train_masked_cnn_gemini import read_json
from scripts.train_band_stats_cnn import OUTPUT as VALIDATION_RUN


OUT = ROOT / "runs/v1_band_stats_vs_app_test_2026-12-13"
TEST = Path("data/interim/v1_final_test_001/test_pairs.jsonl")
ARCHIVE = Path("runs/v1_final_test_evaluation_2026-12-10")
CANDIDATE = VALIDATION_RUN / "run_mmgkus9y"
GENERATORS = ("MMS-TTS", "CosyVoice3", "Llafazani")
THRESHOLDS = {"application": CNN_THRESHOLD, "main": 0.4237190944994857, "fewer_alarms": 0.6450249700538023}
PINS = {
    MANIFEST: PINNED_HASHES[MANIFEST],
    CNN_RUN / "checkpoint.pt": PINNED_HASHES[CNN_RUN / "checkpoint.pt"],
    CANDIDATE / "checkpoint.pt": "82b146660f8bea9980a1c582c16aeac106c9de2ee97ad529f4749f0b47597846",
    CANDIDATE / "training_history.json": "4954ab6953cb30db0befdf3c104c23130734af8f5e5f995496efcc6aee760126",
    CANDIDATE / "validation_predictions.jsonl": "50b11375614a81790de4d0606c9615d2bfc968ec13f2c3aad1e791662ce52194",
    VALIDATION_RUN / "summary.json": "b3db1d3a76267a9b4114964664a8b8944dce0ea60b30bc0fc204a9a681d795d6",
    VALIDATION_RUN / "real_voice_tradeoff.json": "da8a33eb2dab6f5da4d82f44e3d921a0d20d9bad0574c860dc95b4f7b17893bd",
    VALIDATION_RUN / "paired_predictions.jsonl": "6eea701cde093e6b8d6e879bab485e6b98431525026c91233e5584a47c3d8922",
    VALIDATION_RUN / "protocol.json": "17f477c047beb928854ca44ad0e4876ef21080a23e319742cad92033ca99029b",
    TEST: "786a685856e31321be69e10a5f7017c0e5f6cfbbb061c73c5d622eba77edb13a",
    TEST.parent / "scoring_protocol.json": "2ae1fd1455b2e08f15be8227f65c15b612e1e1c9b31f99dc867263001df1cd7d",
    ARCHIVE / "exposure_audit.json": "85604294fce998f9df64e9c6ebd69e426c44100de6cab2b0ab82b00a3a238e91",
    ARCHIVE / "run_8xs77aw2_predictions.jsonl": "2d14604eb62a6855e27e4d7b3f98b172d788e1adf9b8ac91a4f9a839ab436211",
}
PIPELINE_PATHS = ("scripts/audio_features.py", "scripts/baseline_cnn_training.py",
                  "scripts/masked_v1_cnn.py", "scripts/band_stats_cnn.py", "scripts/compare_band_stats_test.py")


def verify_pins():
    for path, digest in PINS.items():
        require(sha256_file(ROOT / path) == digest, f"Pinned artifact differs: {path}")


def load_model():
    history = read_json(ROOT / CANDIDATE / "training_history.json")
    cfg = training.TrainingConfig(**history["configuration"])
    require(vars(cfg) == {"seed": 44, "epochs": 8, "batch_size": 24, "learning_rate": 0.001,
                          "cpu_threads": 4, "mel_frames": 1337}, "Unexpected candidate configuration.")
    runtime = {"python": platform.python_version(), **{
        name: version(name) for name in ("torch", "numpy", "librosa", "soundfile", "scipy")
    }}
    expected_preprocessing = {"sample_rate_hz": audio.SAMPLE_RATE, "n_mels": audio.N_MELS,
                              "n_fft": audio.N_FFT, "hop_length": audio.HOP_LENGTH, "db_floor": audio.DB_FLOOR}
    require(runtime == history["runtime"] and expected_preprocessing == history["preprocessing"]
            and history["label_order"] == ["njeri", "AI"] and history["positive_label"] == "AI"
            and history["decision_rule"] == "sigmoid(logit) >= threshold"
            and history["model"] == "BandStatsCNN" and history["device"] == "cpu"
            and history["manifest_sha256"] == PINS[MANIFEST] and history["test_audio_decoded"] == 0,
            "Runtime, audio pipeline, labels or training provenance differs.")
    require(history["selected"]["epoch"] == 8 and history["selected"]["threshold"] == THRESHOLDS["main"],
            "Checkpoint selection differs.")
    checkpoint = torch.load(ROOT / CANDIDATE / "checkpoint.pt", map_location="cpu", weights_only=True)
    weights = checkpoint.pop("model_state_dict")
    require(checkpoint == history, "Checkpoint metadata differs from its history.")
    torch.set_num_threads(cfg.cpu_threads)
    torch.use_deterministic_algorithms(True)
    model = BandStatsCNN().to(memory_format=torch.channels_last)
    model.load_state_dict(weights, strict=True)
    require(sum(p.numel() for p in model.parameters()) == 1377, "Unexpected model size.")
    return model.eval(), cfg, history


def infer(model, config, rows):
    samples = [AudioSample(ROOT / row["path"], row["source"], int(row["label"] == "AI")) for row in rows]
    labels, batches = training._make_batches(samples, config.mel_frames, config.batch_size, include_lengths=True)
    order = torch.arange(len(labels))
    scores = []
    with torch.inference_mode():
        for features, _, lengths in batches(order):
            logits = model(features, lengths).squeeze(1)
            scores.extend(torch.sigmoid(logits.double()).tolist())
    require(len(scores) == len(rows) and all(math.isfinite(s) and 0 <= s <= 1 for s in scores),
            "Incorrect score count or nonfinite probability.")
    return scores


def verify_validation(model, config, history, rows):
    original = read_jsonl(ROOT / CANDIDATE / "validation_predictions.jsonl")
    paired = read_jsonl(ROOT / VALIDATION_RUN / "paired_predictions.jsonl")
    require(len(rows) == 900 and Counter(r["source"] for r in rows) ==
            {"Common Voice": 450, **dict.fromkeys(GENERATORS, 150)}, "Unexpected validation size.")
    require(len({(r["sentence_id"], r["source"]) for r in rows}) == 900, "Duplicate validation IDs.")
    scores = []
    for clip, pred, ref in zip(rows, original, paired, strict=True):
        require(all(clip[k] == pred[k] == ref[k] for k in MATCH_FIELDS), "Validation ID or audio mismatch.")
        require(sha256_file(ROOT / clip["path"]) == clip["sha256"], "Validation audio hash mismatch.")
        score = pred["score_ai"]
        require(math.isfinite(score) and 0 <= score <= 1 and score == ref["candidate_score_ai"]
                and pred["prediction"] == prediction(score, THRESHOLDS["main"]),
                "Validation score or decision mismatch.")
        scores.append(score)

    selected = training.select_threshold(np.array(scores), np.array([int(r["label"] == "AI") for r in rows]),
                                         [r["source"] for r in rows])
    require(all(history["selected"][k] == v for k, v in selected.items()), "Validation selection did not reproduce.")
    point = read_json(ROOT / VALIDATION_RUN / "real_voice_tradeoff.json")["models"]["candidate"][
        "minimum_false_alarms_at_weighted_recall"]
    positives = sorted((s for row, s in zip(rows, scores, strict=True) if row["label"] == "AI"), reverse=True)
    require(positives[394] == point["threshold"] == THRESHOLDS["fewer_alarms"],
            "Exact registered matched-recall threshold did not reproduce.")

    results = {}
    for name, expected in (("main", (430, 13)), ("fewer_alarms", (395, 5))):
        threshold = THRESHOLDS[name]
        fp = sum(r["label"] == "njeri" and s >= threshold for r, s in zip(rows, scores, strict=True))
        tp = sum(r["label"] == "AI" and s >= threshold for r, s in zip(rows, scores, strict=True))
        require((tp, fp) == expected, f"Reported validation counts did not reproduce for {name}.")
        results[name] = {"threshold": threshold, "threshold_binary64": threshold.hex(),
                         "synthetic_detected": tp, "false_alarms": fp, "total_per_class": 450}
    replayed = infer(model, config, rows)
    require(replayed == scores, "Archived validation probabilities did not reproduce exactly.")
    return results


def test_rows(train_validation):
    pairs = read_jsonl(ROOT / TEST)
    require(len(pairs) == 174 and Counter(p["generator"] for p in pairs) == dict.fromkeys(GENERATORS, 58)
            and all(p["split"] == "test" for p in pairs), "Unexpected test manifest.")
    for key in ("sentence_id", "normalized_text"):
        values = {p[key] for p in pairs}
        require(len(values) == 174 and all(values), f"Duplicated or empty test {key}.")
    expanded = []
    for index, pair in enumerate(pairs, start=1):
        for kind, source, label in (("real", "Common Voice", "njeri"), ("synthetic", pair["generator"], "AI")):
            record = pair[kind]
            expanded.append({"clip_index": len(expanded) + 1, "pair_index": index, "sentence_id": pair["sentence_id"],
                             "source": source, "label": label, "path": record["path"], "sha256": record["sha256"]})
    for key in ("path", "sha256"):
        require(len({r[key] for r in expanded}) == 348, f"Duplicate test {key}.")
    for row in expanded:
        require(sha256_file(ROOT / row["path"]) == row["sha256"], "Current test audio hash mismatch.")

    groups = {"sentence_id": {p["sentence_id"] for p in pairs},
              "normalized_text": {p["normalized_text"] for p in pairs},
              "path": {r["path"] for r in expanded}, "sha256": {r["sha256"] for r in expanded},
              "real_speaker_id": {p["speaker_id"] for p in pairs}}
    require(all(groups["real_speaker_id"]), "Missing speaker metadata in test.")
    intersections = {}
    for split in ("train", "validation"):
        selected = [r for r in train_validation if r["split"] == split]
        intersections[split] = {
            key: len(group & ({r["speaker_id"] for r in selected if r["source"] == "Common Voice"}
                              if key == "real_speaker_id" else {r[key] for r in selected}))
            for key, group in groups.items()
        }
        require(not any(intersections[split].values()), f"Train/validation overlap with test: {intersections}.")
    audit = read_json(ROOT / ARCHIVE / "exposure_audit.json")
    require(audit["status"] == "passed" and audit["manifest_sha256"] == PINS[TEST]
            and audit["verified_synthetic_origins"] == dict.fromkeys(GENERATORS, 58),
            "Historical exposure or test provenance audit did not pass.")
    def without_punctuation(text):
        return " ".join("".join(char if not category(char).startswith("P") else " "
                                for char in text).split())

    index = defaultdict(list)
    for row in train_validation:
        text = without_punctuation(row["normalized_text"])
        if text:
            index[text].append(row)
    collisions = []
    for pair in pairs:
        text = without_punctuation(pair["normalized_text"])
        matches = index[text]
        if matches:
            collisions.append({
                "test_sentence_id": pair["sentence_id"], "test_generator": pair["generator"],
                "test_normalized_text": pair["normalized_text"],
                "matches": [{field: match[field] for field in ("split", "source", "sentence_id", "normalized_text")}
                            for match in matches],
            })
    return expanded, intersections, len(groups["real_speaker_id"]), collisions


def verify_application(rows):
    app = read_jsonl(ROOT / ARCHIVE / "run_8xs77aw2_predictions.jsonl")
    for clip, archive in zip(rows, app, strict=True):
        require(all(clip[k] == archive[k] for k in clip)
                and archive["run"] == "run_8xs77aw2" and archive["epoch"] == 8
                and archive["threshold"] == THRESHOLDS["application"], "Application clip/pair or checkpoint mismatch.")
        score = archive["score_ai"]
        require(math.isfinite(score) and 0 <= score <= 1
                and archive["prediction"] == prediction(score, THRESHOLDS["application"]),
                "Stored application score or decision mismatch.")
    return app


def preflight():
    require(not OUT.exists(), "Choose a fresh output folder before preflight.")
    verify_pins()
    model, config, history = load_model()
    manifest = read_jsonl(ROOT / MANIFEST)
    require(Counter(r["split"] for r in manifest) == {"train": 8950, "validation": 900},
            "Unexpected training manifest counts.")
    points = verify_validation(model, config, history, [r for r in manifest if r["split"] == "validation"])
    rows, intersection, speakers, collisions = test_rows(manifest)
    verify_application(rows)
    original = read_json(ROOT / TEST.parent / "scoring_protocol.json")["models"]["primary"]
    require(original["frozen_test_threshold"] == THRESHOLDS["application"]
            and original["checkpoint_sha256"] == PINS[CNN_RUN / "checkpoint.pt"]
            and original["checkpoint"] == (CNN_RUN / "checkpoint.pt").as_posix()
            and original["epoch"] == 8, "Archived application operating point differs.")
    lock = {
        "status": "blocked_text_overlap" if collisions else "frozen_before_candidate_test_inference",
        "candidate_run": "run_mmgkus9y", "epoch": 8, "configuration": vars(config),
        "runtime": history["runtime"], "preprocessing": history["preprocessing"],
        "decision_rule": history["decision_rule"], "validation_operating_points": points,
        "thresholds": THRESHOLDS, "thresholds_binary64": {k: v.hex() for k, v in THRESHOLDS.items()},
        "artifact_sha256": {path.as_posix(): value for path, value in PINS.items()},
        "code_sha256": {path: sha256_file(ROOT / path) for path in PIPELINE_PATHS},
        "pairs": 174, "clips": len(rows), "common_voice_speaker_ids": speakers, "overlap_counts": intersection,
        "reference_test_reused": True, "validation_replay_max_abs_difference": 0,
        "punctuation_insensitive_text_collisions": collisions, "candidate_test_inference_passes": 0,
    }
    OUT.mkdir(parents=True)
    if collisions:
        write_json(OUT / "preflight_blocked.json", lock)
        raise SystemExit(f"{len(collisions)} test text collision(s). Stopped before candidate test inference.")
    write_json(OUT / "pre_inference_lock.json", lock)
    print("Pre-inference lock saved. Both validation operating points reproduced exactly.", flush=True)


if __name__ == "__main__":
    preflight()
