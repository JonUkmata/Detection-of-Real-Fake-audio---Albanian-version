"""Run a recall-only check on existing Gemini pilot audio with frozen v1 models."""

from collections import Counter
import argparse
import json
import math
from pathlib import Path

import torch

from scripts.audit_v1_cnn_errors import MANIFEST_HASH, csv_bytes
from scripts.baseline_cnn import AudioSample, PROJECT_ROOT
from scripts.baseline_cnn_training import TrainingConfig, _make_batches
from scripts.build_v1_cnn_manifest import json_bytes, sha256_file, write_file
from scripts.masked_v1_cnn import MaskedSmallCNN


PILOT = Path("data/interim/gemini_multivoice_pilot_001")
PILOT_REPORTS = {
    PILOT / "summary.json": "450777c2b4240b294666a5e5c59a3b6acf5decc1ca474aae133df730e2058c33",
    PILOT / "extension_001/summary.json": "3683ac348ff9f1f78fa623cac1f43f1aabebe23ab9e221869b5c373b32425a39",
}
SEED_REPORT = Path("runs/v1_cnn_masked_seed_comparison/summary.json")
SEED_REPORT_HASH = "542b33e31bd8fcdc8141fec95f806bd6ccf3c4f04b8caa3b5d6b699a0fa439d0"
OUTPUT = SEED_REPORT.parent / "gemini_pilot_evaluation"
SHARED = ("gemini-listen-01", "gemini-listen-03", "gemini-listen-04")


def read_pinned(root, path, digest):
    if sha256_file(root / path) != digest:
        raise ValueError(f"Archived report changed: {path}")
    return json.loads((root / path).read_bytes())


def read_clips(root, audio_snapshot=None):
    clips = []
    audio_paths = []
    for (path, digest), expected in zip(PILOT_REPORTS.items(), (20, 60), strict=True):
        report = read_pinned(root, path, digest)
        if report["status"] != "complete" or report["verified_clips"] != expected or len(report["clips"]) != expected:
            raise ValueError(f"Unexpected verified clip set: {path}")
        for clip in report["clips"]:
            relative = path.parent / clip["id"] / "audio.wav"
            full_path = (root / relative).resolve()
            audio_path = full_path if audio_snapshot is None else audio_snapshot / f"{clip['id']}.wav"
            if (clip["audio"] != f"{clip['id']}/audio.wav"
                    or not full_path.is_relative_to((root / path.parent).resolve())
                    or clip["model"] != "gemini-3.8-flash-lite-tts"
                    or sha256_file(audio_path) != clip["sha256"]):
                raise ValueError(f"Gemini WAV provenance mismatch: {clip['id']}")
            clips.append({**clip, "path": relative.as_posix()})
            audio_paths.append(audio_path)
    pairs = Counter((row["voice"], row["sentence_id"]) for row in clips)
    voices = sorted({row["voice"] for row in clips})
    if (len(voices) != 25 or len({row["id"] for row in clips}) != 80
            or any(pairs[voice, sentence] != 1 for voice in voices for sentence in SHARED)):
        raise ValueError("The pilot must contain one clip per voice for each shared sentence.")
    return clips, voices, audio_paths


def load_model(root, report):
    seed = report["seed"]
    arm = report["arms"]["masked"]
    path = root / arm["checkpoint"]
    if sha256_file(path) != arm["checkpoint_sha256"]:
        raise ValueError(f"Checkpoint hash mismatch for seed {seed}.")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = TrainingConfig(**checkpoint["configuration"])
    comparison = json.loads((root / report["comparison"]).read_bytes())
    if (checkpoint["model"] != "MaskedSmallCNN" or checkpoint["manifest_sha256"] != MANIFEST_HASH
            or config != TrainingConfig(seed=seed, mel_frames=1337)
            or checkpoint["selected"] != arm["selected"]
            or checkpoint["selected"]["threshold"] != arm["threshold"]
            or comparison["train_with_boundary_mask"] is not True):
        raise ValueError(f"Unexpected model or inference configuration for seed {seed}.")
    model = MaskedSmallCNN(mask_before_second=True).to(memory_format=torch.channels_last).eval()
    model.load_state_dict(checkpoint["model_state_dict"])
    return model, config, arm


def counts(predictions):
    detected = sum(row["prediction"] == "AI" for row in predictions)
    return {"detected": detected, "total": len(predictions), "recall": detected / len(predictions)}


def summarize(predictions, voices):
    shared = [row for row in predictions if row["sentence_id"] in SHARED]
    return {
        "overall": counts(predictions),
        "shared": counts(shared),
        "by_voice": {voice: {
            "overall": counts([row for row in predictions if row["voice"] == voice]),
            "shared": counts([row for row in shared if row["voice"] == voice]),
        } for voice in voices},
    }


def evaluate(root=PROJECT_ROOT, audio_snapshot=None):
    clips, voices, audio_paths = read_clips(root, audio_snapshot)
    reports = read_pinned(root, SEED_REPORT, SEED_REPORT_HASH)["reports"]
    if [report["seed"] for report in reports] != [42, 43, 44]:
        raise ValueError("The three frozen pilot checkpoints are required.")
    samples = [AudioSample(path, "Gemini", 1) for path in audio_paths]
    mel_cache = {}
    all_predictions = []
    seed_results = {}
    torch.use_deterministic_algorithms(True)
    for report in reports:
        model, config, arm = load_model(root, report)
        torch.set_num_threads(config.cpu_threads)
        labels, batches = _make_batches(samples, config.mel_frames, config.batch_size,
                                        include_lengths=True, mel_cache=mel_cache)
        scores = []
        with torch.inference_mode():
            for features, _, lengths in batches(torch.arange(len(labels))):
                scores.extend(torch.sigmoid(model(features, lengths).squeeze(1).double()).tolist())
        cut = arm["threshold"]
        predictions = []
        for clip, score in zip(clips, scores, strict=True):
            if not math.isfinite(score):
                raise ValueError(f"Nonfinite score for {clip['id']}.")
            predictions.append({
                **{key: clip[key] for key in ("id", "sentence_id", "voice", "text", "path", "sha256")},
                "seed": config.seed, "shared_sentence": clip["sentence_id"] in SHARED,
                "label": "AI", "probability_ai": score, "threshold": cut,
                "prediction": "AI" if score >= cut else "njeri",
            })
        all_predictions.extend(predictions)
        seed_results[config.seed] = {
            "checkpoint": arm["checkpoint"], "checkpoint_sha256": arm["checkpoint_sha256"],
            "epoch": arm["selected"]["epoch"], "threshold": cut, "configuration": vars(config),
            **summarize(predictions, voices),
        }
    result = {
        "scope": "exploratory Gemini-only recall; no train, validation or v1 test audio read",
        "verified_wavs": len(clips), "shared_sentence_ids": SHARED, "v1_test_audio_decoded": 0,
        "pilot_reports": {path.as_posix(): digest for path, digest in PILOT_REPORTS.items()},
        "seed_report_sha256": SEED_REPORT_HASH, "decision_rule": "sigmoid(logit) >= original threshold",
        "seeds": seed_results,
    }
    destination = root / OUTPUT
    destination.mkdir(parents=True, exist_ok=True)
    write_file(destination / "predictions.csv", csv_bytes(all_predictions, tuple(all_predictions[0])))
    result["predictions_csv_sha256"] = sha256_file(destination / "predictions.csv")
    voice_rows = [
        {"seed": seed, "voice": voice, "scope": scope, **result}
        for seed, report in seed_results.items() for voice, metrics in report["by_voice"].items()
        for scope, result in metrics.items()
    ]
    write_file(destination / "recall_by_voice.csv", csv_bytes(voice_rows, tuple(voice_rows[0])))
    write_file(destination / "summary.json", json_bytes(result))
    for seed, report in seed_results.items():
        for group in ("overall", "shared"):
            values = report[group]
            print(f"Seed {seed} {group}: {values['detected']}/{values['total']} ({values['recall']:.2%})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio-snapshot", type=Path, help="Use hash-verified copies of the pilot WAVs.")
    evaluate(audio_snapshot=parser.parse_args().audio_snapshot)
