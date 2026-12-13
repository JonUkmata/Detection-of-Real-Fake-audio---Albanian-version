"""Compare frozen official AASIST with the archived seed-44 CNN on v1 validation."""

import argparse
from collections import Counter
from hashlib import file_digest
import json
import math
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter

import librosa
import numpy as np
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
import soundfile as sf
import torch

from scripts.train_masked_cnn_mms_weighted import scores_at_false_alarm_cap


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = Path("data/interim/v1_cnn_gemini_001/audio_manifest.jsonl")
CNN_RUN = Path("runs/v1_cnn_masked_gemini_mms_weighted_seeds43_44/seed_44/control/run_8xs77aw2")
CNN_ARCHIVE = CNN_RUN / "validation_cap65_predictions.jsonl"
CNN_THRESHOLD = 0.3232223806325614
AASIST_COMMIT = "a04c9863f63d44471dde8a6abcb3b082b07cd1d1"
AASIST_CONFIG = Path("config/AASIST.conf")
AASIST_WEIGHTS = Path("models/weights/AASIST.pth")
PINNED_HASHES = {
    MANIFEST: "617c695fac25bbfff4bfce030cc17679c5f779ed64e93a849486a5a93aa79f28",
    CNN_ARCHIVE: "9946cdf952f52b28bd194acd8b746c32c6562210d77f87f472bf06c9a4721a7f",
    CNN_RUN / "checkpoint.pt": "b15e30902e178936b10b373f2164d266990c4e8d1f017b1ef71e94093759af49",
    AASIST_WEIGHTS: "51d2d9cf0738172f61e2a384ec50a54a55363240f67c971ed55a92435bc1a1c0",
}
COUNTS = {"Common Voice": 450, "MMS-TTS": 150, "CosyVoice3": 150, "Llafazani": 150}
MATCH_FIELDS = ("sentence_id", "path", "sha256", "label", "source")
SAMPLE_RATE = 16000
BATCH_SIZE = 4
THREADS = 4
FALSE_ALARM_CAP = 65


def sha256_file(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")


def prediction(score, threshold):
    return "AI" if score >= threshold else "njeri"


def load_validation():
    manifest = [row for row in read_jsonl(ROOT / MANIFEST) if row["split"] == "validation"]
    archived = read_jsonl(ROOT / CNN_ARCHIVE)
    require(Counter(row["source"] for row in manifest) == COUNTS, "Wrong validation source counts.")
    require(len({(row["sentence_id"], row["source"]) for row in manifest}) == len(manifest),
            "Duplicate validation clip IDs.")
    require(len({row["path"] for row in manifest}) == len(manifest), "Duplicate audio paths.")
    for row, cnn in zip(manifest, archived, strict=True):
        require(all(row[key] == cnn[key] for key in MATCH_FIELDS),
                f"Archive identity or order mismatch: {row['path']}")
        require(row["label"] == ("njeri" if row["source"] == "Common Voice" else "AI"),
                f"Wrong label: {row['path']}")
        require(0 <= cnn["score_ai"] <= 1 and cnn["prediction"] == prediction(cnn["score_ai"], CNN_THRESHOLD),
                f"Invalid archived CNN score or decision: {row['path']}")
    return manifest, archived


def load_waveform(row, pad, sample_count):
    path = ROOT / row["path"]
    require(sha256_file(path) == row["sha256"], f"Audio hash mismatch: {row['path']}")
    waveform, sample_rate = sf.read(path)
    require(waveform.shape[0] > 0 and np.isfinite(waveform).all(),
            f"Empty or nonfinite audio: {row['path']}")
    channels = 1 if waveform.ndim == 1 else waveform.shape[1]
    if channels > 1:
        waveform = waveform.mean(axis=1)
    elif waveform.ndim == 2:
        waveform = waveform[:, 0]
    if sample_rate != SAMPLE_RATE:
        waveform = librosa.resample(waveform, orig_sr=sample_rate, target_sr=SAMPLE_RATE, res_type="soxr_hq")
    require(waveform.size > 0 and np.isfinite(waveform).all(), f"Invalid waveform: {row['path']}")
    return torch.Tensor(pad(waveform, sample_count)), (sample_rate, channels, waveform.size)


def score_validation(rows, upstream, config):
    sys.path.insert(0, str(upstream))
    from data_utils import pad
    from models.AASIST import Model

    torch.set_num_threads(THREADS)
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    model = Model(config["model_config"])
    model.load_state_dict(torch.load(upstream / AASIST_WEIGHTS, map_location="cpu", weights_only=True))
    model.eval()
    sample_count = config["model_config"]["nb_samp"]
    results = []
    start = perf_counter()
    with torch.inference_mode():
        # Use the same batch shape in the smoke run and in full inference.
        for offset in range(0, len(rows), BATCH_SIZE):
            batch = rows[offset:offset + BATCH_SIZE]
            audio = [load_waveform(row, pad, sample_count) for row in batch]
            inputs = torch.stack([waveform for waveform, _ in audio])
            _, logits = model(inputs)
            require(logits.shape == (len(batch), 2) and torch.isfinite(logits).all().item(),
                    f"Invalid logits in batch starting at {offset}")
            for row, (_, (rate, channels, samples)), (spoof, bonafide) in zip(
                batch, audio, logits.tolist(), strict=True
            ):
                results.append({
                    **{key: row[key] for key in MATCH_FIELDS},
                    "native_sample_rate": rate, "native_channels": channels, "samples_at_16khz": samples,
                    "aasist_logit_spoof": spoof, "aasist_score_bonafide": bonafide, "aasist_score_ai": -bonafide,
                })
            if len(results) % 100 == 0 or len(results) == len(rows):
                print(f"Scored {len(results)}/{len(rows)} in {perf_counter() - start:.1f} s", flush=True)
    return results, perf_counter() - start


def metrics(rows, model, threshold):
    scores = [row[f"{model}_score_ai"] for row in rows]
    labels = [int(row["label"] == "AI") for row in rows]
    predicted = [int(row[f"{model}_prediction"] == "AI") for row in rows]
    hits = Counter(row["source"] for row, flag in zip(rows, predicted, strict=True) if flag)
    return {
        "threshold": threshold,
        "balanced_accuracy": float(balanced_accuracy_score(labels, predicted)),
        "roc_auc": float(roc_auc_score(labels, scores)),
        "common_voice_false_alarms": hits["Common Voice"],
        "common_voice_examples": COUNTS["Common Voice"],
        "recall_by_generator": {
            source: {"detected": hits[source], "total": total, "recall": hits[source] / total}
            for source, total in COUNTS.items() if source != "Common Voice"
        },
    }


def pair_predictions(scores, archived):
    cap = scores_at_false_alarm_cap(
        [{"source": row["source"], "score_ai": row["aasist_score_ai"]} for row in scores], FALSE_ALARM_CAP
    )
    paired = []
    for row, cnn in zip(scores, archived, strict=True):
        require(all(row[key] == cnn[key] for key in MATCH_FIELDS), f"Pair mismatch: {row['path']}")
        aasist_label = prediction(row["aasist_score_ai"], cap["threshold"])
        paired.append({
            **row, "cnn_score_ai": cnn["score_ai"], "cnn_prediction": cnn["prediction"],
            "aasist_prediction": aasist_label,
            "cnn_error": cnn["prediction"] != row["label"], "aasist_error": aasist_label != row["label"],
        })
    cnn_metrics = metrics(paired, "cnn", CNN_THRESHOLD)
    aasist_metrics = metrics(paired, "aasist", cap["threshold"])
    require(cnn_metrics["common_voice_false_alarms"] == FALSE_ALARM_CAP, "Wrong archived CNN point.")
    require(math.isclose(aasist_metrics["balanced_accuracy"], cap["balanced_accuracy"]),
            "AASIST balanced accuracy does not match the cap calculation.")
    transitions = {}
    for source in ("MMS-TTS", "Common Voice"):
        counts = Counter((row["cnn_error"], row["aasist_error"]) for row in paired if row["source"] == source)
        transitions[source] = {
            "cnn_errors_corrected": counts[True, False], "new_aasist_errors": counts[False, True],
            "both_wrong": counts[True, True], "both_correct": counts[False, False],
        }
    return paired, {"aasist": aasist_metrics, "cnn": cnn_metrics, "cap": cap, "paired_errors": transitions}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream", type=Path, help="Local clovaai/aasist checkout at the pinned commit")
    parser.add_argument("output", type=Path)
    parser.add_argument("--smoke", action="store_true", help="Score only the first two clips of each source")
    args = parser.parse_args()
    upstream = args.upstream.resolve()
    git = lambda *params: subprocess.check_output(["git", "-C", str(upstream), *params], text=True).strip()
    require(git("rev-parse", "HEAD") == AASIST_COMMIT, "Wrong upstream commit.")
    require(not git("status", "--porcelain"), "Upstream checkout is dirty.")
    for relative, expected in PINNED_HASHES.items():
        base = upstream if relative == AASIST_WEIGHTS else ROOT
        require(sha256_file(base / relative) == expected, f"Pinned hash mismatch: {relative}")
    manifest, archived = load_validation()
    config = json.loads((upstream / AASIST_CONFIG).read_text(encoding="utf-8"))
    require(config["model_path"] == "./" + AASIST_WEIGHTS.as_posix()
            and config["model_config"]["nb_samp"] == 64600, "Unexpected upstream configuration.")
    rows = manifest
    if args.smoke:
        rows = [row for source in COUNTS for row in [r for r in manifest if r["source"] == source][:2]]
    require(not args.output.exists(), "Choose a new output directory.")
    scores, elapsed = score_validation(rows, upstream, config)
    print("Verified upstream score direction: class 1 = bonafide, score_ai = -logit[1].", flush=True)

    args.output.mkdir(parents=True)
    scores_path = args.output / "aasist_scores.jsonl"
    write_jsonl(scores_path, scores)
    evidence = {
        "scope": "v1 validation smoke" if args.smoke else "exploratory v1 validation",
        "scored": len(scores),
        "scored_by_source": Counter(row["source"] for row in scores),
        "scoring_seconds": elapsed,
        "aasist_commit": AASIST_COMMIT,
        "pinned_sha256": {path.as_posix(): digest for path, digest in PINNED_HASHES.items()},
        "aasist_config_path": AASIST_CONFIG.as_posix(),
        "aasist_config_sha256": sha256_file(upstream / AASIST_CONFIG),
        "model_config": config["model_config"],
        "official_score": "bonafide logit (index 1); score_ai is its negative",
        "audio": {
            "decoder": "soundfile", "mono": "mean channels if needed", "target_sample_rate": SAMPLE_RATE,
            "resample": "librosa soxr_hq when needed", "length": "upstream data_utils.pad (prefix or tile)",
            "native_formats": {f"{rate} Hz / {channels}ch": count for (rate, channels), count in
                               Counter((row["native_sample_rate"], row["native_channels"]) for row in scores).items()},
            "length_at_16khz": dict(Counter(
                "crop" if row["samples_at_16khz"] > 64600 else
                "tile" if row["samples_at_16khz"] < 64600 else "exact" for row in scores)),
        },
        "runtime": {
            "python": platform.python_version(), "torch": torch.__version__, "librosa": librosa.__version__,
            "numpy": np.__version__, "soundfile": sf.__version__, "libsndfile": sf.__libsndfile_version__,
            "device": "cpu", "dtype": "float32", "batch_size": BATCH_SIZE, "threads": THREADS,
            "seed": 0, "deterministic_algorithms": True,
        },
        "artifacts_sha256": {scores_path.name: sha256_file(scores_path)},
    }
    if not args.smoke:
        paired, comparison = pair_predictions(scores, archived)
        paired_path = args.output / "paired_predictions.jsonl"
        write_jsonl(paired_path, paired)
        evidence["artifacts_sha256"][paired_path.name] = sha256_file(paired_path)
        evidence.update(comparison)
    write_json(args.output / "summary.json", evidence)


if __name__ == "__main__":
    main()
