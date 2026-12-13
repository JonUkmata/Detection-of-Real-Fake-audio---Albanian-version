"""Score the official WavLM + Nes2Net-X checkpoint on v1 validation."""

import argparse
from collections import Counter
from contextlib import chdir
import json
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter

import librosa
import numpy as np
import sklearn
import soundfile as sf
import soxr
import torch

from scripts import compare_aasist_validation as previous


COMMIT = "fceab5f2e30a96bcfaee941f5fc5a002b59fc3be"
CONFIG = Path("config/WavLM_Nes2Net_ASVspoof5.conf")
WEIGHTS = Path("epoch_14_0.051.pth")
WAVLM = Path("pretrained_models/WavLM-Large.pt")
WAVLM_HASH = "6fb4b3c3e6aa567f0a997b30855859cb81528ee8078802af439f7b2da0bf100f"
AASIST_ARCHIVE = Path("runs/v1_aasist_comparison_2026-12-12/paired_predictions.jsonl")
AASIST_HASH = "0fb863c0b189010adaab105dc9a61c8e9dfc686d91c7e39cbdd6f59c569895cc"
AASIST_THRESHOLD = 4.016286849975587
SMOKE_PER_SOURCE = 2


def checked_sha256(path, expected):
    actual = previous.sha256_file(path)
    previous.require(actual == expected, f"SHA-256 mismatch: {path.name}")
    return actual


def load_archives():
    for path in (previous.MANIFEST, previous.CNN_ARCHIVE, previous.CNN_RUN / "checkpoint.pt"):
        checked_sha256(previous.ROOT / path, previous.PINNED_HASHES[path])
    checked_sha256(previous.ROOT / AASIST_ARCHIVE, AASIST_HASH)
    manifest, cnn = previous.load_validation()
    aasist = previous.read_jsonl(previous.ROOT / AASIST_ARCHIVE)
    for clip, cnn_row, reference in zip(manifest, cnn, aasist, strict=True):
        previous.require(all(clip[key] == reference[key] for key in previous.MATCH_FIELDS),
                         f"AASIST archive identity or order mismatch: {clip['path']}")
        previous.require(reference["cnn_score_ai"] == cnn_row["score_ai"]
                         and reference["cnn_prediction"] == cnn_row["prediction"],
                         f"CNN scores disagree between archives: {clip['path']}")
        score = reference["aasist_score_ai"]
        previous.require(np.isfinite(score) and score == -reference["aasist_score_bonafide"]
                         and reference["aasist_prediction"] == previous.prediction(score, AASIST_THRESHOLD),
                         f"Invalid archived AASIST score or decision: {clip['path']}")
    return manifest, aasist


def load_model(upstream, config):
    sys.path.insert(0, str(upstream))
    from data_utils import pad
    from models.wavlm_nes2net import Model

    device = torch.device("cpu")
    # The official constructor reads the Microsoft base checkpoint from its cwd.
    with chdir(upstream):
        model = Model(config, device)
    weights = torch.load(upstream / WEIGHTS, map_location=device, weights_only=True, mmap=True)
    previous.require("Nested_Res2Net_TDNN.Build_in_Res2Nets.0.weighted_sum.0" in weights
                     and "ssl_model.model.encoder.layers.23.self_attn.q_proj.weight" in weights,
                     "Expected Nes2Net-X learnable fusion and the 24-layer WavLM encoder.")
    model.load_state_dict(weights, strict=True)
    return model.eval(), pad, len(weights), sum(p.numel() for p in model.parameters())


def score(rows, model, pad, sample_count, batch_size, path):
    start = perf_counter()
    batches = []
    with path.open("x", encoding="utf-8") as output, torch.inference_mode():
        for offset in range(0, len(rows), batch_size):
            batch_start = perf_counter()
            batch = rows[offset:offset + batch_size]
            audio = [previous.load_waveform(row, pad, sample_count) for row in batch]
            inputs = torch.stack([waveform for waveform, _ in audio])
            logits = model(inputs)
            previous.require(logits.shape == (len(batch), 2) and torch.isfinite(logits).all().item(),
                             f"Invalid logits in batch starting at {offset}.")
            for row, (_, (rate, channels, samples)), (spoof, bonafide) in zip(
                batch, audio, logits.tolist(), strict=True
            ):
                record = {
                    **{key: row[key] for key in previous.MATCH_FIELDS},
                    "native_sample_rate": rate, "native_channels": channels, "samples_at_16khz": samples,
                    "nes2net_logit_spoof": spoof, "nes2net_score_bonafide": bonafide, "nes2net_score_ai": -bonafide,
                }
                output.write(json.dumps(record, allow_nan=False) + "\n")
            output.flush()
            batches.append(perf_counter() - batch_start)
            count = offset + len(batch)
            if count % (25 * batch_size) == 0 or count == len(rows):
                print(f"Scored {count}/{len(rows)} in {perf_counter() - start:.1f} s", flush=True)
    return perf_counter() - start, batches


def compare(scores, archived):
    cap = previous.scores_at_false_alarm_cap([
        {"source": row["source"], "score_ai": row["nes2net_score_ai"]} for row in scores
    ], previous.FALSE_ALARM_CAP)
    paired = []
    for clip, reference in zip(scores, archived, strict=True):
        previous.require(all(clip[key] == reference[key] for key in previous.MATCH_FIELDS),
                         f"Archive pair mismatch: {clip['path']}")
        outcome = previous.prediction(clip["nes2net_score_ai"], cap["threshold"])
        paired.append({
            **reference, **clip, "nes2net_prediction": outcome, "nes2net_error": outcome != clip["label"],
        })
    models = {
        name: previous.metrics(paired, name, threshold)
        for name, threshold in (
            ("nes2net", cap["threshold"]), ("cnn", previous.CNN_THRESHOLD), ("aasist", AASIST_THRESHOLD),
        )
    }
    previous.require(models["cnn"]["common_voice_false_alarms"] == models["aasist"]["common_voice_false_alarms"]
                     == previous.FALSE_ALARM_CAP, "Unexpected archived false-alarm count.")
    transitions = {}
    for source in ("MMS-TTS", "Common Voice"):
        counts = Counter((row["cnn_prediction"] != row["label"], row["nes2net_error"])
                         for row in paired if row["source"] == source)
        transitions[source] = {
            "cnn_errors_corrected": counts[True, False], "new_nes2net_errors": counts[False, True],
            "both_wrong": counts[True, True], "both_correct": counts[False, False],
        }
    return paired, {"models": models, "cap": cap, "paired_errors": transitions}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream", type=Path, help="Local checkout of the official asvspoof5 branch")
    parser.add_argument("output", type=Path)
    parser.add_argument("--checkpoint-sha256", required=True, help="SHA-256 of the author-linked checkpoint")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=2)
    args = parser.parse_args()
    upstream = args.upstream.resolve()
    previous.require(not args.output.exists() and args.threads > 0 and args.batch_size > 0,
                     "Choose a new output directory and positive threads and batch size.")
    git = ["git", "-c", f"safe.directory={upstream.as_posix()}", "-C", str(upstream)]
    commit = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    previous.require(commit == COMMIT, "Wrong upstream commit.")
    previous.require(not subprocess.check_output([*git, "status", "--porcelain", "--untracked-files=no"],
                                                 text=True).strip(), "Tracked upstream files differ from the commit.")
    wavlm_hash = checked_sha256(upstream / WAVLM, WAVLM_HASH)
    weight_hash = checked_sha256(upstream / WEIGHTS, args.checkpoint_sha256)
    official_config = json.loads((upstream / CONFIG).read_text(encoding="utf-8"))
    config = official_config["model_config"]
    previous.require(config["architecture"] == "wavlm_nes2net" and config["nb_samp"] == 64600,
                     "Unexpected official model configuration.")
    manifest, archived = load_archives()
    if args.smoke:
        manifest = [row for source in previous.COUNTS
                    for row in [clip for clip in manifest if clip["source"] == source][:SMOKE_PER_SOURCE]]
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    start = perf_counter()
    model, pad, tensors, parameters = load_model(upstream, config)
    initialization_seconds = perf_counter() - start

    args.output.mkdir(parents=True)
    scores_path = args.output / "nes2net_scores.jsonl"
    seconds, batches = score(manifest, model, pad, config["nb_samp"], args.batch_size, scores_path)
    scores = previous.read_jsonl(scores_path)
    summary = {
        "scope": "validation smoke" if args.smoke else "exploratory v1 validation",
        "scored": len(scores),
        "scored_by_source": Counter(row["source"] for row in scores),
        "upstream_commit": commit,
        "upstream_branch": "asvspoof5",
        "checkpoint_name": WEIGHTS.as_posix(),
        "checkpoint_sha256": weight_hash,
        "checkpoint_bytes": (upstream / WEIGHTS).stat().st_size,
        "wavlm_initialization_sha256": wavlm_hash,
        "config_path": CONFIG.as_posix(),
        "config_sha256": previous.sha256_file(upstream / CONFIG),
        "official_config": official_config,
        "strict_state_dict_tensors": tensors,
        "parameters": parameters,
        "score_ai": "negative of the official bonafide logit (class 1)",
        "audio": "SoundFile, mono and 16 kHz soxr_hq when needed, official data_utils.pad to 64600",
        "initialization_seconds": initialization_seconds,
        "scoring_seconds": seconds,
        "scoring_seconds_per_clip": seconds / len(scores),
        "batch_seconds": batches,
        "runtime": {
            "python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
            "librosa": librosa.__version__, "soxr": soxr.__version__, "sklearn": sklearn.__version__,
            "soundfile": sf.__version__, "libsndfile": sf.__libsndfile_version__,
            "device": "cpu", "dtype": "float32", "seed": 0, "deterministic_algorithms": True,
            "threads": args.threads, "batch_size": args.batch_size,
        },
        "reference_sha256": {
            previous.MANIFEST.as_posix(): previous.PINNED_HASHES[previous.MANIFEST],
            previous.CNN_ARCHIVE.as_posix(): previous.PINNED_HASHES[previous.CNN_ARCHIVE],
            AASIST_ARCHIVE.as_posix(): AASIST_HASH,
        },
        "artifacts_sha256": {scores_path.name: previous.sha256_file(scores_path)},
    }
    if not args.smoke:
        paired, comparison = compare(scores, archived)
        paired_path = args.output / "paired_predictions.jsonl"
        previous.write_jsonl(paired_path, paired)
        summary["artifacts_sha256"][paired_path.name] = previous.sha256_file(paired_path)
        summary.update(comparison)
    previous.write_json(args.output / "summary.json", summary)


if __name__ == "__main__":
    main()
