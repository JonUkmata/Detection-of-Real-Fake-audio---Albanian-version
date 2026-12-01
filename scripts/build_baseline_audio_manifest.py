"""Join the fixed baseline with both synthesis reports and decode every audio file."""

from collections import Counter
import json
from pathlib import Path
from statistics import mean, quantiles, stdev

import numpy as np
import soundfile as sf

from scripts.run_baseline_mms_tts import SPLIT_COUNTS, baseline_rows
from scripts.run_baseline_tts_probe import (
    INTERIM, MANIFEST, MANIFEST_HASH, OUTPUT, PROJECT_ROOT, inspect_wav, read_json, sha256,
)


DESTINATION = INTERIM / "baseline_audio_1500_001"
SYNTHETIC_REPORTS = {
    "MMS-TTS": (
        OUTPUT / "mms_tts_baseline_report.json", 16000,
        "db9aea2f95939a9c748074f724e6e3ca9d0561e5c2fe87b739f83790ee41a826",
    ),
    "CosyVoice3": (
        OUTPUT / "cosyvoice3_baseline_report.json", 24000,
        "398a09dfa7f47451ec2a345e88521bc8811a6ebdf1141fc748403ab77d3bdf82",
    ),
}


def index_report(report: dict, sentence_splits: dict[str, str], source: str) -> dict[str, dict]:
    if (report["status"] != "complete" or report["manifest_sha256"] != MANIFEST_HASH
            or report["total_verified"] != len(sentence_splits)
            or report["missing_ids"] or report["failed_ids"]):
        raise ValueError(f"{source}: report is incomplete or uses a different sentence manifest.")
    samples = report["samples"]
    indexed = {row["text_id"]: row for row in samples}
    if len(indexed) != len(samples) or indexed.keys() != sentence_splits.keys():
        raise ValueError(f"{source}: duplicate or mismatched text IDs.")
    for text_id, row in indexed.items():
        if row["split"] != sentence_splits[text_id]:
            raise ValueError(f"{source}: split mismatch for {text_id}.")
    return indexed


def inspect_mp3(path: Path) -> tuple[dict, int]:
    info = sf.info(path)
    audio, rate = sf.read(path, dtype="float32", always_2d=True)
    if (info.format != "MP3" or rate != info.samplerate or rate <= 0
            or audio.shape[1] != info.channels or not audio.size
            or not np.isfinite(audio).all() or not np.any(audio)):
        raise ValueError(f"Invalid Common Voice MP3: {path}")
    return {
        "sha256": sha256(path), "frames": len(audio), "audio_seconds": len(audio) / rate,
        "sample_rate_hz": rate, "channels": info.channels,
    }, info.frames - len(audio)


def audio_path(value: str, paths_seen: set[Path]) -> Path:
    relative = Path(value)
    path = PROJECT_ROOT / relative
    resolved = path.resolve()
    if relative.is_absolute() or not resolved.is_relative_to(PROJECT_ROOT) or not path.is_file():
        raise ValueError(f"Audio path missing or outside the project: {value}")
    if resolved in paths_seen:
        raise ValueError(f"Audio file is linked more than once: {value}")
    paths_seen.add(resolved)
    return path


def duration_summary(seconds: list[float]) -> dict:
    percentiles = quantiles(seconds, n=100, method="inclusive")
    return {
        "count": len(seconds), "total": sum(seconds), "mean": mean(seconds),
        "std_sample": stdev(seconds), "min": min(seconds), "p05": percentiles[4],
        "p25": percentiles[24], "median": percentiles[49], "p75": percentiles[74],
        "p95": percentiles[94], "max": max(seconds),
    }


def build() -> tuple[list[dict], dict]:
    sentences = baseline_rows()
    sentence_splits = {row["text_id"]: row["split"] for row in sentences}
    reports = {}
    input_hashes = {MANIFEST.relative_to(PROJECT_ROOT).as_posix(): MANIFEST_HASH}
    for source, (path, _, expected_hash) in SYNTHETIC_REPORTS.items():
        if sha256(path) != expected_hash:
            raise ValueError(f"{source}: previously verified report SHA-256 does not match.")
        reports[source] = index_report(read_json(path), sentence_splits, source)
        input_hashes[path.relative_to(PROJECT_ROOT).as_posix()] = expected_hash

    paths_seen = set()
    audio = []
    metadata_duration_differences = 0
    mp3_frame_differences = []
    for row in sentences:
        shared = {key: row[key] for key in ("text_id", "sentence_id", "split", "shared_test")}
        path = audio_path(row["real_audio_path"], paths_seen)
        metrics, frame_difference = inspect_mp3(path)
        mp3_frame_differences.append(frame_difference)
        metadata_duration_differences += round(metrics["audio_seconds"] * 1000) != row["duration_ms"]
        audio.append({
            **shared, "path": path.relative_to(PROJECT_ROOT).as_posix(),
            "label": "njeri", "source": "Common Voice", **metrics,
        })
        for source, (_, rate, _) in SYNTHETIC_REPORTS.items():
            recorded = reports[source][row["text_id"]]
            path = audio_path(recorded["path"], paths_seen)
            metrics = inspect_wav(path, rate)
            if any(metrics[key] != recorded[key] for key in metrics):
                raise ValueError(f"{source}: WAV differs from its report for {row['text_id']}.")
            audio.append({
                **shared, "path": path.relative_to(PROJECT_ROOT).as_posix(),
                "label": "AI", "source": source, **metrics, "sample_rate_hz": rate, "channels": 1,
            })

    counts = Counter((row["source"], row["split"]) for row in audio)
    sources = ("Common Voice", *SYNTHETIC_REPORTS)
    if counts != {(source, split): count for source in sources for split, count in SPLIT_COUNTS.items()}:
        raise ValueError("Audio counts differ from the fixed splits.")
    if any(sha256(PROJECT_ROOT / path) != digest for path, digest in input_hashes.items()):
        raise ValueError("An input manifest or report changed during the audit.")

    return audio, {
        "status": "verified", "sentence_count": len(sentences), "audio_count": len(audio),
        "decoded_count": len(audio), "unique_paths": len(paths_seen),
        "sentences_with_all_three_sources_in_same_split": len(sentences),
        "shared_test_sentence_count": sum(row["shared_test"] for row in sentences),
        "label_counts": dict(Counter(row["label"] for row in audio)),
        "source_split_counts": {
            source: {split: counts[source, split] for split in SPLIT_COUNTS}
            for source in sources
        },
        "duration_seconds_by_source": {
            source: duration_summary([row["audio_seconds"] for row in audio if row["source"] == source])
            for source in sources
        },
        "duration_method": "Decoded frames divided by sampling rate. Inclusive linear percentiles.",
        "common_voice_metadata_duration_differences_at_1ms": metadata_duration_differences,
        "common_voice_info_minus_decoded_frames": {
            "different_count": sum(difference != 0 for difference in mp3_frame_differences),
            "min": min(mp3_frame_differences), "max": max(mp3_frame_differences),
        },
        "input_sha256": input_hashes,
    }


def main():
    audio, audit = build()
    DESTINATION.mkdir()
    path = DESTINATION / "audio_manifest.jsonl"
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        for row in audio:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    audit["audio_manifest_sha256"] = sha256(path)
    report = DESTINATION / "audio_audit.json"
    with report.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(audit, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
