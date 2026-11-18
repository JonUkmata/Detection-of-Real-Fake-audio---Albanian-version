"""Read-only technical audit of the 51 real recordings linked to the pilot.

Run from the repository root with .venv313:
python -B -m scripts.audit_real_pilot_audio
Only a new, ignored JSON report is written; existing outputs are preserved.
"""

import argparse
import csv
import json
import math
import platform
import subprocess
import sys
from collections import Counter
from pathlib import Path, PureWindowsPath

import numpy as np
import soundfile as sf

from scripts.audit_common_voice import discover_root, normalized_text, read_tsv, sha256


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CANDIDATES = PROJECT_ROOT / "data/interim/mms_tts_pilot_candidates"
DEFAULT_OUTPUT = PROJECT_ROOT / "data/interim/real_pilot_audio_audit_001"


def resolve_recordings(selected: list[dict], provenance: dict, validated: list[dict],
                       expected_groups: int = 50, expected_clips: int = 51) -> list[dict]:
    """Use provenance paths; verify identities and complete normalized-text groups."""
    ids = [row["candidate_id"] for row in selected]
    texts = [normalized_text(row["original_text"]) for row in selected]
    if len(ids) != expected_groups or len(set(ids)) != expected_groups or len(set(texts)) != expected_groups:
        raise ValueError("Selected group count, candidate IDs or normalized-text uniqueness mismatch.")
    if any(row["review_status"] != "approved" or not text or row["normalized_text"] != text
           for row, text in zip(selected, texts)):
        raise ValueError("Selected texts must be approved and match the existing normalization.")
    by_path = {row["path"]: row for row in validated}
    if len(by_path) != len(validated):
        raise ValueError("Duplicate validated clip paths.")
    paths_by_text = {text: set() for text in texts}
    for row in validated:
        text = normalized_text(row["sentence"])
        if text in paths_by_text:
            paths_by_text[text].add(row["path"])
    links = []
    for chosen, text in zip(selected, texts):
        entry = provenance.get(chosen["candidate_id"])
        if not entry or not entry.get("recordings"):
            raise ValueError("Missing candidate provenance or recording links.")
        recordings = entry["recordings"]
        paths = [row["path"] for row in recordings]
        if len(paths) != len(set(paths)) or set(paths) != paths_by_text[text]:
            raise ValueError("Provenance does not contain the complete validated text group.")
        if entry["representative_path"] != min(paths):
            raise ValueError("Representative path differs from the smallest provenance path.")
        if chosen["original_text"] != by_path[entry["representative_path"]]["sentence"]:
            raise ValueError("Representative original text differs from validated metadata.")
        for recording in recordings:
            path = recording["path"]
            relative = Path(path)
            if relative.is_absolute() or PureWindowsPath(path).drive or ".." in relative.parts:
                raise ValueError("Unsafe provenance clip path.")
            source = by_path[path]
            if any(recording[key] != source[key] for key in ("sentence_id", "client_id")):
                raise ValueError("Provenance recording identifiers differ from validated metadata.")
            links.append({"candidate_id": chosen["candidate_id"], "clip_path": path})
    if len(links) != expected_clips or len({row["clip_path"] for row in links}) != expected_clips:
        raise ValueError("Expected recording count or unique-path count mismatch.")
    return links


def duration_seconds(columns: list[str], rows: list[dict]) -> dict[str, float]:
    """The explicit duration[ms] header is the unit evidence; do not guess units."""
    if not {"clip", "duration[ms]"}.issubset(columns):
        raise ValueError("Expected explicit duration[ms] metadata units.")
    durations = {}
    for row in rows:
        value = float(row["duration[ms]"])
        if row["clip"] in durations or not math.isfinite(value) or value < 0:
            raise ValueError("Duplicate clip or invalid metadata duration.")
        durations[row["clip"]] = value / 1000
    return durations


def channel_measurements(samples: np.ndarray) -> list[dict]:
    """Compute each channel independently, with no finite-only substitution."""
    measurements = []
    for index in range(samples.shape[1]):
        channel = samples[:, index]
        nonfinite = int(np.count_nonzero(~np.isfinite(channel)))
        result = {"channel_index": index, "nonfinite_samples": nonfinite,
                  "all_zero": None, "absolute_peak": None, "rms": None}
        if channel.size == 0:
            result.update(status="invalid", reason="No decoded frames; peak/RMS/all-zero are undefined.")
        elif nonfinite:
            result.update(status="invalid", reason="Nonfinite samples; whole-channel peak/RMS/all-zero are invalid.")
        else:
            peak = float(np.max(np.abs(channel)))
            # Scale before squaring to avoid overflow for large finite float values.
            rms = peak * float(np.sqrt(np.mean((channel / peak) ** 2))) if peak else 0.0
            result.update(status="valid", reason=None, all_zero=bool(np.all(channel == 0)),
                          absolute_peak=peak, rms=rms)
        measurements.append(result)
    return measurements


def file_snapshot(path: Path) -> dict:
    try:
        if not path.exists():
            return {"exists": False, "size_bytes": None, "sha256": None, "error": None}
        return {"exists": True, "size_bytes": path.stat().st_size, "sha256": sha256(path), "error": None}
    except OSError as exc:
        return {"exists": None, "size_bytes": None, "sha256": None,
                "error": type(exc).__name__}


def inspect_recording(path: Path, snapshot: dict, metadata_seconds: float) -> dict:
    result = {"file_before": snapshot, "metadata_duration_seconds": metadata_seconds,
              "decode_status": "not_attempted", "decode_error": None,
              "decoder_format": None, "decoder_subtype": None, "sample_rate": None,
              "channels": None, "decoded_frames": None, "decoded_duration_seconds": None,
              "decoded_minus_metadata_seconds": None, "channel_measurements": []}
    if snapshot["error"]:
        result["status"] = "file_read_error"
    elif not snapshot["exists"]:
        result["status"] = "missing_file"
    elif snapshot["size_bytes"] == 0:
        result["status"] = "empty_file"
    else:
        try:
            with sf.SoundFile(path, mode="r") as audio:
                result.update(decoder_format=audio.format, decoder_subtype=audio.subtype,
                              sample_rate=audio.samplerate, channels=audio.channels)
                samples = audio.read(dtype="float64", always_2d=True)
            frames = len(samples)
            seconds = frames / result["sample_rate"]
            measurements = channel_measurements(samples)
            result.update(decode_status="success", decoded_frames=frames,
                          decoded_duration_seconds=seconds,
                          decoded_minus_metadata_seconds=seconds - metadata_seconds,
                          channel_measurements=measurements)
            if frames == 0:
                result["status"] = "no_decoded_frames"
            elif any(item["nonfinite_samples"] for item in measurements):
                result["status"] = "nonfinite_signal"
            elif all(item["all_zero"] for item in measurements):
                result["status"] = "all_zero_signal"
            else:
                result["status"] = "decoded_finite_nonzero"
        except Exception as exc:
            result.update(status="decode_error", decode_status="error", decode_error={
                "type": type(exc).__name__,
                "message": str(exc).replace(str(PROJECT_ROOT), "<PROJECT_ROOT>"),
                "interpretation": "Decoder failure; unsupported encoding and file faults are not distinguished automatically.",
            })
    return result


def audit_recordings(links: list[dict], paths: dict[str, Path], snapshots: dict,
                     durations: dict[str, float]) -> list[dict]:
    return [{**link, "audio_path": paths[link["clip_path"]].relative_to(PROJECT_ROOT).as_posix(),
             **inspect_recording(paths[link["clip_path"]], snapshots[link["clip_path"]],
                                 durations[link["clip_path"]])} for link in links]


def write_report(output: Path, report: dict) -> None:
    # Serialize before creating a directory; reject NaN/Infinity rather than emitting nonstandard JSON.
    text = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    output.mkdir(parents=True, exist_ok=False)
    with (output / "audit.json").open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(text)


def run(output: Path) -> dict:
    output = output.resolve()
    if output.exists():
        raise FileExistsError("Audit output already exists; preserve it.")
    if not output.is_relative_to(PROJECT_ROOT / "data/interim"):
        raise ValueError("Report directory must be inside data/interim.")
    relative = (output / "audit.json").relative_to(PROJECT_ROOT).as_posix()
    if subprocess.run(["git", "check-ignore", "--quiet", "--", relative], cwd=PROJECT_ROOT).returncode != 0:
        raise ValueError("The report must be ignored and untracked.")
    root = discover_root(PROJECT_ROOT / "data/raw/common_voice_27_sq")
    selected_path, provenance_path = CANDIDATES / "selected_texts.csv", CANDIDATES / "provenance.json"
    config_path = CANDIDATES / "config.json"
    reference_path = PROJECT_ROOT / "reports/common_voice_27_sq_metadata_audit.json"
    manifests = [selected_path, provenance_path, config_path, reference_path,
                 root / "validated.tsv", root / "clip_durations.tsv"]
    before = {p.relative_to(PROJECT_ROOT).as_posix(): sha256(p) for p in manifests}
    reference = json.loads(reference_path.read_text(encoding="utf-8-sig"))
    config = json.loads(config_path.read_text(encoding="utf-8-sig"))
    for name in ("validated.tsv", "clip_durations.tsv"):
        if sha256(root / name) != reference["files"][name]["sha256"]:
            raise ValueError("Dataset metadata differs from the reference audit.")
    if config["input_sha256"] != sha256(root / "validated.tsv") or config["reference_audit_sha256"] != sha256(reference_path):
        raise ValueError("Candidate-generation input hashes do not match current evidence.")
    with selected_path.open(encoding="utf-8-sig", newline="") as stream:
        selected = list(csv.DictReader(stream))
    provenance = json.loads(provenance_path.read_text(encoding="utf-8-sig"))
    _, validated = read_tsv(root / "validated.tsv")
    links = resolve_recordings(selected, provenance, validated)
    columns, duration_rows = read_tsv(root / "clip_durations.tsv")
    durations = duration_seconds(columns, duration_rows)
    if any(link["clip_path"] not in durations for link in links):
        raise ValueError("Missing duration metadata for a linked recording.")
    paths = {link["clip_path"]: (root / "clips" / link["clip_path"]).resolve() for link in links}
    if any(not path.is_relative_to((root / "clips").resolve()) for path in paths.values()):
        raise ValueError("Audio path escapes the dataset clips directory.")
    snapshots = {key: file_snapshot(path) for key, path in paths.items()}
    results = audit_recordings(links, paths, snapshots, durations)
    after = {p.relative_to(PROJECT_ROOT).as_posix(): sha256(p) for p in manifests}
    for result in results:
        result["file_after"] = file_snapshot(paths[result["clip_path"]])
        old, new = result["file_before"], result["file_after"]
        result["hash_status"] = ("unverifiable" if old["sha256"] is None or new["sha256"] is None
                                 else "unchanged" if old == new else "changed")
    summary = {
        "text_groups": len(selected), "unique_recordings": len(paths),
        "statuses": dict(Counter(row["status"] for row in results)),
        "decode_statuses": dict(Counter(row["decode_status"] for row in results)),
        "audio_hash_statuses": dict(Counter(row["hash_status"] for row in results)),
        "manifests_unchanged": before == after,
        "all_inputs_verified_unchanged": before == after and all(row["hash_status"] == "unchanged" for row in results),
    }
    report = {
        "configuration": {
            "dataset_version": config["dataset_version"], "python_version": platform.python_version(),
            "decoder": "soundfile / libsndfile", "soundfile_version": sf.__version__,
            "libsndfile_version": sf.__libsndfile_version__, "numpy_version": np.__version__,
            "available_decoder_formats": sf.available_formats(), "script_sha256": sha256(Path(__file__)),
            "decoding": "Read mode; float64 in-memory representation, always_2d=True; no resampling, mixing, trimming, normalization or audio writing",
            "duration_units": "Explicit duration[ms] column; divide by 1000 for seconds; difference = decoded - metadata",
            "rms": "Per channel: peak * sqrt(mean((samples / peak)**2)); zero for all-zero channel; null if empty/nonfinite",
            "scope": "Technical measurements only; no silence ratio, clipping labels, thresholds, exclusions, listening, ASR, transcript validation or human-origin verification",
        },
        "manifest_sha256_before": before, "manifest_sha256_after": after,
        "summary": summary, "recordings": results,
    }
    write_report(output, report)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-directory", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    try:
        if Path(sys.executable).resolve() != (PROJECT_ROOT / ".venv313/Scripts/python.exe").resolve():
            raise RuntimeError("Use the project's .venv313 interpreter.")
        summary = run(args.output_directory)
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        parser.exit(1, f"Technical audit stopped: {exc}\n")
    print(json.dumps(summary, indent=2, allow_nan=False))
    if not summary["all_inputs_verified_unchanged"]:
        parser.exit(1, "Report saved, but input immutability was not fully verified; review without rerunning.\n")


if __name__ == "__main__":
    main()
