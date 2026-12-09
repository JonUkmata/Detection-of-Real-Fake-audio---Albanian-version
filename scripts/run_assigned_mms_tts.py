"""Generate or verify the fixed MMS-TTS train/validation assignment."""

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
from hashlib import sha256 as hash_bytes
import json
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

from scripts.run_baseline_mms_tts import (
    PILOT, WAV_DIR as BASELINE_WAV, baseline_rows, existing_wav, make_entry,
    output_identity, verified_pilot, write_verified_wav,
)
from scripts.run_baseline_tts_probe import (
    INTERIM, MANIFEST, MANIFEST_HASH, PROJECT_ROOT, PYTHON, load_mms,
    pilot_settings, read_json, targets,
)


ASSIGNMENT = INTERIM / "generator_assignment_v1/mms_tts_train_validation.jsonl"
ASSIGNMENT_HASH = "9e1eeed234f2383ffc10d8cdf5a8e827da95129005cf6708eef22f6b5316ef20"
V1 = PROJECT_ROOT / "data/manifests/final_split_5000_v1.jsonl"
V1_HASH = "97c66b7755eef65b8ad4b5b9865c68c270de786f63e475b4b927204ecff7e896"
PILOT_HASH = "10ef9afedc3c2e24eacf6d0d30956f4a28f05c5bddef2b295a496f79976b7b72"
REVISION = "1ff16df5f391884d5ea36627298acb2e68b45be2"
QUOTAS = {"train": 1200, "validation": 150}
OUTPUT = INTERIM / "mms_tts_train_validation_001"
MANIFEST_NAME = "manifest.jsonl"
PROGRESS_NAME = "progress.jsonl"
VOICE = "single built-in voice"


def pinned_rows(path, expected_hash):
    data = path.read_bytes()
    if hash_bytes(data).hexdigest() != expected_hash:
        raise ValueError(f"Unexpected SHA-256: {path.name}")
    return [json.loads(line) for line in data.decode("utf-8").split("\n") if line]


def load_assignment():
    rows = pinned_rows(ASSIGNMENT, ASSIGNMENT_HASH)
    ids = {row["sentence_id"] for row in rows}
    if (len(ids) != len(rows) or Counter(row["split"] for row in rows) != QUOTAS
            or any(not re.fullmatch(r"[0-9a-f]{64}", key) for key in ids)):
        raise ValueError("Unexpected assignment IDs or quotas.")
    source = {row["sentence_id"]: row for row in pinned_rows(V1, V1_HASH)}
    fields = ("sentence", "normalized_text", "split", "real_audio_path", "speaker_id")
    work = []
    for index, row in enumerate(rows):
        key = row["sentence_id"]
        anchor = source[key]
        if (any(row[field] != anchor[field] for field in fields)
                or row["generator"] != "MMS-TTS" or not row["sentence"].strip()
                or row["word_count"] != len(row["normalized_text"].split())):
            raise ValueError(f"Assignment identity differs from v1: {key}")
        candidate = next((item for item in anchor["reusable_wav_candidates"]
                          if item["source"] == "MMS-TTS"), None)
        work.append((row, 1234 + index, candidate))
    return work


def synthesis_settings():
    settings, pilot_hash = pilot_settings("mms-tts")
    pilot = read_json(PILOT / "config.json")
    if (pilot_hash != PILOT_HASH or settings["model_id"] != "facebook/mms-tts-sqi"
            or settings["revision"] != REVISION or pilot["checkpoint_config"]["num_speakers"] != 1
            or not pilot["local_files_only"] or not pilot["use_safetensors"]
            or pilot["trust_remote_code"] or pilot["model_training"]
            or settings["synthesis_parameters"] != {
                "speaking_rate": 1.0, "noise_scale": 0.667, "noise_scale_duration": 0.8,
            }):
        raise ValueError("Unexpected pilot model or synthesis settings.")
    return settings


def historical_sources():
    anchors = {row["normalized_text"]: row for row in pinned_rows(MANIFEST, MANIFEST_HASH)}
    with (PILOT / "results.csv").open(encoding="utf-8-sig", newline="") as stream:
        results = {row["candidate_id"]: row for row in csv.DictReader(stream)}
    probe = {row["text_id"]: (index, row) for index, row in enumerate(targets())}
    remaining = [row for row in baseline_rows()
                 if not row["pilot_text_id"] and row["text_id"] not in probe]
    baseline_seeds = {row["text_id"]: 1237 + index for index, row in enumerate(remaining)}
    return anchors, results, probe, baseline_seeds


def historical_wav(row, candidate, settings, sources):
    anchors, results, probe, baseline_seeds = sources
    anchor = anchors[row["normalized_text"]]
    if any(anchor[key] != row[key] for key in ("sentence_id", "split", "sentence")):
        raise ValueError("Historical Common Voice ID, split or original text differs.")
    text_id = anchor["text_id"]
    if anchor["pilot_text_id"]:
        result = results[anchor["pilot_text_id"]]
        wav = PILOT / result["audio_path"]
        metadata = read_json(wav.with_name("metadata.json"))
        seed = read_json(PILOT / "config.json")["candidate_seeds"][anchor["pilot_text_id"]]
        entry = verified_pilot(anchor, result, settings)
        if (metadata["seed"] != seed or int(result["seed"]) != seed
                or metadata["num_samples"] != entry["frames"]
                or metadata["duration_seconds"] != entry["audio_seconds"]
                or not metadata["use_safetensors"] or metadata["trust_remote_code"]
                or metadata["checkpoint_config"]["num_speakers"] != 1):
            raise ValueError("Pilot audio metadata differs from the verified settings or WAV.")
        origin = "pilot"
    else:
        wav = BASELINE_WAV / f"{text_id}.wav"
        if text_id in probe:
            index, target = probe[text_id]
            seed = 1234 + index
            identity = output_identity(anchor, seed, settings, PILOT_HASH)
            identity["category"] = target["category"]
            origin = "baseline_probe"
        else:
            seed = baseline_seeds[text_id]
            identity = output_identity(anchor, seed, settings, PILOT_HASH)
            origin = "baseline"
        metrics = existing_wav(wav, identity)
        if metrics is None:
            raise FileNotFoundError(wav)
        entry = make_entry(anchor, wav, metrics, origin)
    if entry["path"] != candidate["path"] or entry["sha256"] != candidate["sha256"]:
        raise ValueError("Verified historical WAV differs from the v1 candidate.")
    return {"status": "reused", "origin": origin, "seed": seed, "path": entry["path"],
            **{key: entry[key] for key in ("sha256", "frames", "audio_seconds")}}


def assigned_identity(row, seed, settings):
    return {
        "text_id": row["sentence_id"], "sentence_id": row["sentence_id"],
        "text": row["sentence"], "split": row["split"], "word_count": row["word_count"],
        "model": "mms-tts", "voice": VOICE, "manifest_sha256": ASSIGNMENT_HASH,
        "pilot_config_sha256": PILOT_HASH, "configuration": settings,
        "sample_rate_hz": 16000, "channels": 1, "format": "WAV/FLOAT", "seed": seed,
    }


def verified_output(wav, identity):
    metrics = existing_wav(wav, identity, recover=True)
    if metrics is None:
        return None
    return {"status": "generated", "origin": "batch",
            "path": wav.relative_to(PROJECT_ROOT).as_posix(), **metrics}


def json_line(row):
    return json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"


def run(args, log):
    work = load_assignment()
    settings = synthesis_settings()
    sources = historical_sources()
    if args.id:
        work = [item for item in work if item[0]["sentence_id"] == args.id]
        if len(work) != 1 or work[0][2] is not None:
            raise ValueError("The probe requires one assigned ID without a historical candidate.")
    records = []
    generator = None
    counts = Counter()
    new = 0
    log("start", mode="verify" if args.verify else "generate", target=len(work), probe_id=args.id)
    with TemporaryDirectory(prefix="mms_work_", dir=OUTPUT) as cache:
        for row, seed, candidate in work:
            key = row["sentence_id"]
            identity = assigned_identity(row, seed, settings)
            wav = OUTPUT / "wav" / f"{key}.wav"
            action = "skipped_verified"
            try:
                result = verified_output(wav, identity)
                if result is None and candidate:
                    try:
                        result = historical_wav(row, candidate, settings, sources)
                        action = "reused"
                    except (KeyError, OSError, ValueError, RuntimeError) as error:
                        log("candidate_rejected", sentence_id=key, split=row["split"], reason=str(error))
                if result is None:
                    if args.verify:
                        raise FileNotFoundError("No verified WAV for assigned ID.")
                    if generator is None:
                        generator = load_mms(settings)
                    rate, audio, elapsed = generator(identity, cache)
                    if rate != 16000:
                        raise ValueError("Unexpected synthesis sample rate.")
                    write_verified_wav(wav, audio, elapsed, identity)
                    result = verified_output(wav, identity)
                    action = "generated"
                    new += 1
            except (KeyError, OSError, ValueError, RuntimeError) as error:
                result = {"status": "failed", "path": None, "sha256": None,
                          "frames": None, "audio_seconds": None, "error": str(error)}
                action = "failed"
            record = {**identity, **result}
            records.append(record)
            counts[record["status"]] += 1
            log(action, **record, processed=len(records))

    # The single-ID probe has its own progress entries and never replaces the full manifest.
    if not args.id:
        target = OUTPUT / MANIFEST_NAME
        payload = "".join(map(json_line, records)).encode("utf-8")
        if args.verify:
            actual = set((OUTPUT / "wav").glob("*.wav"))
            expected = {PROJECT_ROOT / row["path"] for row in records if row["status"] == "generated"}
            if target.read_bytes() != payload or actual != expected or len({
                row["path"] for row in records if row["status"] != "failed"
            }) != len(records):
                log("audit_mismatch", reason="Saved manifest or WAV inventory differs from the verified records.")
                return False
        else:
            temporary = target.with_suffix(".jsonl.tmp")
            temporary.write_bytes(payload)
            temporary.replace(target)
    log("complete" if not counts["failed"] else "incomplete", counts=dict(counts),
        newly_generated=new, verified_by_split=dict(Counter(
            record["split"] for record in records if record["status"] != "failed")))
    return not counts["failed"]


def main():
    import msvcrt

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--id", help="Run or verify one new assigned ID for the probe.")
    parser.add_argument("--verify", action="store_true", help="Verify existing audio without inference.")
    args = parser.parse_args()
    if Path(sys.executable).resolve() != PYTHON["mms-tts"].resolve():
        raise RuntimeError("Use the project .venv313 interpreter.")
    paths = [OUTPUT / name for name in (MANIFEST_NAME, PROGRESS_NAME, "wav/probe.wav")]
    for path in paths:
        subprocess.run(["git", "check-ignore", "--quiet", "--", str(path)],
                       cwd=PROJECT_ROOT, check=True)
    (OUTPUT / "wav").mkdir(parents=True, exist_ok=True)
    with (OUTPUT / ".lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        with (OUTPUT / PROGRESS_NAME).open("a", encoding="utf-8", newline="\n") as stream:
            def log(event, **details):
                stream.write(json_line({"utc": datetime.now(timezone.utc).isoformat(),
                                        "event": event, **details}))
                stream.flush()
                if event in {"start", "complete", "incomplete", "failed"}:
                    print(event, details, flush=True)

            if not run(args, log):
                raise SystemExit(1)


if __name__ == "__main__":
    main()
