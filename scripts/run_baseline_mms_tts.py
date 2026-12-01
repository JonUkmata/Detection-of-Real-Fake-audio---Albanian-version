"""Complete and audit the fixed MMS-TTS baseline without repeating verified synthesis."""

import csv
from collections import Counter
from datetime import datetime, timezone
import importlib.metadata
import json
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from scripts.run_baseline_tts_probe import (
    INTERIM, MANIFEST, MANIFEST_HASH, OUTPUT, PROJECT_ROOT, PYTHON,
    inspect_wav, load_mms, pilot_settings, read_json, sha256, targets,
)


PILOT = INTERIM / "mms_tts_pilot_batch_001"
WAV_DIR = OUTPUT / "mms-tts"
SPLIT_COUNTS = {"train": 350, "validation": 75, "test": 75}
NEW_COUNTS = {"train": 327, "validation": 75, "test": 75}


def baseline_rows() -> list[dict]:
    if sha256(MANIFEST) != MANIFEST_HASH:
        raise ValueError("Baseline manifest SHA-256 changed.")
    with MANIFEST.open(encoding="utf-8") as stream:
        rows = [row for row in map(json.loads, stream) if row["baseline"] is True]
    if (len({row["text_id"] for row in rows}) != 500
            or len({row["normalized_text"] for row in rows}) != 500
            or Counter(row["split"] for row in rows) != SPLIT_COUNTS):
        raise ValueError("Unexpected baseline membership or counts.")
    return rows


def make_entry(row, wav, metrics, origin):
    return {
        "text_id": row["text_id"], "split": row["split"], "origin": origin,
        "path": wav.relative_to(PROJECT_ROOT).as_posix(), **metrics,
    }


def verified_pilot(row, source, settings):
    wav = PILOT / source["audio_path"]
    metadata = read_json(wav.with_name("metadata.json"))
    metrics = inspect_wav(wav, 16000)
    if (row["split"] != "train" or metadata["candidate_id"] != row["pilot_text_id"]
            or metadata["original_text"] != row["sentence"]
            or source["generation_status"] != "success"
            or metadata["generation_status"] != "success"
            or any(metadata[key] != value for key, value in settings.items())
            or metrics["sha256"] != source["wav_sha256"]
            or metrics["sha256"] != metadata["wav_sha256"]):
        raise ValueError(f"Pilot provenance mismatch: {row['text_id']}")
    return make_entry(row, wav, metrics, "pilot")


def output_identity(row, seed, settings, pilot_hash):
    return {
        "text_id": row["text_id"], "text": row["sentence"], "split": row["split"],
        "word_count": len(row["normalized_text"].split()), "model": "mms-tts",
        "manifest_sha256": MANIFEST_HASH, "pilot_config_sha256": pilot_hash,
        "configuration": settings, "sample_rate_hz": 16000, "channels": 1,
        "format": "WAV/FLOAT", "seed": seed,
    }


def existing_wav(wav, identity, *, recover=False, rate=16000):
    journal, pending = wav.with_suffix(".json"), wav.with_suffix(".pending")
    if not journal.exists():
        if wav.exists() or pending.exists() or wav.with_suffix(".json.tmp").exists():
            raise FileExistsError(f"Unjournaled output for {wav.stem}")
        return None
    if wav.exists() and pending.exists():
        raise FileExistsError(f"Both final and pending outputs exist for {wav.stem}")
    record = read_json(journal)
    if (any(record.get(key) != value for key, value in identity.items())
            or record.get("path") != wav.relative_to(PROJECT_ROOT).as_posix()
            or not math.isfinite(record["generation_seconds"])
            or record["generation_seconds"] < 0):
        raise ValueError(f"Unexpected generation record for {wav.stem}")
    path = pending if recover and not wav.exists() else wav
    metrics = inspect_wav(path, rate)
    if any(record.get(key) != value for key, value in metrics.items()):
        raise ValueError(f"SHA-256 or WAV metadata mismatch for {wav.stem}")
    if path == pending:
        pending.rename(wav)
    return metrics


def write_verified_wav(wav, audio, elapsed, identity, *, rate=16000):
    import numpy as np
    import soundfile as sf

    if audio.ndim != 1 or audio.dtype != np.float32:
        raise ValueError(f"Unexpected float32 mono synthesis output for {wav.stem}")
    pending = wav.with_suffix(".pending")
    journal = wav.with_suffix(".json")
    sf.write(pending, audio, rate, format="WAV", subtype="FLOAT")
    metrics = inspect_wav(pending, rate, expected=audio)
    with pending.open("r+b") as stream:
        os.fsync(stream.fileno())
    record = {
        **identity, **metrics, "generation_seconds": elapsed,
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "path": wav.relative_to(PROJECT_ROOT).as_posix(),
        "runtime": {name: importlib.metadata.version(name)
                    for name in ("torch", "transformers", "soundfile")},
    }
    write_json(journal, record)
    pending.rename(wav)


def write_json(path, payload):
    temporary = path.with_suffix(".json.tmp")
    with temporary.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def inventory(rows, settings, pilot_hash):
    with (PILOT / "results.csv").open(encoding="utf-8-sig", newline="") as stream:
        pilot = {row["candidate_id"]: row for row in csv.DictReader(stream)}
    probe_seeds = {row["text_id"]: 1234 + i for i, row in enumerate(targets())}
    reuse = {}
    remaining = []
    for row in rows:
        text_id = row["text_id"]
        if row["pilot_text_id"]:
            reuse[text_id] = verified_pilot(row, pilot[row["pilot_text_id"]], settings)
        elif text_id in probe_seeds:
            wav = WAV_DIR / f"{text_id}.wav"
            metrics = existing_wav(wav, output_identity(row, probe_seeds[text_id], settings, pilot_hash))
            if metrics is None:
                raise FileNotFoundError(f"Approved probe WAV is missing: {wav}")
            reuse[text_id] = make_entry(row, wav, metrics, "probe")
        else:
            remaining.append(row)
    if (Counter(item["origin"] for item in reuse.values()) != {"pilot": 20, "probe": 3}
            or Counter(row["split"] for row in remaining) != NEW_COUNTS):
        raise ValueError("Unexpected reuse inventory or generation scope.")
    return reuse, remaining


def run(log):
    started = perf_counter()
    rows = baseline_rows()
    settings, pilot_hash = pilot_settings("mms-tts")
    reuse, remaining = inventory(rows, settings, pilot_hash)
    verified = {}
    failed = {}
    work = [
        (row, WAV_DIR / f"{row['text_id']}.wav", output_identity(row, 1237 + i, settings, pilot_hash))
        for i, row in enumerate(remaining)
    ]

    def event(kind, **details):
        log(kind, new_verified=len(verified), total_verified=len(reuse) + len(verified),
            failed=len(failed), elapsed_seconds=perf_counter() - started, **details)

    for row, wav, identity in work:
        metrics = existing_wav(wav, identity, recover=True)
        if metrics is not None:
            verified[row["text_id"]] = make_entry(row, wav, metrics, "generated")
    event("start", reused=23, new_target=477, total_target=500)
    try:
        generator = None
        with TemporaryDirectory(prefix="baseline_mms_") as cache:
            for row, wav, identity in work:
                text_id = row["text_id"]
                if text_id in verified:
                    continue
                if generator is None:
                    generator = load_mms(settings)
                try:
                    rate, audio, elapsed = generator(identity, cache)
                except (ValueError, RuntimeError) as error:
                    failed[text_id] = str(error)
                    event("failed", text_id=text_id, split=row["split"], error=str(error))
                    continue
                if rate != 16000:
                    raise ValueError(f"Unexpected sample rate for {text_id}")
                write_verified_wav(wav, audio, elapsed, identity)
                metrics = existing_wav(wav, identity)
                verified[text_id] = make_entry(row, wav, metrics, "generated")
                event("verified", text_id=text_id, split=row["split"], sha256=metrics["sha256"])

        checked_reuse, _ = inventory(baseline_rows(), settings, pilot_hash)
        if checked_reuse != reuse:
            raise ValueError("An input WAV changed during generation.")
        audited = {}
        for row, wav, identity in work:
            metrics = existing_wav(wav, identity)
            if metrics is not None:
                audited[row["text_id"]] = make_entry(row, wav, metrics, "generated")
        if audited != verified:
            raise ValueError("Final audit disagrees with generation records.")
        index = {**checked_reuse, **audited}
        actual_files = set(WAV_DIR.glob("*.wav"))
        expected_files = {PROJECT_ROOT / item["path"] for item in index.values()
                          if item["origin"] != "pilot"}
        if actual_files != expected_files:
            raise ValueError("MMS-TTS batch contains WAVs outside its verified index.")
        missing = [row["text_id"] for row in rows if row["text_id"] not in index]
        status = "incomplete" if missing or failed else "complete"
        ordered_index = [index[row["text_id"]] for row in rows if row["text_id"] in index]
        write_json(OUTPUT / "mms_tts_baseline_report.json", {
            "status": status, "manifest_sha256": MANIFEST_HASH, "configuration": settings,
            "pilot_config_sha256": pilot_hash, "reused_pilot": 20, "reused_probe": 3,
            "new_verified": len(audited), "total_verified": len(index),
            "new_by_split": dict(Counter(item["split"] for item in audited.values())),
            "total_by_split": dict(Counter(item["split"] for item in index.values())),
            "missing_ids": missing, "failed_ids": failed,
            "elapsed_seconds": perf_counter() - started, "samples": ordered_index,
        })
        event(status, missing_ids=missing, failed_ids=failed)
        return not missing and not failed
    except BaseException as error:
        event("stopped", error=str(error))
        raise


def main():
    import msvcrt

    if Path(sys.executable).resolve() != PYTHON["mms-tts"].resolve():
        raise RuntimeError("Use the project .venv313 interpreter.")
    with (OUTPUT / ".lock").open("r+b") as lock:
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        with (OUTPUT / "mms_tts_progress.jsonl").open("a", encoding="utf-8") as stream:
            def log(kind, **details):
                line = json.dumps({"event": kind, "utc": datetime.now(timezone.utc).isoformat(),
                                   **details}, ensure_ascii=True, allow_nan=False)
                stream.write(line + "\n")
                stream.flush()
                print(line, flush=True)

            if not run(log):
                raise SystemExit(1)


if __name__ == "__main__":
    main()
