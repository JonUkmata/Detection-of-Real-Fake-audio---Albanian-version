"""Complete the local CosyVoice3 part of the fixed baseline and audit every WAV."""

import csv
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from scripts.run_baseline_mms_tts import (
    NEW_COUNTS, baseline_rows, existing_wav, make_entry, write_json, write_verified_wav,
)
from scripts.run_baseline_tts_probe import (
    COSY, COSY_RUNNER, MANIFEST_HASH, OUTPUT, PROJECT_ROOT, PYTHON,
    inspect_wav, load_cosy, pilot_settings, read_json, sha256, targets,
)


RATE = 24000
WAV_DIR = OUTPUT / "cosyvoice3"
LOG = OUTPUT / "cosyvoice3_progress.jsonl"
REPORT = OUTPUT / "cosyvoice3_baseline_report.json"
FEMALE_QUOTAS = {"train": 175, "validation": 38, "test": 37}
EXPECTED_DEFAULTS = {"speed": 1.0, "temperature": 0.8, "top_p": 0.8, "top_k": 25, "seed": 1986}


def identity_for(target, settings, pilot_hash):
    return {
        **target, "model": "cosyvoice3", "manifest_sha256": MANIFEST_HASH,
        "pilot_config_sha256": pilot_hash, "configuration": settings,
        "sample_rate_hz": RATE, "channels": 1, "format": "WAV/FLOAT",
        "seed": settings["defaults"]["seed"],
    }


def inventory(rows, settings, pilot_hash, *, recover=False):
    pilot_path = COSY_RUNNER.with_name("result.json")
    pilot = read_json(pilot_path)
    if sha256(pilot_path) != pilot_hash or pilot["status"] != "complete":
        raise ValueError("The CosyVoice3 pilot report changed or is incomplete.")
    assignment = COSY / "voice_assignment.csv"
    if sha256(assignment) != pilot["protected_sha256"][assignment.relative_to(PROJECT_ROOT).as_posix()]:
        raise ValueError("The pilot voice assignment changed.")
    with assignment.open(encoding="utf-8-sig", newline="") as stream:
        voices = {row["text_id"]: row["voice"] for row in csv.DictReader(stream)}
    source = {item["text_id"]: item for item in pilot["samples"]}
    probe = {row["text_id"]: row for row in targets()}
    recorded_probe_files = read_json(OUTPUT / "verification.json")["files_before_and_after_rerun"]
    reused, remaining = {}, []
    for row in rows:
        text_id = row["text_id"]
        if key := row["pilot_text_id"]:
            item = source[key]
            voice = voices[key]
            wav = pilot_path.parent / f"{key}.wav"
            metrics = inspect_wav(wav, RATE)
            if (row["split"] != "train" or item["status"] != "verified"
                    or item["path"] != wav.name or item["text"] != row["sentence"]
                    or item["seed"] != EXPECTED_DEFAULTS["seed"] or item["voice"] != voice
                    or item["sha256"] != metrics["sha256"] or item["frames"] != metrics["frames"]
                    or item["duration_s"] != metrics["audio_seconds"]):
                raise ValueError(f"Pilot WAV provenance differs for {text_id} ({key}).")
            reused[text_id] = {**make_entry(row, wav, metrics, "pilot"), "voice": voice}
        elif text_id in probe:
            wav = WAV_DIR / f"{text_id}.wav"
            voice = probe[text_id]["voice"]
            metrics = existing_wav(wav, identity_for(probe[text_id], settings, pilot_hash),
                                   rate=RATE, recover=recover)
            if metrics is None:
                raise FileNotFoundError(f"Probe WAV missing for {text_id}.")
            for path in (wav, wav.with_suffix(".json")):
                expected = recorded_probe_files[path.relative_to(PROJECT_ROOT).as_posix()]
                if expected["sha256"] != sha256(path):
                    raise ValueError(f"Probe evidence has changed for {text_id}.")
            reused[text_id] = {**make_entry(row, wav, metrics, "probe"), "voice": voice}
        else:
            remaining.append(row)
    if (Counter(item["origin"] for item in reused.values()) != {"pilot": 20, "probe": 3}
            or Counter(row["split"] for row in remaining) != NEW_COUNTS):
        raise ValueError("Unexpected baseline reuse or generation counts.")
    return reused, remaining


def assign_voices(reused, remaining):
    """Fill fixed per-split voice quotas without changing any reused voice."""
    quota = {split: {"Female": females, "Male": NEW_COUNTS[split] - females}
             for split, females in FEMALE_QUOTAS.items()}
    quota["train"]["Male"] += len(reused)
    for item in reused.values():
        quota[item["split"]][item["voice"]] -= 1
    assignment = {}
    for row in remaining:
        balances = quota[row["split"]]
        voice = max(balances, key=balances.get)
        if balances[voice] <= 0:
            raise ValueError(f"No available voice quota for {row['text_id']}.")
        balances[voice] -= 1
        assignment[row["text_id"]] = voice
    if any(value for balances in quota.values() for value in balances.values()):
        raise ValueError("CosyVoice3 voice quotas were not filled.")
    return assignment


def run(history, log):
    started = perf_counter()
    rows = baseline_rows()
    settings, pilot_hash = pilot_settings("cosyvoice3")
    if settings["defaults"] != EXPECTED_DEFAULTS or (settings["device"], settings["dtype"]) != ("cpu", "float32"):
        raise ValueError("CosyVoice3 settings differ from the verified probe.")
    reused, remaining = inventory(rows, settings, pilot_hash, recover=True)
    voices = assign_voices(reused, remaining)
    work = [
        (row, WAV_DIR / f"{row['text_id']}.wav", identity_for({
            "text_id": row["text_id"], "split": row["split"], "text": row["sentence"],
            "word_count": len(row["normalized_text"].split()), "voice": voices[row["text_id"]],
        }, settings, pilot_hash))
        for row in remaining
    ]
    prior_first = next((record["utc"] for record in history if record["event"] == "start"), None)
    first_start = datetime.fromisoformat(prior_first) if prior_first else datetime.now(timezone.utc)
    prior_attempts = Counter(record["text_id"] for record in history if record["event"] == "generating")
    verified = {}
    failed = {}
    attempts = prior_attempts.copy()
    current_id = None

    def event(kind, **details):
        log(kind, new_verified=len(verified), total_verified=len(reused) + len(verified),
            failed=len(failed), elapsed_seconds=(datetime.now(timezone.utc) - first_start).total_seconds(),
            session_elapsed_seconds=perf_counter() - started, **details)

    try:
        for row, wav, identity in work:
            current_id = row["text_id"]
            if (metrics := existing_wav(wav, identity, recover=True, rate=RATE)) is not None:
                verified[current_id] = {**make_entry(row, wav, metrics, "generated"), "voice": identity["voice"]}
        if len({item["path"] for item in reused.values()}) != len(reused):
            raise ValueError("Reused paths are not unique.")
        event("start", reused=23, pending=477 - len(verified), new_target=477, total_target=500)
        generator = None
        with TemporaryDirectory(prefix="baseline_cosyvoice3_") as cache:
            for row, wav, identity in work:
                current_id = row["text_id"]
                if current_id in verified:
                    continue
                if generator is None:
                    event("loading_model", text_id=current_id)
                    generator = load_cosy(settings, cache)
                for _ in range(2):
                    attempts[current_id] += 1
                    event("generating", text_id=current_id, split=row["split"], voice=identity["voice"],
                          attempt=attempts[current_id])
                    try:
                        rate, audio, seconds = generator(identity, cache)
                    except (ValueError, RuntimeError) as error:
                        failed[current_id] = str(error)
                        event("attempt_failed", text_id=current_id, error=str(error),
                              attempt=attempts[current_id])
                        continue
                    if rate != RATE:
                        raise ValueError(f"Unexpected sample rate for {current_id}.")
                    write_verified_wav(wav, audio, seconds, identity, rate=RATE)
                    metrics = existing_wav(wav, identity, rate=RATE)
                    verified[current_id] = {**make_entry(row, wav, metrics, "generated"), "voice": identity["voice"]}
                    failed.pop(current_id, None)
                    event("verified", text_id=current_id, split=row["split"], sha256=metrics["sha256"],
                          generation_seconds=seconds, attempt=attempts[current_id])
                    break

        current_id = None
        event("auditing")
        checked_reuse, _ = inventory(baseline_rows(), settings, pilot_hash)
        if checked_reuse != reused:
            raise ValueError("Reused WAVs changed during the batch.")
        checked = {}
        for row, wav, identity in work:
            current_id = row["text_id"]
            if (metrics := existing_wav(wav, identity, rate=RATE)) is not None:
                checked[current_id] = {**make_entry(row, wav, metrics, "generated"), "voice": identity["voice"]}
        current_id = None
        if checked != verified:
            raise ValueError("CosyVoice3 final audit disagrees with generation records.")
        index = {**checked_reuse, **checked}
        if set(WAV_DIR.glob("*.wav")) != {PROJECT_ROOT / item["path"] for item in index.values()
                                           if item["origin"] != "pilot"}:
            raise ValueError("CosyVoice3 batch contains unexpected WAV files.")
        missing = [row["text_id"] for row in rows if row["text_id"] not in index]
        status = "incomplete" if missing or failed else "complete"
        retries = {key: count - 1 for key, count in attempts.items() if count > 1}
        voice_counts = defaultdict(Counter)
        for item in index.values():
            voice_counts[item["split"]][item["voice"]] += 1
        write_json(REPORT, {
            "status": status, "manifest_sha256": MANIFEST_HASH, "configuration": settings,
            "pilot_config_sha256": pilot_hash, "reused_pilot": 20, "reused_probe": 3,
            "new_verified": len(checked), "total_verified": len(index),
            "new_by_split": dict(Counter(item["split"] for item in checked.values())),
            "total_by_split": dict(Counter(item["split"] for item in index.values())),
            "voices_by_split": voice_counts, "missing_ids": missing, "failed_ids": failed,
            "retries_by_id": retries, "restarts": sum(record["event"] == "start" for record in history),
            "elapsed_seconds": (datetime.now(timezone.utc) - first_start).total_seconds(),
            "samples": [index[row["text_id"]] for row in rows if row["text_id"] in index],
        })
        event(status, missing_ids=missing, failed_ids=failed, retries_by_id=retries)
        return status == "complete"
    except BaseException as error:
        event("stopped", text_id=current_id, error=str(error), error_type=type(error).__name__)
        raise


def main():
    import msvcrt

    if Path(sys.executable).resolve() != PYTHON["cosyvoice3"].resolve():
        raise RuntimeError("Use the local CosyVoice3 pilot interpreter.")
    with (OUTPUT / ".lock").open("r+b") as lock:
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        history = []
        if LOG.exists():
            history = [json.loads(line) for line in LOG.read_text(encoding="utf-8").splitlines()]
        with LOG.open("a", encoding="utf-8") as stream:
            def log(kind, **details):
                line = json.dumps({"event": kind, "utc": datetime.now(timezone.utc).isoformat(),
                                   **details}, ensure_ascii=True, allow_nan=False)
                stream.write(line + "\n")
                stream.flush()
                os.fsync(stream.fileno())
                print(line, flush=True)

            if not run(history, log):
                raise SystemExit(1)


if __name__ == "__main__":
    main()
