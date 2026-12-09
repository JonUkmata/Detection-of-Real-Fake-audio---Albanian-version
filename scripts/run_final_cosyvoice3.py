"""Generate and verify the fixed CosyVoice3 train/validation allocation."""

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from scripts.run_baseline_cosyvoice3 import EXPECTED_DEFAULTS, RATE
from scripts.run_baseline_mms_tts import existing_wav, write_json, write_verified_wav
from scripts.run_baseline_tts_probe import (
    COSY, COSY_RUNNER, INTERIM, MANIFEST, MANIFEST_HASH, OUTPUT, PROJECT_ROOT, PYTHON,
    inspect_wav, load_cosy, pilot_settings, read_json, sha256,
)


SOURCE = INTERIM / "generator_assignment_v1/cosyvoice3_train_validation.jsonl"
SOURCE_HASH = "38b8377ec638a93e3b4e2019385295e4e1bba238735b9927d1537b5426a41654"
FINAL = PROJECT_ROOT / "data/manifests/final_split_5000_v1.jsonl"
FINAL_HASH = "97c66b7755eef65b8ad4b5b9865c68c270de786f63e475b4b927204ecff7e896"
BASELINE_REPORT = OUTPUT / "cosyvoice3_baseline_report.json"
BASELINE_HASH = "398a09dfa7f47451ec2a345e88521bc8811a6ebdf1141fc748403ab77d3bdf82"
PILOT_HASH = "1a625be5eecb8f19770d79c8894bd404c26326ae196e50c074352e1c19c0dcfc"
RUNNER_HASH = "1243ed80034de159d9a16f48e76edfd38f346444f2e2e02eb432d262f2ff308d"
DEST = INTERIM / "cosyvoice3_train_validation_001"
WAV = DEST / "wav"
LOG = DEST / "progress.jsonl"
QUOTAS = {"train": 1200, "validation": 150}
VOICES = ("Female", "Male")
VOICE_SEED = 42
REFERENCES = {
    "Female": ("ref_female.wav", "1bc895cefb31cd7bf5e9ecfef0a47cacc8e00a33432af1e32226676903acd855"),
    "Male": ("ref_male.wav", "2d3885bbd5cd0e9dbd2cee43b2f33593f1a09c54b812ebae1b83620e2cc04125"),
}


def relative(path):
    return path.relative_to(PROJECT_ROOT).as_posix()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def pinned(path, digest):
    require(sha256(path) == digest, f"SHA-256 mismatch: {relative(path)}")
    return path


def jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def load_rows():
    rows = jsonl(pinned(SOURCE, SOURCE_HASH))
    final = {row["sentence_id"]: row for row in jsonl(pinned(FINAL, FINAL_HASH))}
    require(Counter(row["split"] for row in rows) == QUOTAS
            and len({row["sentence_id"] for row in rows}) == len(rows) == 1350
            and len({row["normalized_text"] for row in rows}) == len(rows),
            "Unexpected allocation ID or split counts.")
    for row in rows:
        key = row["sentence_id"]
        require(re.fullmatch(r"[0-9a-f]{64}", key)
                and row["generator"] == "CosyVoice3" and 0 < len(row["sentence"].strip()) <= 800
                and row["word_count"] == len(row["normalized_text"].split()) > 0
                and all(row[field] == final[key][field] for field in
                        ("sentence", "normalized_text", "split", "real_audio_path", "speaker_id")),
                f"Allocation differs from v1: {key}")
    return rows, final


def configuration():
    settings, pilot_hash = pilot_settings("cosyvoice3")
    require(pilot_hash == PILOT_HASH and settings["defaults"] == EXPECTED_DEFAULTS
            and (settings["device"], settings["dtype"]) == ("cpu", "float32"),
            "CosyVoice3 pilot configuration differs.")
    pilot = read_json(pinned(COSY_RUNNER.with_name("result.json"), PILOT_HASH))
    pinned(COSY_RUNNER, RUNNER_HASH)
    smoke = COSY / "local_cpu_smoke"
    smoke_runner = smoke / "run_cpu_smoke.py"
    pinned(smoke_runner, pilot["protected_sha256"][relative(smoke_runner)])
    space = smoke / "space"
    pinned(space / "app.py", "c3b095265844283491531f6ebcad4de289e273a0c67471bab0efceaa3f5b06ee")
    voices = {}
    for voice, (name, digest) in REFERENCES.items():
        path = pinned(space / "assets" / name, digest)
        voices[voice] = {"mode": "built-in", "reference_wav": relative(path), "sha256": digest}
    files = [space / "app.py", *space.joinpath("cv3_standalone").rglob("*.py"),
             *smoke.joinpath("acoustic").glob("*"), *smoke.joinpath("llm_float32").glob("*")]
    return {
        **settings, "pilot_report_sha256": pilot_hash, "pilot_runner_sha256": RUNNER_HASH,
        "format": "WAV/FLOAT", "sample_rate_hz": RATE, "channels": 1,
        "torch_threads": min(4, os.cpu_count() or 1), "torch_interop_threads": 1,
        "voices": voices, "python": sys.version.split()[0],
        "runtime": {name: importlib.metadata.version(name) for name in
                    ("torch", "transformers", "soundfile", "onnxruntime", "numpy")},
        "local_asset_sha256": {relative(path): sha256(path) for path in sorted(files) if path.is_file()},
    }


def reusable(rows, final, config):
    """Link historical output to the exact v1 Common Voice ID through its anchor."""
    anchors = {row["sentence_id"]: row for row in jsonl(pinned(MANIFEST, MANIFEST_HASH))}
    baseline = read_json(pinned(BASELINE_REPORT, BASELINE_HASH))
    pilot = read_json(COSY_RUNNER.with_name("result.json"))
    settings = {key: config[key] for key in ("device", "dtype", "revisions", "defaults")}
    require(baseline["status"] == pilot["status"] == "complete"
            and baseline["configuration"] == settings
            and baseline["pilot_config_sha256"] == PILOT_HASH
            and baseline["manifest_sha256"] == MANIFEST_HASH,
            "Historical reports do not match the pinned configuration.")
    assignment = pinned(COSY / "voice_assignment.csv",
                        pilot["protected_sha256"][relative(COSY / "voice_assignment.csv")])
    with assignment.open(encoding="utf-8-sig", newline="") as stream:
        pilot_voices = {row["text_id"]: row["voice"] for row in csv.DictReader(stream)}
    pilot_samples = {item["text_id"]: item for item in pilot["samples"]}
    baseline_samples = {item["text_id"]: item for item in baseline["samples"]}
    reused, rejected = {}, {}
    for row in rows:
        key = row["sentence_id"]
        options = [item for item in final[key]["reusable_wav_candidates"] if item["source"] == "CosyVoice3"]
        if not options:
            continue
        try:
            option, = options
            anchor = anchors[key]
            require(all(anchor[field] == row[field] for field in ("sentence", "real_audio_path"))
                    and anchor["split"] != "test", "Historical ID, text or source split differs.")
            path = PROJECT_ROOT / option["path"]
            if path.parent == COSY_RUNNER.parent:
                prior = pilot_samples[anchor["pilot_text_id"]]
                voice = prior["voice"]
                require(prior["status"] == "verified" and prior["path"] == path.name
                        and prior["text"] == row["sentence"] and prior["voice"] == pilot_voices[prior["text_id"]]
                        and prior["seed"] == EXPECTED_DEFAULTS["seed"], "Pilot provenance mismatch.")
                origin = "pilot"
            else:
                prior = baseline_samples[anchor["text_id"]]
                voice = prior["voice"]
                require(prior["path"] == option["path"] and prior["split"] == anchor["split"]
                        and prior["origin"] in ("generated", "probe"), "Baseline provenance mismatch.")
                sidecar = read_json(path.with_suffix(".json"))
                require(all(sidecar[field] == prior[field] for field in
                            ("text_id", "voice", "sha256", "path", "split"))
                        and sidecar["text"] == row["sentence"] and sidecar["configuration"] == settings
                        and sidecar["pilot_config_sha256"] == PILOT_HASH
                        and sidecar["manifest_sha256"] == MANIFEST_HASH
                        and sidecar["seed"] == EXPECTED_DEFAULTS["seed"], "Baseline sidecar mismatch.")
                origin = "baseline"
            metrics = inspect_wav(path, RATE)
            require(voice in VOICES and option["sha256"] == prior["sha256"] == metrics["sha256"]
                    and prior["frames"] == metrics["frames"], "WAV SHA-256 or format mismatch.")
            reused[key] = {"path": relative(path), "source_split": anchor["split"], "origin": origin,
                           "historical_text_id": prior["text_id"], "voice": voice, **metrics}
        except (KeyError, ValueError, OSError, RuntimeError) as error:
            rejected[key] = str(error)
    require(len({item["path"] for item in reused.values()}) == len(reused), "Duplicate reuse path.")
    return reused, rejected


def rank(value):
    return hashlib.sha256(f"{VOICE_SEED}|{value}".encode("utf-8")).hexdigest()


def assign_voices(rows, reused):
    """Minimize squared voice imbalance across word counts, with fixed reuse voices."""
    assigned = {key: item["voice"] for key, item in reused.items()}
    for split, size in QUOTAS.items():
        groups = {}
        for row in rows:
            if row["split"] == split:
                groups.setdefault(row["word_count"], []).append(row["sentence_id"])
        total = {length: len(keys) for length, keys in groups.items()}
        female = {length: sum(assigned.get(key) == "Female" for key in keys)
                  for length, keys in groups.items()}
        free = {length: sorted((key for key in keys if key not in assigned),
                               key=lambda key: rank(f"{split}|{key}")) for length, keys in groups.items()}
        remaining = size // 2 - sum(female.values())
        require(0 <= remaining <= sum(map(len, free.values())), f"Reuse exceeds voice quota: {split}")
        for _ in range(remaining):
            length = min((length for length in groups if free[length]),
                         key=lambda length: (2 * female[length] - total[length], rank(f"{split}|{length}")))
            assigned[free[length].pop(0)] = "Female"
            female[length] += 1
        for keys in free.values():
            assigned.update(dict.fromkeys(keys, "Male"))
    require(Counter((row["split"], assigned[row["sentence_id"]]) for row in rows)
            == {(split, voice): size // 2 for split, size in QUOTAS.items() for voice in VOICES},
            "Voice quotas differ.")
    return assigned


def freeze(path, payload):
    if path.exists():
        require(read_json(path) == payload, f"Frozen data differs: {relative(path)}")
    else:
        write_json(path, payload)


def now():
    return datetime.now(timezone.utc).isoformat()


def record(event, **details):
    line = json.dumps({"event": event, "utc": now(), **details}, ensure_ascii=True, allow_nan=False)
    with LOG.open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    print(line, flush=True)


def run(phase):
    started = perf_counter()
    rows, final = load_rows()
    config = configuration()
    freeze(DEST / "configuration.json", config)
    config_hash = sha256(DEST / "configuration.json")
    reused, rejected = reusable(rows, final, config)
    voices = assign_voices(rows, reused)
    identities = {}
    for row in rows:
        key = row["sentence_id"]
        identities[key] = {
            "sentence_id": key, "split": row["split"], "text": row["sentence"],
            "word_count": row["word_count"], "voice": voices[key], "generator": "CosyVoice3",
            "allocation_sha256": SOURCE_HASH, "configuration_sha256": config_hash,
            "seed": config["defaults"]["seed"],
        }
    smoke = [
        min((key for key, item in identities.items() if key not in reused
             and item["split"] == "train" and item["voice"] == voice),
            key=lambda key: (abs(identities[key]["word_count"] - 3), rank(key)))
        for voice in VOICES
    ]
    histogram = {}
    for split in QUOTAS:
        histogram[split] = {}
        for voice in VOICES:
            counts = Counter(item["word_count"] for item in identities.values()
                             if (item["split"], item["voice"]) == (split, voice))
            histogram[split][voice] = {str(length): count for length, count in sorted(counts.items())}
    freeze(DEST / "voice_assignment.json", {
        "seed": VOICE_SEED, "source_sha256": SOURCE_HASH, "configuration_sha256": config_hash,
        "method": "Minimize squared per-length voice count imbalance with fixed reuse and exact split quotas. "
                  "SHA-256 with seed 42 breaks stratum ties and ranks IDs within each stratum.",
        "smoke_ids": smoke, "word_count_histogram": histogram, "rejected_reuse": rejected,
        "rows": [{**item, "reuse": reused.get(key)} for key, item in identities.items()],
    })
    planned_hash = sha256(DEST / "voice_assignment.json")

    def verified_generated(recover):
        verified = {}
        for key, item in identities.items():
            if key in reused:
                continue
            wav = WAV / f"{key}.wav"
            # A crash before sidecar publication leaves no recorded WAV hash.
            # Preserve the unverified artifacts and synthesize that clip again.
            leftovers = [path for path in (wav.with_suffix(".pending"), wav.with_suffix(".json.tmp"))
                         if path.exists()]
            if recover and leftovers and not wav.exists() and not wav.with_suffix(".json").exists():
                archive = DEST / "interrupted" / (key + "-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f"))
                archive.mkdir(parents=True)
                for path in leftovers:
                    path.rename(archive / path.name)
                record("archived_unverified", sentence_id=key, path=relative(archive))
            metrics = existing_wav(wav, item, rate=RATE, recover=recover)
            if metrics is not None:
                sidecar = read_json(wav.with_suffix(".json"))
                verified[key] = {"origin": "generated", "path": relative(wav), **metrics,
                                 "generation_seconds": sidecar["generation_seconds"]}
        require(set(WAV.glob("*.wav")) == {PROJECT_ROOT / item["path"] for item in verified.values()},
                "Unexpected WAV files in the batch.")
        return verified

    generated = verified_generated(recover=phase != "check")
    record("start", phase=phase, reused=len(reused), verified_on_resume=len(generated),
           assignment_sha256=planned_hash, configuration_sha256=config_hash)
    if phase == "check":
        require(set(generated) == set(smoke), "Resume test requires exactly the two verified smoke WAVs.")
        hashes = {key: generated[key]["sha256"] for key in smoke}
        history = jsonl(LOG)
        original = {entry["sentence_id"]: entry["sha256"] for entry in history
                    if entry["event"] == "verified" and entry["sentence_id"] in smoke}
        require(hashes == original and any(entry["event"] == "smoke_passed" for entry in history),
                "Reopened WAVs differ from the recorded smoke test.")
        freeze(DEST / "smoke_resume.json", {"assignment_sha256": planned_hash, "sha256_by_id": hashes,
                                            "model_loads": 0, "verified_without_regeneration": True})
        record("resume_passed", sha256_by_id=hashes, elapsed_seconds=perf_counter() - started)
        return
    if phase == "batch":
        gate = read_json(DEST / "smoke_resume.json")
        require(gate["assignment_sha256"] == planned_hash
                and gate["sha256_by_id"] == {key: generated[key]["sha256"] for key in smoke},
                "Smoke/resume gate does not match the two verified WAVs.")
    errors = {}
    target = smoke if phase == "smoke" else identities
    todo = [key for key in target if key not in reused and key not in generated]
    if todo:
        import numpy as np

        settings = {key: config[key] for key in ("device", "dtype", "revisions", "defaults")}
        with TemporaryDirectory(dir=DEST, prefix="numba_") as cache:
            record("loading_model", phase=phase)
            load_started = perf_counter()
            generator = load_cosy(settings, cache)
            record("loaded_model", elapsed_seconds=perf_counter() - load_started)
            for key in todo:
                item = identities[key]
                wav = WAV / f"{key}.wav"
                for attempt in (1, 2):
                    record("generating", sentence_id=key, split=item["split"], voice=item["voice"], attempt=attempt)
                    begin = perf_counter()
                    try:
                        rate, audio, seconds = generator(item, cache)
                        require(rate == RATE and audio.ndim == 1 and audio.dtype == np.float32
                                and audio.size and np.isfinite(audio).all() and np.any(audio),
                                "Synthesis returned an invalid mono float32 waveform.")
                    except (ValueError, RuntimeError) as error:
                        errors[key] = str(error)
                        record("attempt_failed", sentence_id=key, attempt=attempt, error=str(error),
                               elapsed_seconds=perf_counter() - begin)
                        continue
                    write_verified_wav(wav, audio, seconds, item, rate=RATE)
                    metrics = existing_wav(wav, item, rate=RATE)
                    generated[key] = {"origin": "generated", "path": relative(wav), **metrics,
                                      "generation_seconds": seconds}
                    errors.pop(key, None)
                    record("verified", sentence_id=key, split=item["split"], voice=item["voice"],
                           sha256=metrics["sha256"], generation_seconds=seconds,
                           total_verified=len(reused) + len(generated))
                    break
    if phase == "smoke":
        require(not errors and set(generated) == set(smoke), "Two-voice smoke test failed.")
        record("smoke_passed", elapsed_seconds=perf_counter() - started)
        return

    final_rows, final_source = load_rows()
    require(final_rows == rows and reusable(rows, final_source, config) == (reused, rejected)
            and verified_generated(recover=False) == generated, "Final audit differs from the run.")
    index = {**reused, **generated}
    counts = {
        split: {voice: {"generated": 0, "reused": 0, "failed": 0, "pending": 0} for voice in VOICES}
        for split in QUOTAS
    }
    for key, item in identities.items():
        category = ("generated" if key in generated else "reused" if key in reused
                    else "failed" if key in errors else "pending")
        counts[item["split"]][item["voice"]][category] += 1
    history = jsonl(LOG)
    first_start = next(event["utc"] for event in history if event["event"] == "start")
    elapsed_wall = (datetime.now(timezone.utc) - datetime.fromisoformat(first_start)).total_seconds()
    status = "complete" if len(index) == 1350 else "incomplete"
    write_json(DEST / "report.json", {
        "status": status, "allocation_sha256": SOURCE_HASH, "assignment_sha256": planned_hash,
        "configuration_sha256": config_hash, "audited_wavs": len(index), "counts": counts,
        "failed": errors, "missing_ids": sorted(identities.keys() - index.keys()),
        "wall_seconds_since_first_start": elapsed_wall,
        "synthesis_seconds_successes": sum(item["generation_seconds"] for item in generated.values()),
        "smoke_resume": gate,
        "samples": [{**item, **index[key]} for key, item in identities.items() if key in index],
    })
    record(status, counts=counts, verified=len(index), wall_seconds=elapsed_wall,
           elapsed_seconds=perf_counter() - started)
    return status == "complete"


def main():
    import msvcrt

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("smoke", "check", "batch"))
    args = parser.parse_args()
    require(Path(sys.executable).resolve() == PYTHON["cosyvoice3"].resolve(), "Use the pilot interpreter.")
    WAV.mkdir(parents=True, exist_ok=True)
    with (DEST / ".lock").open("a+b") as lock:
        if lock.tell() == 0:
            lock.write(b"\0")
            lock.flush()
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            complete = run(args.phase)
        except Exception as error:
            record("stopped", phase=args.phase, error_type=type(error).__name__, error=str(error))
            raise
    if complete is False:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
