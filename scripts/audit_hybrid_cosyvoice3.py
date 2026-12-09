"""Import verified Colab shards and audit one CosyVoice3 WAV per allocated ID."""

from argparse import ArgumentParser
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256 as digest
from io import BytesIO
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

from scripts import run_final_cosyvoice3 as cpu
from scripts.run_baseline_mms_tts import existing_wav, write_json


DEST = cpu.INTERIM / "cosyvoice3_colab_batch_001"
ASSIGNMENT = DEST / "colab_assignment.jsonl"
PLAN = DEST / "dispatch_plan.json"
PROBE = cpu.INTERIM / "cosyvoice3_colab_probe_001/report.json"
PROBE_HASH = "9382772124cda03d0ec55cf5b6e5f994a6785fd86336944b2d6db4344c5c9330"
FIELDS = ("sentence_id", "text", "split", "voice")


def context():
    rows, final = cpu.load_rows()
    assignment_path = cpu.DEST / "voice_assignment.json"
    assignment = cpu.read_json(assignment_path)
    items = assignment["rows"]
    require = cpu.require
    require([{field: item[field] for field in ("sentence_id", "split", "word_count")} for item in items]
            == [{field: row[field] for field in ("sentence_id", "split", "word_count")} for row in rows]
            and all(item["text"] == row["sentence"] for item, row in zip(items, rows, strict=True)),
            "Frozen voices do not match the original allocation.")
    plan = cpu.read_json(PLAN)
    require(cpu.sha256(ASSIGNMENT) == plan["colab_assignment_sha256"]
            and cpu.sha256(assignment_path) == plan["cpu_voice_assignment_sha256"],
            "The frozen CPU/GPU dispatch hashes differ.")
    by_id = {item["sentence_id"]: item for item in items}
    assigned = cpu.jsonl(ASSIGNMENT)
    require(len(assigned) == len({row["sentence_id"] for row in assigned}) == plan["colab_target"]
            and all(row == {field: by_id[row["sentence_id"]][field] for field in FIELDS}
                    and by_id[row["sentence_id"]]["reuse"] is None for row in assigned),
            "A GPU assignment differs from the verified CPU assignment.")
    config = cpu.read_json(cpu.DEST / "configuration.json")
    probe = cpu.read_json(cpu.pinned(PROBE, PROBE_HASH))
    gpu_config = probe["first_pass"]["samples"][0]["configuration"]
    return rows, final, by_id, assigned, plan, config, gpu_config


def gpu_metadata(row, meta, gpu_config, plan):
    # Reconnects may allocate a different CUDA device or runtime. A change must
    # be benchmarked and frozen before that output is added to the dataset.
    identity = {
        **row, "configuration": gpu_config, "source_sha256": cpu.SOURCE_HASH,
        "voice_assignment_sha256": plan["cpu_voice_assignment_sha256"],
        "dispatch_sha256": plan["colab_assignment_sha256"], "format": "WAV/FLOAT",
        "channels": 1, "sample_rate_hz": cpu.RATE,
    }
    cpu.require(all(meta[key] == value for key, value in identity.items())
                and 0 < meta["generation_seconds"] < float("inf"), "Unexpected GPU WAV provenance.")


def bytes_metrics(content):
    import numpy as np
    import soundfile as sf

    info = sf.info(BytesIO(content))
    audio, rate = sf.read(BytesIO(content), dtype="float32")
    cpu.require((info.format, info.subtype, info.channels, rate) == ("WAV", "FLOAT", 1, cpu.RATE)
                and audio.shape == (info.frames,) and audio.size and np.isfinite(audio).all()
                and np.any(audio), "Invalid GPU waveform.")
    return {"sha256": digest(content).hexdigest(), "frames": info.frames,
            "audio_seconds": info.frames / rate}


def save_bytes(path, content):
    if path.exists():
        cpu.require(path.read_bytes() == content, f"Existing bytes differ: {path.name}")
    else:
        with path.open("xb") as stream:
            stream.write(content)


def import_shard(path, assigned, plan, gpu_config):
    archive = path.read_bytes()
    with ZipFile(BytesIO(archive)) as source:
        names = set(source.namelist())
        report = json.loads(source.read("range_report.json"))
        events = [json.loads(line) for line in source.read("progress.jsonl").splitlines()]
        start, stop = report["start"], report["stop"]
        cpu.require(len(source.namelist()) == len(names) and 0 <= start < stop <= len(assigned)
                    and report["configuration"] == gpu_config
                    and report["dispatch_sha256"] == plan["colab_assignment_sha256"],
                    "GPU range configuration, assignment, or archive members differ.")
        range_items = {row["sentence_id"]: row for row in assigned[start:stop]}
        failures = set(report["failed"])
        skipped = set(report["skipped_cpu"])
        cpu.require(failures <= range_items.keys() and skipped <= range_items.keys()
                    and not failures & skipped, "Invalid failed/skipped GPU ID.")
        good = range_items.keys() - failures - skipped
        expected_names = {"range_report.json", "progress.jsonl"} | {
            f"{key}.{suffix}" for key in good for suffix in ("wav", "json")
        }
        cpu.require(names == expected_names and len(good) == report["verified"], "GPU archive membership differs.")
        recorded = {event["sentence_id"]: event for event in events
                    if event["event"] in ("verified", "verified_on_resume")}
        for key in good:
            metadata = json.loads(source.read(key + ".json"))
            gpu_metadata(range_items[key], metadata, gpu_config, plan)
            metrics = bytes_metrics(source.read(key + ".wav"))
            cpu.require(all(metadata[name] == value for name, value in metrics.items())
                        and recorded[key]["sha256"] == metrics["sha256"], f"GPU WAV hash differs: {key}")
        wav_dir = DEST / "wav"
        wav_dir.mkdir(exist_ok=True)
        for key in good:
            for suffix in ("wav", "json"):
                name = f"{key}.{suffix}"
                save_bytes(wav_dir / name, source.read(name))
    shard = DEST / "shards"
    shard.mkdir(exist_ok=True)
    name = f"cosyvoice3_gpu_{start:03d}_{stop:03d}.zip"
    save_bytes(shard / name, archive)
    print(f"Imported {len(good)} verified GPU WAVs from positions {start}–{stop - 1}.", flush=True)


def audit():
    started = perf_counter()
    rows, final, items, assigned, plan, config, gpu_config = context()
    reused, rejected = cpu.reusable(rows, final, config)
    cpu.require({key: item["reuse"] for key, item in items.items() if item["reuse"]} == reused,
                "The baseline reuse audit differs from the frozen batch.")
    cpu_history = cpu.jsonl(cpu.LOG)
    local_events = {item["sentence_id"]: item for item in cpu_history if item["event"] == "verified"}
    cpu_failed = {item["sentence_id"] for item in cpu_history
                  if item["event"] == "attempt_failed" and item["attempt"] == 2}
    local_wavs = {}
    for key, event in local_events.items():
        identity = dict(items[key])
        cpu.require(identity.pop("reuse") is None, f"CPU journal duplicates baseline reuse: {key}")
        path = cpu.WAV / (key + ".wav")
        metrics = existing_wav(path, identity, rate=cpu.RATE)
        cpu.require(metrics is not None and metrics["sha256"] == event["sha256"],
                    f"CPU WAV differs from its recorded hash: {key}")
        local_wavs[key] = {"backend": "Windows CPU", "origin": "generated", "path": cpu.relative(path),
                           "generation_seconds": event["generation_seconds"], **identity, **metrics}

    gpu_wavs = {}
    gpu_failed = set()
    gpu_synthesis_wall_seconds = 0
    for shard in sorted((DEST / "shards").glob("*.zip")):
        with ZipFile(shard) as source:
            report = json.loads(source.read("range_report.json"))
            gpu_failed.update(report["failed"])
            gpu_synthesis_wall_seconds += report["wall_seconds"]
    for row in assigned:
        key = row["sentence_id"]
        path = DEST / "wav" / (key + ".wav")
        record = path.with_suffix(".json")
        if not record.exists():
            continue
        metrics = cpu.inspect_wav(path, cpu.RATE)
        metadata = cpu.read_json(record)
        gpu_metadata(row, metadata, gpu_config, plan)
        cpu.require(all(metadata[name] == value for name, value in metrics.items()),
                    f"Imported GPU WAV differs: {key}")
        gpu_wavs[key] = {"backend": "Colab GPU", "origin": "generated", "path": cpu.relative(path), **metadata}

    overlaps = local_wavs.keys() & gpu_wavs.keys()
    index = {**gpu_wavs, **local_wavs, **{
        key: {**item, **items[key], "backend": "Windows CPU", "origin": "reused_baseline"}
        for key, item in reused.items()
    }}
    counts = {split: {voice: dict.fromkeys(("generated_cpu", "generated_gpu", "reused", "failed", "pending"), 0)
                      for voice in cpu.VOICES} for split in cpu.QUOTAS}
    for key, item in items.items():
        if key in reused:
            category = "reused"
        elif key in local_wavs:
            category = "generated_cpu"
        elif key in gpu_wavs:
            category = "generated_gpu"
        elif key in cpu_failed or key in gpu_failed:
            category = "failed"
        else:
            category = "pending"
        counts[item["split"]][item["voice"]][category] += 1
    cpu.require(len({item["path"] for item in index.values()}) == len(index), "Repeated path in the hybrid index.")
    first_local = datetime.fromisoformat(cpu_history[0]["utc"])
    report = {
        "status": "complete" if len(index) == len(rows) else "in progress",
        "verified": len(index), "counts": counts,
        "missing_ids": sorted(items.keys() - index.keys()),
        "overlap_preference": "Verified Windows CPU takes precedence when both backends produced a WAV.",
        "overlap_ids": sorted(overlaps),
        "assignment_sha256": cpu.SOURCE_HASH, "dispatch": plan, "gpu_configuration": gpu_config,
        "rejected_historical_reuse": rejected,
        "wall_seconds_since_cpu_start": (datetime.now(timezone.utc) - first_local).total_seconds(),
        "audit_seconds": perf_counter() - started,
        "gpu_range_wall_seconds": gpu_synthesis_wall_seconds,
        "cpu_verified_synthesis_seconds": sum(item["generation_seconds"] for item in local_wavs.values()),
        "gpu_verified_synthesis_seconds": sum(item["generation_seconds"] for item in gpu_wavs.values()),
        "samples": [index[key] for key in items if key in index],
    }
    write_json(DEST / "combined_report.json", report)
    final_path = DEST / "final_report.json"
    if report["status"] == "complete" and not final_path.exists():
        write_json(final_path, report)
    print(json.dumps({key: report[key] for key in (
        "status", "verified", "counts", "audit_seconds", "wall_seconds_since_cpu_start")}, indent=2))
    return report


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("shards", nargs="*", type=Path)
    args = parser.parse_args()
    if args.shards:
        _, _, _, assigned, plan, _, gpu_config = context()
        for path in args.shards:
            import_shard(path, assigned, plan, gpu_config)
    audit()


if __name__ == "__main__":
    main()
