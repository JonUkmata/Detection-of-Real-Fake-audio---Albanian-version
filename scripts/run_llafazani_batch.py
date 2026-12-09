"""Run or verify the frozen Llafazani train and validation batch."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
from io import BytesIO, StringIO
import json
from pathlib import Path
import platform
import sys
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf

from scripts.assign_llafazani_voices import OUTPUT, save_frozen


ASSIGNMENT_HASH = "10ec4c705a109e03ba985113d7d0435fab66b59f1497cb0fb60259629673ec47"
REPORT_HASH = "0df1bf8d704ff39e593f51c76bc282ef2c6329d0ee49de042c8baf9199205813"
PILOT_MANIFEST_HASH = "de27a869b521a8fbd7ef610b133e640c7349ea7e85defac811b4a4488ff26ece"
INTERIM = OUTPUT.parent


def checked_bytes(path: Path, expected: str) -> bytes:
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")
    return data


def wave_metrics(data: bytes) -> dict:
    with sf.SoundFile(BytesIO(data)) as wav:
        if (wav.format, wav.subtype, wav.channels, wav.samplerate) != ("WAV", "FLOAT", 1, 24000):
            raise ValueError("Expected mono float32 WAV at 24 kHz")
        samples = wav.read(dtype="float32")
        if len(samples) != wav.frames or not len(samples):
            raise ValueError("Incorrect WAV frame count")
        if not np.isfinite(samples).all() or np.ptp(samples) == 0:
            raise ValueError("WAV must contain nonconstant finite samples")
        return {
            "frames": wav.frames,
            "duration_seconds": wav.frames / wav.samplerate,
            "sha256": sha256(data).hexdigest(),
        }


def load_inputs() -> tuple[list[dict], dict, dict]:
    rows = [
        json.loads(line)
        for line in checked_bytes(OUTPUT / "voice_assignment.jsonl", ASSIGNMENT_HASH).splitlines()
    ]
    report = json.loads(checked_bytes(INTERIM / "report.json", REPORT_HASH))
    manifest = checked_bytes(INTERIM / "manifest.csv", PILOT_MANIFEST_HASH)
    pilot_rows = list(csv.DictReader(StringIO(manifest.decode("utf-8-sig"))))
    pilots = {row["pilot_id"]: row for row in pilot_rows}
    if len(pilots) != len(pilot_rows) or len(pilots) != 50:
        raise ValueError("Expected 50 unique pilot rows")
    return rows, report, pilots


def pilot_data(row: dict, pilot: dict) -> tuple[bytes, dict]:
    expected = (row["sentence_id"], row["sentence"], row["normalized_text"],
                row["split"], row["voice"].lower())
    actual = tuple(pilot[key] for key in ("sentence_id", "text", "normalized_text", "split", "voice"))
    if actual != expected or pilot["replacement"] != "False":
        raise ValueError(f'Pilot identity mismatch: {pilot["pilot_id"]}')
    data = checked_bytes(INTERIM / pilot["file"], pilot["sha256"])
    metrics = wave_metrics(data)
    if (metrics["frames"] != int(pilot["frames"])
            or abs(metrics["duration_seconds"] - float(pilot["duration_seconds"])) > 1e-9):
        raise ValueError(f'Pilot WAV metrics disagree: {pilot["pilot_id"]}')
    return data, metrics


def identity(row: dict, report: dict, seed: int, status: str) -> dict:
    return {
        "sentence_id": row["sentence_id"],
        "split": row["split"],
        "voice": row["voice"],
        "text_sha256": sha256(row["sentence"].encode()).hexdigest(),
        "pilot_id": row["llafazani_pilot_id"],
        "status": status,
        "generation_seed": seed,
        "assignment_sha256": ASSIGNMENT_HASH,
        "pilot_report_sha256": REPORT_HASH,
        "pilot_manifest_sha256": PILOT_MANIFEST_HASH,
        "model": report["model"],
        "model_revision": report["model_revision"],
        "voice_sha256": report["model_files_sha256"][f'voices/{row["voice"].lower()}.pt'],
        "speed": report["speed"],
        "sample_rate": report["sample_rate"],
        "subtype": report["subtype"],
    }


def verified_entry(directory: Path, expected: dict) -> dict:
    saved = json.loads((directory / "metadata.json").read_bytes())
    if any(saved.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Metadata mismatch: {directory.name}")
    metrics = wave_metrics((directory / "audio.wav").read_bytes())
    if any(saved.get(key) != value for key, value in metrics.items()):
        raise ValueError(f"WAV differs from metadata: {directory.name}")
    if saved["status"] == "generated" and not saved.get("runtime"):
        raise ValueError(f"Missing recorded synthesis runtime: {directory.name}")
    return saved


def publish_clip(directory: Path, data: bytes, entry: dict) -> dict:
    # Rename a complete directory so a stopped run cannot publish half a pair.
    with TemporaryDirectory(dir=directory.parent) as temporary:
        staged = Path(temporary) / "clip"
        staged.mkdir()
        (staged / "audio.wav").write_bytes(data)
        (staged / "metadata.json").write_text(json.dumps(entry, indent=2), encoding="utf-8")
        verified_entry(staged, entry)
        staged.rename(directory)
    return entry


def load_reader(report: dict):
    from importlib.metadata import version

    import torch

    model = OUTPUT / "model"
    for name, digest in report["model_files_sha256"].items():
        checked_bytes(model / name, digest)
    sys.path.insert(0, str(model.resolve()))
    from lexo import Reader

    torch.set_num_threads(report["threads"])
    reader = Reader(device="cpu")
    for voice in ("agon", "dardan"):
        reader.pack(voice)
    runtime = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "dependencies": {name: version(name) for name in report["dependencies"]},
        "threads": torch.get_num_threads(),
        "device": "cpu",
    }
    return reader, torch, runtime


def write_ledger(ledger: list[dict], name: str) -> None:
    path = OUTPUT / name
    with TemporaryDirectory(dir=OUTPUT) as temporary:
        staged = Path(temporary) / name
        staged.write_text("".join(json.dumps(row) + "\n" for row in ledger), encoding="utf-8")
        staged.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    for mode in ("pilot-only", "smoke", "batch", "verify"):
        modes.add_argument(f"--{mode}", action="store_true")
    args = parser.parse_args()
    rows, report, pilots = load_inputs()
    # Match the original pilot provenance before considering any clip reusable.
    for name, digest in report["model_files_sha256"].items():
        checked_bytes(OUTPUT / "model" / name, digest)

    runtime_path = OUTPUT / "runtime.json"
    runtime = json.loads(runtime_path.read_bytes()) if runtime_path.exists() else None
    records = OUTPUT / "clips"
    records.mkdir(exist_ok=True)
    pilot_ids = set()
    smoke_voices = set()
    ledger = []
    skips = 0
    reader = None
    for index, row in enumerate(rows):
        pilot_id = row["llafazani_pilot_id"]
        voice = row["voice"]
        directory = records / row["sentence_id"]
        if pilot_id:
            pilot_ids.add(pilot_id)
        elif args.pilot_only or (args.smoke and voice in smoke_voices):
            continue
        elif args.smoke:
            smoke_voices.add(voice)
        status = "reused" if pilot_id else "generated"
        seed = int(pilots[pilot_id]["generation_seed"]) if pilot_id else 92 + index
        expected = identity(row, report, seed, status)
        try:
            if pilot_id:
                data, metrics = pilot_data(row, pilots[pilot_id])
                expected.update(metrics)
            if directory.exists():
                if not pilot_id:
                    if runtime is None:
                        raise ValueError("Missing frozen synthesis runtime")
                    expected["runtime"] = runtime
                entry = verified_entry(directory, expected)
                skips += 1
            elif args.verify:
                raise FileNotFoundError(f"Missing completed clip: {directory.name}")
            elif pilot_id:
                entry = publish_clip(directory, data, expected)
            else:
                if reader is None:
                    model_reader, torch, runtime = load_reader(report)
                    save_frozen(runtime_path, (json.dumps(runtime, indent=2) + "\n").encode())
                    reader = model_reader
                    print(json.dumps(runtime), flush=True)
                torch.manual_seed(seed)
                audio = reader.read(row["sentence"], voice.lower(), report["speed"])
                buffer = BytesIO()
                sf.write(buffer, audio, report["sample_rate"], format="WAV", subtype=report["subtype"])
                data = buffer.getvalue()
                entry = publish_clip(directory, data, {
                    **expected, **wave_metrics(data), "runtime": runtime,
                })
            ledger.append({**entry, "path": (directory / "audio.wav").as_posix()})
        except (OSError, ValueError, RuntimeError, ImportError) as error:
            ledger.append({**expected, "status": "failed", "error": str(error), "sha256": None,
                           "duration_seconds": None})
            print(f'{row["sentence_id"]} {voice}: {error}', flush=True)
            if args.smoke or (not pilot_id and reader is None and not args.verify):
                break
        if len(ledger) % 50 == 0:
            print(f"{len(ledger)} processed, {skips} verified existing", flush=True)
    if not any(row["status"] == "failed" for row in ledger) and pilot_ids != set(pilots):
        raise ValueError("Pilot manifest and assignment disagree")
    name = ("pilot_results.jsonl" if args.pilot_only else "smoke_results.jsonl" if args.smoke
            else "verification.jsonl" if args.verify else "batch_results.jsonl")
    write_ledger(ledger, name)
    print(f"Verified existing clips: {skips}")
    for key, count in sorted(Counter((r["split"], r["voice"], r["status"]) for r in ledger).items()):
        print(*key, count)
    if any(row["status"] == "failed" for row in ledger):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
