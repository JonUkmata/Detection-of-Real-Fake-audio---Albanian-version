"""Generate or resume exactly three paired baseline train texts on Windows."""

import importlib.metadata
import json
import math
import os
from pathlib import Path
import runpy
import subprocess
import sys
from datetime import datetime, timezone
from tempfile import TemporaryDirectory
from time import perf_counter

from scripts.audit_common_voice import sha256
from scripts.run_mms_tts_pilot_batch import load_approved, synthesize_one
from scripts.run_mms_tts_cpu_smoke import CACHE, MODEL_ID, PROJECT_ROOT, REVISION, SOURCE


INTERIM = PROJECT_ROOT / "data/interim"
MANIFEST = INTERIM / "provisional_split_1500_001/manifest.jsonl"
MANIFEST_HASH = "d1f6a7d08056fc0ea76a0bfc34c528b280b518e588eaed5ad58ed618581925f8"
OUTPUT = INTERIM / "baseline_tts_batch_001"
COSY = INTERIM / "cosyvoice3_albanian_pilot"
COSY_RUNNER = COSY / "local_cpu_batch_001/run_cpu_batch.py"
PYTHON = {
    "mms-tts": PROJECT_ROOT / ".venv313/Scripts/python.exe",
    "cosyvoice3": COSY / "local_cpu_smoke/.venv/Scripts/python.exe",
}
TARGETS = (
    ("short", 5, "117d860e3fa7ebdf52478ad3f794518ef2f73db7b97e040b83fe2afdd11d4c30", "Female"),
    ("medium", 9, "2b634962998085261d35fd233e91a2a76e56b6636852699f08a1ead39c0fb5bd", "Male"),
    ("long", 13, "13adc71292ee215d71192cb63bee9c0445f7bb4289e8315bb29283a723732e01", "Female"),
)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def targets():
    if sha256(MANIFEST) != MANIFEST_HASH:
        raise ValueError("Unexpected baseline manifest SHA-256.")
    with MANIFEST.open(encoding="utf-8") as stream:
        rows = {row["text_id"]: row for row in map(json.loads, stream)}
    pilot_texts = {row["normalized_text"] for row in load_approved(SOURCE)}
    selected = []
    for category, count, text_id, voice in TARGETS:
        row = rows[text_id]
        if (row["split"] != "train" or row["baseline"] is not True or row["pilot_text_id"]
                or row["normalized_text"] in pilot_texts
                or len(row["normalized_text"].split()) != count):
            raise ValueError(f"Ineligible baseline target: {text_id}")
        selected.append({"text_id": text_id, "text": row["sentence"], "split": "train",
                         "category": category, "word_count": count, "voice": voice})
    return selected


def inspect_wav(path, rate, expected=None):
    import numpy as np
    import soundfile as sf

    info = sf.info(path)
    restored, read_rate = sf.read(path, dtype="float32")
    if ((info.format, info.subtype, info.channels, read_rate) != ("WAV", "FLOAT", 1, rate)
            or restored.shape != (info.frames,) or not restored.size
            or not np.isfinite(restored).all() or not np.any(restored)):
        raise ValueError(f"Invalid WAV: {path}")
    if expected is not None and not np.array_equal(restored, expected):
        raise ValueError(f"WAV samples differ from synthesis output: {path}")
    return {"sha256": sha256(path), "frames": info.frames, "audio_seconds": info.frames / rate}


def pilot_settings(engine):
    if engine == "mms-tts":
        pilot_path = INTERIM / "mms_tts_pilot_batch_001/config.json"
        keys = ("model_id", "revision", "device", "dtype", "sample_rate", "synthesis_parameters",
                "torch_num_threads", "torch_num_interop_threads", "postprocessing")
    else:
        pilot_path = COSY_RUNNER.with_name("result.json")
        keys = ("device", "dtype", "revisions", "defaults")
    pilot = read_json(pilot_path)
    settings = {key: pilot[key] for key in keys}
    return settings, sha256(pilot_path)


def load_mms(settings):
    import torch
    from transformers import AutoTokenizer, VitsModel

    torch.set_num_threads(settings["torch_num_threads"])
    torch.set_num_interop_threads(settings["torch_num_interop_threads"])
    kwargs = dict(revision=REVISION, local_files_only=True, cache_dir=str(CACHE), trust_remote_code=False)
    model = VitsModel.from_pretrained(MODEL_ID, use_safetensors=True, **kwargs).cpu().eval()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, **kwargs)
    if ((settings["model_id"], settings["revision"], settings["device"], settings["dtype"],
         settings["sample_rate"]) != (MODEL_ID, REVISION, "cpu", "float32", 16000)
            or next(model.parameters()).dtype != torch.float32 or model.config.sampling_rate != 16000):
        raise ValueError("MMS model or format differs from the pilot.")

    def generate(identity, cache):
        metadata = {**settings, "checkpoint_config": model.config.to_dict()}
        with TemporaryDirectory(dir=cache) as directory:
            audio = synthesize_one(
                {"candidate_id": identity["text_id"], "original_text": identity["text"]},
                identity["seed"], Path(directory), model, tokenizer, metadata,
            )
        return 16000, audio, metadata["inference_seconds"]

    return generate


def load_cosy(settings, cache):
    pilot = runpy.run_path(str(COSY_RUNNER))
    if pilot["CONFIG"] != settings:
        raise ValueError("CosyVoice3 settings differ from the pilot.")
    synthesize, _ = pilot["load_synthesizer"](cache)

    def generate(identity, _cache):
        start = perf_counter()
        rate, audio = synthesize(identity["text"], identity["voice"], None, "", None, None,
                                 **settings["defaults"])
        return rate, audio, perf_counter() - start

    return generate


def run_worker(engine):
    import numpy as np
    import soundfile as sf

    if Path(sys.executable).resolve() != PYTHON[engine].resolve():
        raise RuntimeError(f"Incorrect interpreter for {engine}.")
    settings, pilot_hash = pilot_settings(engine)
    directory = OUTPUT / engine
    directory.mkdir(exist_ok=True)
    rate = 16000 if engine == "mms-tts" else 24000
    generator = None
    with TemporaryDirectory(prefix=f"baseline_{engine}_") as cache:
        for index, target in enumerate(targets()):
            identity = {**target, "model": engine, "manifest_sha256": MANIFEST_HASH,
                        "pilot_config_sha256": pilot_hash, "configuration": settings,
                        "sample_rate_hz": rate, "channels": 1, "format": "WAV/FLOAT",
                        "seed": 1234 + index if engine == "mms-tts" else settings["defaults"]["seed"]}
            if engine == "mms-tts":
                identity.pop("voice")
            wav = directory / f"{target['text_id']}.wav"
            journal = wav.with_suffix(".json")
            pending = wav.with_suffix(".pending")
            if journal.exists():
                record = read_json(journal)
                if any(record[key] != value for key, value in identity.items()):
                    raise ValueError(f"Metadata differs from current inputs: {journal}")
                if wav.exists() and pending.exists():
                    raise FileExistsError(f"Both pending and final WAV exist: {wav}")
                existing = wav if wav.exists() else pending
                metrics = inspect_wav(existing, rate)
                if (any(record[key] != value for key, value in metrics.items())
                        or not math.isfinite(record["generation_seconds"])
                        or record["generation_seconds"] < 0):
                    raise ValueError(f"Existing WAV differs from its verified record: {existing}")
                if existing == pending:
                    pending.rename(wav)
                print(f"{engine} {target['category']}: skipped verified {record['sha256']}", flush=True)
                continue
            if wav.exists() or pending.exists():
                raise FileExistsError(f"Unjournaled WAV requires inspection: {wav}")
            if generator is None:
                generator = load_mms(settings) if engine == "mms-tts" else load_cosy(settings, cache)
            print(f"{engine} {target['category']}: generating {target['text_id']}", flush=True)
            actual_rate, audio, elapsed = generator(identity, cache)
            if actual_rate != rate or audio.ndim != 1 or audio.dtype != np.float32:
                raise ValueError(f"Unexpected synthesis output: {wav}")
            sf.write(pending, audio, rate, format="WAV", subtype="FLOAT")
            metrics = inspect_wav(pending, rate, expected=audio)
            with pending.open("r+b") as stream:
                os.fsync(stream.fileno())
            record = {**identity, **metrics, "path": wav.relative_to(PROJECT_ROOT).as_posix(),
                      "generation_seconds": elapsed, "verified_at_utc": datetime.now(timezone.utc).isoformat(),
                      "runtime": {name: importlib.metadata.version(name)
                                  for name in ("torch", "transformers", "soundfile")}}
            temporary = journal.with_suffix(".json.tmp")
            with temporary.open("x", encoding="utf-8") as stream:
                json.dump(record, stream, ensure_ascii=False, indent=2, allow_nan=False)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            temporary.rename(journal)
            pending.rename(wav)
            print(f"{engine} {target['category']}: verified in {elapsed:.2f}s {metrics['sha256']}", flush=True)


def main():
    import msvcrt

    targets()
    OUTPUT.mkdir(exist_ok=True)
    with (OUTPUT / ".lock").open("a+b") as lock:
        if lock.tell() == 0:
            lock.write(b"\0")
            lock.flush()
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        for engine, python in PYTHON.items():
            subprocess.run([str(python), "-B", "-m", "scripts.run_baseline_tts_probe", engine],
                           cwd=PROJECT_ROOT, check=True)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        main()
    elif len(sys.argv) == 2 and sys.argv[1] in PYTHON:
        run_worker(sys.argv[1])
    else:
        raise SystemExit("Run python -B -m scripts.run_baseline_tts_probe")
