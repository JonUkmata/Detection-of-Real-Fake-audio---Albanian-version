"""Freeze, synthesize and verify the approved v1 final-test package."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from hashlib import sha256
import json
from math import ceil, isclose
import msvcrt
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import soundfile as sf

from scripts.assign_llafazani_voices import save_frozen as write_file
from scripts.audit_common_voice import normalized_text, sha256 as sha256_file
from scripts.run_baseline_mms_tts import write_json
from scripts.run_baseline_tts_probe import CACHE, PROJECT_ROOT, load_cosy, load_mms
from scripts.run_assigned_mms_tts import REVISION, VOICE, synthesis_settings
from scripts.run_llafazani_batch import INTERIM, REPORT_HASH, checked_bytes, load_reader


ROOT = PROJECT_ROOT
PACKAGE = ROOT / "data/interim/v1_final_test_001"
PROPOSAL = ROOT / "runs/v1_final_test_readiness_2026-12-10/readiness_protocol.json"
PROPOSAL_HASH = "fb5572343e0ce91001318f4f781cc822c774ac38534ae93b9ad7d6e064461849"
ARCHIVED_COSY = ROOT / "data/interim/cosyvoice3_train_validation_001/configuration.json"
ARCHIVED_LLAF = INTERIM / "report.json"
SEED = 42
ENGINES = ("MMS-TTS", "CosyVoice3", "Llafazani")
VOICES = {"MMS-TTS": (VOICE,), "CosyVoice3": ("Female", "Male"), "Llafazani": ("Agon", "Dardan")}
FRAMES = 1337
QUALITY = {
    "rule": "Decode the original and WAV. Require nonempty, finite, nonconstant mono samples.",
    "real_format": "MP3 via libsndfile; use actual decoded sample count, with header count recorded separately.",
    "synthetic_format": "WAV/FLOAT mono; header and decoded sample counts must match.",
    "synthetic_rate_by_source": {"MMS-TTS": 16000, "CosyVoice3": 24000, "Llafazani": 24000},
    "feature_width": {"frames": FRAMES, "target_rate_hz": 16000, "hop_samples": 160, "truncate": False},
    "amplitude": "Report RMS, absolute peak and samples at |amplitude| >= 0.999. Do not normalize or reject on that flag.",
    "text": "Byte-identical original NFC-preserving source text passed to the existing generator, linked by the text SHA-256.",
    "review": "Technical and provenance validation, with pronunciation/listening review reserved for package review.",
}
RETRY = {
    "maximum_attempts_per_id": 2,
    "eligible": "A clip-level technical synthesis, write or waveform-quality failure, with identical text, voice, seed and model.",
    "interrupted": "An attempt started without a result is logged as interrupted and consumes its attempt.",
    "hard_stop": "Unexpected model, manifest, real-source hash, or already-published artifact mismatch. Resolve before retrying.",
    "reserve": "Use only for exactly one terminal clip-level failure or invalid real recording, after verifying all other slots. "
               "The frozen reserve inherits that slot's generator and voice, with its own frozen seed; otherwise stop incomplete.",
}


def need(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_bytes())


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")


def read_lines(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def relative(path):
    return path.relative_to(ROOT).as_posix()


def rank(tag, sentence_id):
    return sha256(f"{SEED}|{tag}|{sentence_id}".encode()).hexdigest()


def balanced_groups(rows, names, tag):
    """Allocate exact quotas with speaker and word-count marginals within one."""
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import lil_matrix

    if len(names) == 1:
        return {names[0]: rows}
    rows = sorted(rows, key=lambda row: rank(tag, row["sentence_id"]))
    width = len(names)
    need(len(rows) % width == 0, "The requested groups must have equal sizes.")
    constraints, lower, upper = [], [], []

    def add(indices, lo, hi):
        constraints.append(indices)
        lower.append(lo)
        upper.append(hi)

    for i in range(len(rows)):
        add(list(range(i * width, (i + 1) * width)), 1, 1)
    for j in range(width):
        add(list(range(j, len(rows) * width, width)), len(rows) // width, len(rows) // width)
    for key in ("speaker_id", "word_count"):
        groups = defaultdict(list)
        for i, row in enumerate(rows):
            groups[row[key]].append(i)
        for indices in groups.values():
            for j in range(width):
                add([i * width + j for i in indices], len(indices) // width, ceil(len(indices) / width))
    matrix = lil_matrix((len(constraints), len(rows) * width))
    for i, columns in enumerate(constraints):
        matrix[i, columns] = 1
    size = matrix.shape[1]
    solution = milp(np.zeros(size), integrality=np.ones(size), bounds=Bounds(0, 1),
                    constraints=LinearConstraint(matrix.tocsc(), lower, upper))
    need(solution.success, f"Could not balance {tag}: {solution.message}")
    groups = {name: [] for name in names}
    for row, membership in zip(rows, solution.x.reshape(-1, width), strict=True):
        choices = np.flatnonzero(membership > 0.5)
        need(len(choices) == 1, "Expected one allocation per row.")
        groups[names[choices[0]]].append(row)
    return groups


def waveform_metrics(path, engine=None, expected=None):
    with sf.SoundFile(path) as audio:
        rate, header_frames, channels = audio.samplerate, audio.frames, audio.channels
        if engine:
            need((audio.format, audio.subtype, channels, rate) ==
                 ("WAV", "FLOAT", 1, QUALITY["synthetic_rate_by_source"][engine]), "Unexpected synthetic WAV format.")
        else:
            need(audio.format == "MP3" and channels == 1 and rate > 0, "Unexpected real recording format.")
        waveform = audio.read(dtype="float32")
        audio_format, subtype = audio.format, audio.subtype
    frames = len(waveform)
    need(waveform.shape == (frames,) and frames > 0 and (not engine or frames == header_frames)
         and np.isfinite(waveform).all()
         and float(np.ptp(waveform)) > 0, "Expected a finite, nonconstant mono waveform.")
    if expected is not None:
        need(np.array_equal(waveform, expected), "WAV samples differ from the synthesizer output.")
    mel_frames = ((frames * 16000 + rate - 1) // rate) // 160 + 1
    need(2 <= mel_frames <= FRAMES, "Decoded audio would require truncation in the frozen CNN.")
    return {"sha256": sha256_file(path), "format": audio_format, "subtype": subtype, "sample_rate_hz": rate,
            "channels": channels, "frames": frames, "header_frames": header_frames,
            "duration_s": frames / rate, "mel_frames": mel_frames,
            "peak": float(np.max(np.abs(waveform))), "rms": float(np.sqrt(np.mean(np.square(waveform, dtype=np.float64)))),
            "samples_at_abs_0_999": int((np.abs(waveform) >= 0.999).sum())}


def model_configurations():
    mms = synthesis_settings()
    snapshot = CACHE / "models--facebook--mms-tts-sqi/snapshots" / REVISION
    mms_files = {relative(path): sha256_file(path) for path in sorted(snapshot.iterdir()) if path.is_file()}
    need(any(path.endswith(".safetensors") for path in mms_files), "Missing MMS-TTS model weights.")
    cosy = load(ARCHIVED_COSY)
    llaf = json.loads(checked_bytes(ARCHIVED_LLAF, REPORT_HASH))
    return {
        "MMS-TTS": {"settings": mms, "model_assets": mms_files, "voice": VOICE},
        "CosyVoice3": {"settings": cosy, "archived_configuration_sha256": sha256_file(ARCHIVED_COSY)},
        "Llafazani": {"model": llaf["model"], "revision": llaf["model_revision"], "speed": llaf["speed"],
                      "threads": llaf["threads"], "model_files_sha256": llaf["model_files_sha256"],
                      "pilot_report_sha256": REPORT_HASH,
                      "archived_runtime": load(INTERIM / "llafazani_train_validation_001/runtime.json")},
    }


def generation_seed(engine, sentence_id):
    if engine == "CosyVoice3":
        return 1986
    return int(rank(f"synthesis|{engine}", sentence_id)[:8], 16)


def prepare():
    need(sha256_file(PROPOSAL) == PROPOSAL_HASH, "Approved proposal hash differs.")
    proposal = load(PROPOSAL)
    source = proposal["reservation_manifest"]
    source_path = ROOT / source["path"]
    need(sha256_file(source_path) == source["sha256"], "Reservation manifest hash differs.")
    eligible = {row["sentence_id"]: row for row in proposal["v1_test_id_audit"] if row["metadata_eligible_strict"]}
    rows = []
    for row in read_lines(source_path):
        key = row["sentence_id"]
        if key not in eligible:
            continue
        flags = eligible[key]
        need(row["split"] == "test" and not flags["roles"] and not flags["speaker_used_in_historical_fitting_or_selection"]
             and flags["speaker_in_historical_test"] and not row["reusable_wav_candidates"]
             and row["normalized_text"] == normalized_text(row["sentence"]), f"Unexpected audited eligibility: {key}")
        rows.append({**row, "word_count": len(row["normalized_text"].split()),
                     "text_sha256": sha256(row["sentence"].encode("utf-8")).hexdigest(),
                     "historical_speaker_in_earlier_test_only": True})
    need(len(rows) == len(eligible) == 175, "Expected 175 eligible sentence IDs.")
    speakers = Counter(row["speaker_id"] for row in rows)
    lengths = Counter(row["word_count"] for row in rows)
    reserve = min(rows, key=lambda row: (-speakers[row["speaker_id"]], -lengths[row["word_count"]],
                                         rank("reserve", row["sentence_id"])))
    rows.remove(reserve)
    slots = []
    for engine, group in balanced_groups(rows, ENGINES, "generator").items():
        for voice, members in balanced_groups(group, VOICES[engine], engine).items():
            for row in members:
                slots.append({**row, "generator": engine, "voice": voice,
                              "generation_seed": generation_seed(engine, row["sentence_id"])})
    slots.sort(key=lambda row: rank("order", row["sentence_id"]))
    need(Counter(row["generator"] for row in slots) == dict.fromkeys(ENGINES, 58), "Unexpected generator counts.")
    reserve["generation_seeds"] = {engine: generation_seed(engine, reserve["sentence_id"]) for engine in ENGINES}
    reserve["assignment"] = "Contingent only; inherits the failed slot's frozen generator and voice."
    real_inventory = []
    for row in [*slots, reserve]:
        path = ROOT / row["real_audio_path"]
        need(path.is_file(), f"Missing pinned real recording: {path}")
        row["real_sha256"] = sha256_file(path)
        try:
            real_inventory.append({"sentence_id": row["sentence_id"], "metrics": waveform_metrics(path)})
        except (OSError, RuntimeError, ValueError) as error:
            real_inventory.append({"sentence_id": row["sentence_id"], "error": str(error)})
    invalid_real = [row for row in real_inventory if "error" in row]
    if len(invalid_real) > 1:
        write_json(PACKAGE / "real_preflight_failed.json", invalid_real)
        raise ValueError(f"{len(invalid_real)} real clips failed technical checks; the reserve cannot cover them.")
    models = proposal["models"]
    freeze = {"status": "fixed_before_synthesis", "validation_order_sha256": models["validation_order_sha256"],
              "training_manifest": models["training_manifest"], "preprocessing": models["preprocessing"],
              "decision_rule": models["decision_rule"], "architecture": models["architecture"], "seeds": []}
    for pair in models["seed_pairs"]:
        arms = {}
        for name, arm in pair["arms"].items():
            need(sha256_file(ROOT / arm["checkpoint"]) == arm["checkpoint_sha256"], "Checkpoint contents changed.")
            need(float.fromhex(arm["frozen_test_threshold_binary64_hex"]) == arm["frozen_test_threshold"],
                 "Checkpoint threshold precision differs.")
            arms[name] = {key: arm[key] for key in ("checkpoint", "checkpoint_sha256", "epoch",
                "frozen_test_threshold", "frozen_test_threshold_binary64_hex", "validation_at_frozen_threshold")}
        freeze["seeds"].append({"seed": pair["seed"], "arms": arms})
    need(len(freeze["seeds"]) == 3 and sum(len(pair["arms"]) for pair in freeze["seeds"]) == 6,
         "Expected six frozen checkpoints.")
    write_file(PACKAGE / "evaluation_lock.json", json_bytes(freeze))
    write_file(PACKAGE / "real_preflight.json", json_bytes(real_inventory))
    write_file(PACKAGE / "assignment.json", json_bytes({
        "status": "frozen_before_synthesis", "seed": SEED, "source": source, "approved_proposal_sha256": PROPOSAL_HASH,
        "allocation": "Exact quotas and floor/ceiling balance per speaker and word count using SciPy HiGHS feasibility; "
                      "seeded SHA-256 ordering of variables. The reserve comes from the largest speaker, then the largest "
                      "word-count group, with seeded SHA-256 tie resolution.",
        "quality": QUALITY, "retry": RETRY, "models": model_configurations(),
        "evaluation_lock_sha256": sha256_file(PACKAGE / "evaluation_lock.json"),
        "real_preflight_sha256": sha256_file(PACKAGE / "real_preflight.json"),
        "slots": slots, "reserve": reserve,
    }))
    assignment_hash = sha256_file(PACKAGE / "assignment.json")
    write_file(PACKAGE / "assignment.sha256", (assignment_hash + "\n").encode("ascii"))
    print(f"Frozen 174 slots, one reserve, and six checkpoints: {assignment_hash}", flush=True)


def frozen_assignment():
    assignment_path = PACKAGE / "assignment.json"
    digest = sha256_file(assignment_path)
    need(digest == (PACKAGE / "assignment.sha256").read_text(encoding="ascii").strip(), "Frozen assignment changed.")
    assignment = load(assignment_path)
    need(assignment["approved_proposal_sha256"] == PROPOSAL_HASH and assignment["quality"] == QUALITY
         and assignment["retry"] == RETRY and sha256_file(PACKAGE / "evaluation_lock.json") ==
         assignment["evaluation_lock_sha256"] and sha256_file(PACKAGE / "real_preflight.json") ==
         assignment["real_preflight_sha256"], "Frozen package inputs changed.")
    return assignment, digest


def generator(engine, config, cache):
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1")
    if engine == "MMS-TTS":
        need(all(sha256_file(ROOT / path) == digest for path, digest in config["model_assets"].items()),
             "Frozen MMS-TTS assets changed.")
        synthesize = load_mms(config["settings"])
        return lambda row: synthesize({"text_id": row["sentence_id"], "text": row["sentence"],
                                      "seed": row["generation_seed"]}, cache)
    if engine == "CosyVoice3":
        from scripts.run_final_cosyvoice3 import configuration

        need(configuration() == config["settings"], "Frozen CosyVoice3 assets or runtime changed.")
        settings = {key: config["settings"][key] for key in ("device", "dtype", "revisions", "defaults")}
        synthesize = load_cosy(settings, str(cache))
        return lambda row: synthesize({"text": row["sentence"], "voice": row["voice"]}, cache)
    report = json.loads(checked_bytes(ARCHIVED_LLAF, REPORT_HASH))
    need(report["model"] == config["model"] and report["model_revision"] == config["revision"]
         and report["model_files_sha256"] == config["model_files_sha256"], "Frozen Llafazani model changed.")
    reader, torch, runtime = load_reader(report)
    need(runtime["dependencies"] == config["archived_runtime"]["dependencies"]
         and runtime["python"] == config["archived_runtime"]["python"] and runtime["threads"] == config["threads"],
         "Frozen Llafazani runtime differs.")

    def synthesize_llafazani(row):
        before = perf_counter()
        torch.manual_seed(row["generation_seed"])
        samples = reader.read(row["sentence"], row["voice"].lower(), config["speed"])
        return report["sample_rate"], np.asarray(samples, dtype=np.float32), perf_counter() - before

    return synthesize_llafazani


def log(engine, event, **fields):
    record = {"event": event, "time_utc": datetime.now(timezone.utc).isoformat(), "engine": engine, **fields}
    with (PACKAGE / f"{engine}.events.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    if event in {"verified", "attempt_failed", "terminal_failure", "recovered_verified"}:
        print(f"{engine}: {event} {fields.get('sentence_id', '')} {fields.get('message', '')}", flush=True)


def identity(row, assignment_hash):
    return {**{key: row[key] for key in ("sentence_id", "sentence", "normalized_text", "text_sha256", "split",
                                         "generator", "voice", "generation_seed", "real_sha256")},
            "assignment_sha256": assignment_hash}


def verify_clip(row, assignment_hash):
    destination = PACKAGE / "clips" / row["sentence_id"]
    metadata = load(destination / "metadata.json")
    expected = identity(row, assignment_hash)
    need(all(metadata[key] == value for key, value in expected.items()), "Synthesized clip identity changed.")
    stored_metrics = metadata["waveform"].copy()
    decoded_metrics = waveform_metrics(destination / "audio.wav", row["generator"])
    # NumPy versions can round the RMS reduction differently on identical samples.
    rms_matches = isclose(stored_metrics.pop("rms"), decoded_metrics.pop("rms"), rel_tol=1e-15)
    need(stored_metrics == decoded_metrics and rms_matches,
         "Synthesized WAV contents differ from saved metadata.")
    return metadata


def proposed_replacement(assignment):
    path = PACKAGE / "reserve_activation.json"
    if not path.exists():
        return None
    activation = load(path)
    failed = next(row for row in assignment["slots"] if row["sentence_id"] == activation["failed_sentence_id"])
    reserve = assignment["reserve"]
    need(failed["generator"] == activation["generator"] and failed["voice"] == activation["voice"]
         and reserve["sentence_id"] == activation["reserve_sentence_id"], "Reserve activation differs from frozen slots.")
    return {**reserve, "generator": failed["generator"], "voice": failed["voice"],
            "generation_seed": reserve["generation_seeds"][failed["generator"]]}


def generate(engine, reserve_only):
    assignment, assignment_hash = frozen_assignment()
    real_status = {row["sentence_id"]: row for row in load(PACKAGE / "real_preflight.json")}
    replacement = proposed_replacement(assignment)
    targets = ([replacement] if reserve_only else [row for row in assignment["slots"] if row["generator"] == engine])
    need(all(row and row["generator"] == engine for row in targets), "Unapproved reserve generation.")
    events_path = PACKAGE / f"{engine}.events.jsonl"
    events = read_lines(events_path) if events_path.exists() else []
    for entry in events:
        need(entry["assignment_sha256"] == assignment_hash, "Generation journal belongs to a different assignment.")
    started = defaultdict(set)
    resolved = defaultdict(set)
    terminal = set()
    for entry in events:
        key = entry.get("sentence_id")
        if entry["event"] == "attempt_started":
            started[key].add(entry["attempt"])
        elif entry["event"] in {"verified", "attempt_failed", "recovered_verified"}:
            resolved[key].add(entry["attempt"])
        elif entry["event"] == "terminal_failure":
            terminal.add(key)
    output = PACKAGE / "clips"
    output.mkdir(exist_ok=True)
    synthesize = None
    with TemporaryDirectory(dir=PACKAGE, prefix="synthesis_") as scratch:
        scratch = Path(scratch)
        for row in targets:
            key = row["sentence_id"]
            fields = {"sentence_id": key, "assignment_sha256": assignment_hash}
            destination = output / key
            if destination.exists():
                saved = verify_clip(row, assignment_hash)
                if saved["attempt"] not in resolved[key]:
                    log(engine, "recovered_verified", attempt=saved["attempt"], sha256=saved["waveform"]["sha256"], **fields)
                continue
            if key in terminal:
                continue
            need(sha256_file(ROOT / row["real_audio_path"]) == row["real_sha256"], "Frozen real audio changed.")
            if "error" in real_status[key]:
                log(engine, "terminal_failure", message=real_status[key]["error"], stage="real_preflight", **fields)
                continue
            for attempt in sorted(started[key] - resolved[key]):
                log(engine, "attempt_failed", attempt=attempt, message="Interrupted before an outcome was saved.", **fields)
            for attempt in range(len(started[key]) + 1, RETRY["maximum_attempts_per_id"] + 1):
                if synthesize is None:
                    print(f"{engine}: loading the pinned local pipeline.", flush=True)
                    synthesize = generator(engine, assignment["models"][engine], scratch)
                log(engine, "attempt_started", attempt=attempt, **fields)
                try:
                    rate, samples, elapsed = synthesize(row)
                    need(samples.ndim == 1 and samples.dtype == np.float32, "Synthesizer did not return mono float32.")
                    with TemporaryDirectory(dir=output, prefix="incomplete_") as directory:
                        staged = Path(directory) / "clip"
                        staged.mkdir()
                        wav = staged / "audio.wav"
                        sf.write(wav, samples, rate, format="WAV", subtype="FLOAT")
                        metrics = waveform_metrics(wav, engine, expected=samples)
                        write_file(staged / "metadata.json", json_bytes({
                            **identity(row, assignment_hash), "attempt": attempt,
                            "generation_seconds": elapsed, "waveform": metrics,
                        }))
                        staged.rename(destination)
                except (OSError, RuntimeError, ValueError) as error:
                    log(engine, "attempt_failed", attempt=attempt, message=str(error), **fields)
                    continue
                log(engine, "verified", attempt=attempt, sha256=metrics["sha256"], **fields)
                break
            if not destination.exists():
                log(engine, "terminal_failure", stage="synthesis", message="Technical attempts exhausted.", **fields)
    print(f"{engine}: finished processing {len(targets)} assigned slot(s).", flush=True)


def activate_reserve():
    assignment, assignment_hash = frozen_assignment()
    terminal_ids = set()
    for engine in ENGINES:
        path = PACKAGE / f"{engine}.events.jsonl"
        if path.exists():
            terminal_ids.update(event["sentence_id"] for event in read_lines(path) if event["event"] == "terminal_failure")
    missing = [row for row in assignment["slots"] if not (PACKAGE / "clips" / row["sentence_id"]).exists()]
    if not missing:
        return
    if len(missing) != 1 or missing[0]["sentence_id"] not in terminal_ids:
        write_json(PACKAGE / "incomplete_report.json", {
            "status": "incomplete", "assignment_sha256": assignment_hash,
            "missing_sentence_ids": [row["sentence_id"] for row in missing], "terminal_failures": sorted(terminal_ids),
            "reserve_activated": False, "test_inference_runs": 0,
        })
        raise ValueError(f"{len(missing)} slots are missing; reserve rule is not satisfied.")
    failed = missing[0]
    reserve = assignment["reserve"]
    preflight = {row["sentence_id"]: row for row in load(PACKAGE / "real_preflight.json")}
    need("metrics" in preflight[reserve["sentence_id"]], "The reserve real recording did not pass quality checks.")
    write_file(PACKAGE / "reserve_activation.json", json_bytes({
        "assignment_sha256": assignment_hash, "failed_sentence_id": failed["sentence_id"],
        "reserve_sentence_id": reserve["sentence_id"], "generator": failed["generator"], "voice": failed["voice"],
    }))
    print(f"Reserve activated for {failed['generator']} slot {failed['sentence_id']}.", flush=True)


def distributions(rows):
    result = {}
    for engine in ENGINES:
        group = [row for row in rows if row["generator"] == engine]
        speakers = Counter(row["speaker_id"] for row in group)
        result[engine] = {
            "pairs": len(group), "voices": dict(sorted(Counter(row["voice"] for row in group).items())),
            "unique_speakers": len(speakers), "clips_per_speaker_histogram": dict(sorted(Counter(speakers.values()).items())),
            "per_speaker_counts": dict(sorted(speakers.items())),
            "word_count_histogram": dict(sorted(Counter(row["word_count"] for row in group).items())),
        }
    return result


def audit():
    assignment, assignment_hash = frozen_assignment()
    replacement = proposed_replacement(assignment)
    activation = load(PACKAGE / "reserve_activation.json") if replacement else None
    rows = [replacement if activation and row["sentence_id"] == activation["failed_sentence_id"] else row
            for row in assignment["slots"]]
    real_inventory = {row["sentence_id"]: row for row in load(PACKAGE / "real_preflight.json")}
    freeze = load(PACKAGE / "evaluation_lock.json")
    for pair in freeze["seeds"]:
        for arm in pair["arms"].values():
            need(sha256_file(ROOT / arm["checkpoint"]) == arm["checkpoint_sha256"]
                 and float.fromhex(arm["frozen_test_threshold_binary64_hex"]) == arm["frozen_test_threshold"],
                 "A frozen checkpoint or threshold differs.")
    need(len(rows) == len({row["sentence_id"] for row in rows}) == len({row["normalized_text"] for row in rows}) == 174
         and Counter(row["generator"] for row in rows) == dict.fromkeys(ENGINES, 58), "Final pairs differ from the quotas.")
    final_rows = []
    for row in rows:
        key = row["sentence_id"]
        need(row["text_sha256"] == sha256(row["sentence"].encode("utf-8")).hexdigest()
             and normalized_text(row["sentence"]) == row["normalized_text"], "Original sentence metadata changed.")
        real_metrics = waveform_metrics(ROOT / row["real_audio_path"])
        need(real_metrics == real_inventory[key]["metrics"] and real_metrics["sha256"] == row["real_sha256"],
             "Real recording differs from preflight.")
        synthetic = verify_clip(row, assignment_hash)
        folder = PACKAGE / "clips" / key
        final_rows.append({
            **{name: row[name] for name in ("sentence_id", "sentence", "normalized_text", "text_sha256", "speaker_id",
                                           "word_count", "generator", "voice", "generation_seed", "split")},
            "historical_exposure": {"sentence": "none in audited experiments", "speaker": "earlier test only"},
            "real": {"path": row["real_audio_path"], **real_metrics},
            "synthetic": {"path": relative(folder / "audio.wav"), "metadata": relative(folder / "metadata.json"),
                          **synthetic["waveform"]},
        })
    relative_output = PACKAGE / "test_pairs.jsonl"
    write_file(relative_output, b"".join((json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n").encode()
                                       for row in final_rows))
    events = [event for engine in ENGINES for event in read_lines(PACKAGE / f"{engine}.events.jsonl")]
    failures = [event for event in events if event["event"] in {"attempt_failed", "terminal_failure"}]
    need(len({row["real"]["sha256"] for row in final_rows}) == len({row["synthetic"]["sha256"] for row in final_rows}) == 174,
         "Duplicate audio contents in the final pairs.")
    result = {
        "status": "technically_verified_awaiting_review", "pairs": 174, "clips": 348,
        "original_recordings_preserved": True, "pronunciation_review": "pending author review",
        "assignment_sha256": assignment_hash, "final_manifest": relative(relative_output),
        "final_manifest_sha256": sha256_file(relative_output), "evaluation_lock_sha256": assignment["evaluation_lock_sha256"],
        "distribution": distributions(rows), "reserved_sentence_id": assignment["reserve"]["sentence_id"],
        "reserve_activation": activation, "failures": failures, "historical_speaker_exposure": "Earlier test only",
        "test_inference_runs": 0, "paid_api_requests": 0,
    }
    write_file(PACKAGE / "verification.json", json_bytes(result))
    print(f"Verified the frozen 174 pairs: {result['final_manifest_sha256']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "generate", "activate-reserve", "audit"))
    parser.add_argument("--engine", choices=ENGINES)
    parser.add_argument("--reserve-only", action="store_true")
    args = parser.parse_args()
    if args.phase == "generate" and not args.engine:
        parser.error("Generate requires an engine.")
    PACKAGE.mkdir(parents=True, exist_ok=True)
    with (PACKAGE / ".lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        if args.phase == "prepare":
            prepare()
        elif args.phase == "generate":
            generate(args.engine, args.reserve_only)
        elif args.phase == "activate-reserve":
            activate_reserve()
        else:
            audit()


if __name__ == "__main__":
    main()
