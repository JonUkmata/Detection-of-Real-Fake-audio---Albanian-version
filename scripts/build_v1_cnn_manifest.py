"""Join the verified v1 synthetic batches with the original Common Voice clips."""

from collections import Counter
import hashlib
import json
from pathlib import Path

from scripts.audio_features import HOP_LENGTH, SAMPLE_RATE
from scripts.baseline_cnn import PROJECT_ROOT

import soundfile as sf


OUTPUT = Path("data/interim/v1_cnn_001")
MANIFEST = OUTPUT / "audio_manifest.jsonl"
AUDIT = OUTPUT / "manifest_audit.json"
V1 = "data/manifests/final_split_5000_v1.jsonl"
V1_HASH = "97c66b7755eef65b8ad4b5b9865c68c270de786f63e475b4b927204ecff7e896"
ALLOCATIONS = "data/interim/generator_assignment_v1"
BATCHES = {
    "MMS-TTS": (
        "mms_tts", "9e1eeed234f2383ffc10d8cdf5a8e827da95129005cf6708eef22f6b5316ef20",
        "data/interim/mms_tts_train_validation_001/manifest.jsonl",
        "8cc409fea43320b24c8964663aefed3f597175f5708f647326dca1014fa69a58",
    ),
    "CosyVoice3": (
        "cosyvoice3", "38b8377ec638a93e3b4e2019385295e4e1bba238735b9927d1537b5426a41654",
        "data/interim/cosyvoice3_colab_batch_001/final_report.json",
        "2ede8d910068cc6ae975b5804d5c7c1061bef1c8212f2573b210edb8472eea6d",
    ),
    "Llafazani": (
        "llafazani", "441185f10a3a9d10956d4c5964cbfde98363abed5b475d590fe16105c5e424d3",
        "data/interim/llafazani_train_validation_001/verification.jsonl",
        "f77a8e0bdf4bd0f34ccda6985495d57c204b84c4a6b0b8663a8105a3da9ccfe0",
    ),
}
LLA_VOICES = "data/interim/llafazani_train_validation_001/voice_assignment.jsonl"
LLA_VOICES_HASH = "10ec4c705a109e03ba985113d7d0435fab66b59f1497cb0fb60259629673ec47"
QUOTA = {"train": 1200, "validation": 150}


def sha256_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_file(path, content, *, replace=False):
    if path.exists() and not replace:
        if path.read_bytes() != content:
            raise ValueError(f"Existing manifest differs: {path}")
        return
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("xb") as stream:
        stream.write(content)
    temporary.replace(path)


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")


def index_rows(rows, name, issues):
    index = {}
    for row in rows:
        key = row["sentence_id"]
        if key in index:
            issues.append({"source": name, "sentence_id": key, "issue": "duplicate ID"})
        index[key] = row
    return index


def audio_info(root, relative, *, synthetic=False):
    path = Path(relative)
    resolved = (root / path).resolve(strict=True)
    if path.is_absolute() or path.anchor or ".." in path.parts or not resolved.is_relative_to(root):
        raise ValueError(f"Audio path is outside the project: {relative}")
    prefix = root / ("data/interim" if synthetic else "data/raw/common_voice_27_sq/clips")
    if not resolved.is_relative_to(prefix) or path.suffix.lower() != (".wav" if synthetic else ".mp3"):
        raise ValueError(f"Unexpected audio location or extension: {relative}")
    info = sf.info(resolved)
    if min(info.frames, info.channels, info.samplerate) < 1:
        raise ValueError(f"Invalid audio header: {relative}")
    if synthetic and (info.format, info.subtype, info.channels) != ("WAV", "FLOAT", 1):
        raise ValueError(f"Unexpected synthetic WAV format: {relative}")
    resampled_frames = (info.frames * SAMPLE_RATE + info.samplerate - 1) // info.samplerate
    return {
        "sha256": sha256_file(resolved),
        "source_frames": info.frames, "source_sample_rate": info.samplerate,
        "mel_frames": 1 + resampled_frames // HOP_LENGTH,
    }


def check_identity(source, row, expected, llafazani_voice=None):
    if row["split"] != expected["split"]:
        raise ValueError("synthetic split differs from the allocation")
    if source == "Llafazani":
        if (row["text_sha256"] != hashlib.sha256(expected["sentence"].encode("utf-8")).hexdigest()
                or llafazani_voice != row["voice"] or row["status"] not in ("generated", "reused")):
            raise ValueError("Llafazani text, voice, or verification status differs")
    elif row["text"] != expected["sentence"]:
        raise ValueError("synthetic original text differs from the allocation")
    if source == "MMS-TTS" and row["status"] not in ("generated", "reused"):
        raise ValueError("MMS-TTS WAV has no verified status")


def build(root=PROJECT_ROOT):
    root = root.resolve()
    (root / OUTPUT).mkdir(parents=True, exist_ok=True)
    issues, inputs = [], {}

    def read(relative, expected_hash, *, jsonl=True):
        try:
            content = (root / relative).read_bytes()
            digest = hashlib.sha256(content).hexdigest()
            inputs[relative] = digest
            if digest != expected_hash:
                issues.append({"source": relative, "issue": "input SHA-256 mismatch",
                               "expected": expected_hash, "actual": digest})
            return [json.loads(line) for line in content.splitlines()] if jsonl else json.loads(content)
        except (ValueError, OSError) as error:
            issues.append({"source": relative, "issue": str(error)})
            return [] if jsonl else {}

    final = index_rows(
        (row for row in read(V1, V1_HASH) if row["split"] in QUOTA), V1, issues
    )
    voices = index_rows(read(LLA_VOICES, LLA_VOICES_HASH), LLA_VOICES, issues)
    manifest = []
    seen = {field: {} for field in ("sentence_id", "normalized_text", "path", "speaker_id")}
    allocations = {}

    for source, (stem, assignment_hash, report_path, report_hash) in BATCHES.items():
        assignment_path = f"{ALLOCATIONS}/{stem}_train_validation.jsonl"
        assigned = index_rows(read(assignment_path, assignment_hash), assignment_path, issues)
        report = read(report_path, report_hash, jsonl=source != "CosyVoice3")
        if source == "CosyVoice3":
            if (report.get("status") != "complete" or report.get("verified") != 1350
                    or report.get("missing_ids") != []):
                issues.append({"source": report_path, "issue": "CosyVoice3 final audit is incomplete"})
            report = report.get("samples", [])
        synthetic = index_rows(report, report_path, issues)
        for key in sorted(assigned.keys() ^ synthetic.keys()):
            issues.append({"source": source, "sentence_id": key,
                           "issue": "missing synthetic row" if key in assigned else "unexpected synthetic row"})
        counts = Counter(row["split"] for row in assigned.values())
        if counts != QUOTA:
            issues.append({"source": assignment_path, "issue": "incorrect split counts", "counts": counts})
        for key, row in assigned.items():
            try:
                if row["generator"] != source or row["split"] not in QUOTA:
                    raise ValueError("invalid allocation generator or split")
                for field in ("sentence", "normalized_text", "split", "real_audio_path", "speaker_id"):
                    if row[field] != final[key][field]:
                        raise ValueError(f"{field} differs from the pinned v1 manifest")
                for field in ("sentence_id", "normalized_text", "speaker_id"):
                    value = row[field]
                    previous = seen[field].setdefault(value, (key, row["split"]))
                    if previous[1] != row["split"] or (field == "normalized_text" and previous[0] != key):
                        raise ValueError(f"shared {field} with {previous[0]}")
                if allocations.setdefault(key, source) != source:
                    raise ValueError("ID allocated to multiple generators")
                if key not in synthetic:
                    continue
                sample = synthetic[key]
                voice = None
                if source == "Llafazani":
                    voice_row = voices[key]
                    if any(voice_row[field] != row[field] for field in ("sentence", "split")):
                        raise ValueError("Llafazani voice assignment differs")
                    voice = voice_row["voice"]
                check_identity(source, sample, row, voice)
                pair = []
                for audio_source, path in (("Common Voice", row["real_audio_path"]), (source, sample["path"])):
                    is_synthetic = audio_source == source
                    metrics = audio_info(root, path, synthetic=is_synthetic)
                    if is_synthetic and (sample["sha256"] != metrics["sha256"]
                                         or sample["frames"] != metrics["source_frames"]):
                        raise ValueError(f"verified WAV hash or frame count differs: {path}")
                    if path in seen["path"]:
                        raise ValueError(f"audio path shared with {seen['path'][path]}: {path}")
                    seen["path"][path] = key
                    pair.append({
                        "sentence_id": key, "text_id": key, "text": row["sentence"],
                        "normalized_text": row["normalized_text"], "split": row["split"],
                        "speaker_id": row["speaker_id"], "pair_generator": source,
                        "source": audio_source, "label": "AI" if is_synthetic else "njeri",
                        "path": path, **metrics,
                    })
                manifest.extend(pair)
            except (KeyError, ValueError, OSError, RuntimeError) as error:
                issues.append({"source": source, "sentence_id": key, "issue": str(error)})

    manifest.sort(key=lambda row: (row["split"], row["sentence_id"], row["label"] == "AI"))
    split_counts = {split: Counter(row["source"] for row in manifest if row["split"] == split)
                    for split in QUOTA}
    for split, quota in QUOTA.items():
        if split_counts[split] != {"Common Voice": 3 * quota, **dict.fromkeys(BATCHES, quota)}:
            issues.append({"source": split, "issue": "combined source counts differ", "counts": split_counts[split]})
    content = b"".join((json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8") for row in manifest)
    audit = {
        "status": "failed" if issues else "verified", "inputs_sha256": inputs, "mismatches": issues,
        "counts": split_counts, "manifest_sha256": None if issues else hashlib.sha256(content).hexdigest(),
        "max_mel_frames": max((row["mel_frames"] for row in manifest), default=0),
        "above_baseline_padding": [{key: row[key] for key in ("sentence_id", "split", "source", "mel_frames")}
                                   for row in manifest if row["mel_frames"] > 1301],
    }
    if not issues:
        write_file(root / MANIFEST, content)
    write_file(root / AUDIT, json_bytes(audit), replace=True)
    if issues:
        for issue in issues:
            print(json.dumps(issue, ensure_ascii=True), flush=True)
        raise ValueError(f"{len(issues)} manifest mismatches recorded in {AUDIT}.")
    print(json.dumps({key: audit[key] for key in ("counts", "manifest_sha256", "max_mel_frames")},
                     ensure_ascii=True), flush=True)
    return audit


if __name__ == "__main__":
    build()
