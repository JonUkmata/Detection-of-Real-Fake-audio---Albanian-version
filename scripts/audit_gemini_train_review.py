"""Audit Gemini train provenance and build a reproducible listening sample."""
from collections import Counter
import json
from pathlib import Path, PurePosixPath
import random

from scripts.audit_common_voice import normalized_text, read_tsv, sha256
from scripts.run_gemini_train_batch import (
    ALL_VOICES, Batch, JOINED, MANIFEST, MANIFEST_SHA256, NEW_VOICES, OUTPUT,
    ROOT, SOURCES, atomic_write, digest, json_bytes, pinned_bytes, read_json, verify_wav,
)

REVIEW = OUTPUT / "listening_review_001"
MANIFEST_HASH = "970893491890ac7e9c961ef47ee3dede642a09df9ff886e0d0ffd184c7cf01e4"
CONFIG_HASH = "1cb76f04bf703f7959fc0e0e97cbf896d3cdbcfd7bddab6e6b06b1a0cc538f06"
CV = ROOT / "data/raw/common_voice_27_sq"
JOINED_PATH = ROOT / JOINED
ASSIGNMENTS = ROOT / "data/interim/generator_assignment_v1"
GENERATOR_FILES = {
    "CosyVoice3": "cosyvoice3_train_validation.jsonl",
    "Llafazani": "llafazani_train_validation.jsonl",
    "MMS-TTS": "mms_tts_train_validation.jsonl",
}
SEED = 42


def jsonl(raw):
    return [json.loads(line) for line in raw.splitlines() if line.strip()]


def real_id(path):
    return PurePosixPath(path).stem


def overlap(rows, excluded):
    """Return Gemini sentence IDs for each match in an excluded manifest."""
    fields = {
        "sentence_id": lambda row: row["sentence_id"],
        "normalized_text": lambda row: normalized_text(row.get("sentence", row.get("text"))),
        "real_clip_id": lambda row: real_id(row["real_audio_path"]),
    }
    hits = {}
    for name, extract in fields.items():
        excluded_values = {extract(row) for row in excluded}
        hits[name] = sorted(row["sentence_id"] for row in rows if extract(row) in excluded_values)
    return hits


def audit(batch):
    v1 = jsonl(pinned_bytes(MANIFEST, MANIFEST_SHA256))
    joined = jsonl(pinned_bytes(JOINED_PATH, SOURCES[JOINED]))
    rows = batch.rows
    expected_split_counts = {"train": 4000, "validation": 500, "test": 500}
    if Counter(row["split"] for row in v1) != expected_split_counts:
        raise ValueError("Unexpected split counts in v1")
    if len(rows) != 1350 or len({row["id"] for row in rows}) != 1350:
        raise ValueError("Expected 1350 unique Gemini IDs")

    parents = {row["sentence_id"]: row for row in v1 if row["split"] == "train"}
    valid = {}
    _, cv_rows = read_tsv(CV / "validated.tsv")
    for row in cv_rows:
        valid.setdefault(row["path"], []).append(row)
    real_rows = {row["sentence_id"]: row for row in joined if row["split"] == "train" and row["label"] == "njeri"}
    generated = {row["sentence_id"]: row for row in joined if row["split"] == "train" and row["label"] == "AI"}
    if len(real_rows) != 3600 or generated.keys() != real_rows.keys():
        raise ValueError("Joined train does not contain 3600 distinct real–AI pairs")
    assignment_rows = [(generator, row) for generator, name in GENERATOR_FILES.items()
                       for row in jsonl((ASSIGNMENTS / name).read_bytes())]
    assigned_train = {row["sentence_id"]: generator for generator, row in assignment_rows if row["split"] == "train"}
    assignment_validation = [row for _, row in assignment_rows if row["split"] == "validation"]
    if assigned_train != {sentence: row["source"] for sentence, row in generated.items()}:
        raise ValueError("Train assignments differ from the verified joined manifest")
    if len(assignment_validation) != 450 or {row["sentence_id"] for row in assignment_validation} != {
            row["sentence_id"] for row in joined if row["split"] == "validation"}:
        raise ValueError("Generator validation differs from the verified joined manifest")

    overlaps = {split: overlap(rows, [row for row in v1 if row["split"] == split])
                for split in ("validation", "test")}
    overlaps["generator_validation"] = overlap(rows, assignment_validation)
    bad_ids = {sentence for group in overlaps.values() for ids in group.values() for sentence in ids}
    links = []
    for row in rows:
        sentence = row["sentence_id"]
        parent = parents.get(sentence, {})
        path = row["real_audio_path"]
        raw = [item for item in valid.get(PurePosixPath(path).name, [])
               if (item["sentence_id"], item["sentence"], item["client_id"]) ==
                  (sentence, row["text"], row["speaker_id"])]
        real = (ROOT / path).resolve()
        issues = []
        if (row["id"] != sentence or row["split"] != "train" or
                (row["text"], normalized_text(row["text"]), row["normalized_text"], path, row["speaker_id"]) !=
                (parent.get("sentence"), parent.get("normalized_text"), parent.get("normalized_text"),
                 parent.get("real_audio_path"), parent.get("speaker_id"))):
            issues.append("v1 train identity mismatch")
        if len(raw) != 1:
            issues.append("Common Voice validated.tsv identity mismatch")
        real_hash = None
        if real.parent == (CV / "clips").resolve() and real.is_file() and real.stat().st_size > 0:
            real_hash = sha256(real)
        else:
            issues.append("Common Voice audio missing or outside clips directory")
        existing = generated.get(sentence)
        source = existing["source"] if existing else None
        if source != row.get("existing_generator"):
            issues.append("existing generator differs")
        if existing:
            joined_real = real_rows[sentence]
            for joined_row in (joined_real, existing):
                if (joined_row["text"], joined_row["normalized_text"], joined_row["speaker_id"]) != (
                        row["text"], row["normalized_text"], row["speaker_id"]):
                    issues.append("joined train identity mismatch")
            if (joined_real["path"], joined_real["sha256"]) != (path, real_hash):
                issues.append("joined real path or SHA-256 differs")
        if sentence in bad_ids:
            issues.append("overlap with an excluded split")
        published = batch.completed.get(sentence)
        if not published:
            issues.append("no verified Gemini WAV")
        links.append({
            "sentence_id": sentence, "normalized_text": row["normalized_text"], "real_clip_id": real_id(path),
            "real_audio_path": path, "real_sha256": real_hash, "existing_generator": source,
            "synthetic_variants": ["Gemini"] + ([source] if source else []),
            "real_count": 1, "gemini_audio": published["audio"] if published else None,
            "gemini_sha256": published["sha256"] if published else None,
            "issues": issues,
        })
    real_counts = Counter(row["real_clip_id"] for row in links)
    counts = Counter(row["existing_generator"] or "unpaired" for row in links)
    expanded_real = {real_id(row["path"]) for row in real_rows.values()} | set(real_counts)
    report = {
        "gemini_manifest_sha256": batch.manifest_sha256, "v1_manifest_sha256": MANIFEST_SHA256,
        "joined_manifest_sha256": SOURCES[JOINED], "common_voice_validated_tsv_sha256": sha256(CV / "validated.tsv"),
        "v1_split_sizes": expected_split_counts, "generator_validation_size": len(assignment_validation),
        "clips_audited": len(links), "verified_gemini_wavs": len(batch.completed),
        "passing_clips": sum(not row["issues"] for row in links),
        "distinct_normalized_texts": len({row["normalized_text"] for row in links}),
        "distinct_real_clip_ids": len(real_counts),
        "duplicate_real_clip_ids": sorted(key for key, count in real_counts.items() if count > 1),
        "distinct_real_audio_bytes": len({row["real_sha256"] for row in links if row["real_sha256"]}),
        "overlap_ids": overlaps, "previous_synthetic_by_generator": dict(counts),
        "real_clips_with_two_synthetic_variants": sum(bool(row["existing_generator"]) for row in links),
        "combined_train_distinct_real_clips": len(expanded_real), "combined_train_synthetic_clips": 3600 + len(links),
        "real_deduplication_key": "real_clip_id", "issues": [row for row in links if row["issues"]],
    }
    return report, links


def sample_clips(verified, seed=SEED):
    rng = random.Random(seed)
    voices = sorted(ALL_VOICES)
    rng.shuffle(voices)
    if Counter(row["voice"] for row in verified.values()) != dict.fromkeys(voices, 45):
        raise ValueError("Expected 45 verified clips per voice")
    selected = []
    for index, voice in enumerate(voices):
        group = sorted((row for row in verified.values() if row["voice"] == voice),
                       key=lambda row: (row["frames"], row["id"]))
        third = index // 10
        row = rng.choice(group[third * 15:(third + 1) * 15])
        selected.append({**row, "duration_third": ("short", "middle", "long")[third],
                         "new_voice": voice in NEW_VOICES})
    return sorted(selected, key=lambda row: (row["frames"], row["voice"]))


def write_review(batch):
    audio = REVIEW / "audio"
    audio.mkdir(exist_ok=True)
    groups = []
    for row in sample_clips(batch.completed):
        source = OUTPUT / row["audio"]
        local = audio / f"{row['id']}.wav"
        if not local.exists():
            atomic_write(local, source.read_bytes())
        if sha256(local) != row["sha256"]:
            raise ValueError(f"Review WAV does not match the verified batch: {row['id']}")
        clip = {name: row[name] for name in ("id", "voice", "sha256", "new_voice", "duration_seconds", "duration_third")}
        groups.append({"id": row["id"], "text": row["text"],
                       "clips": [{**clip, "audio": local.relative_to(REVIEW).as_posix()}]})
    data = {
        "title": "Gemini TTS · Dëgjimi i 30 zërave", "single_clip": True, "binary_match": True,
        "export_name": "gemini-train-30-zera-vleresime.csv", "seed": SEED, "ratings": {},
        "batch_manifest_sha256": batch.manifest_sha256, "config_sha256": digest(json_bytes(groups)),
        "sentences": groups,
    }
    atomic_write(REVIEW / "sample.json", json_bytes(data))
    template = Path(__file__).with_name("gemini_multivoice_review.html").read_text(encoding="utf-8")
    html = template.replace("__PILOT_DATA__", json.dumps(data, ensure_ascii=False).replace("<", "\\u003c"))
    atomic_write(REVIEW / "review.html", html.encode())


def main():
    raw = pinned_bytes(OUTPUT / "manifest.jsonl", MANIFEST_HASH)
    config = json.loads(pinned_bytes(OUTPUT / "configuration.json", CONFIG_HASH))
    batch = Batch(OUTPUT, jsonl(raw), config, verify_wav)
    REVIEW.mkdir(exist_ok=True)
    report, links = audit(batch)
    atomic_write(REVIEW / "audit_report.json", json_bytes(report))
    atomic_write(REVIEW / "real_synthetic_links.jsonl", b"".join(
        (json.dumps(row, ensure_ascii=False) + "\n").encode() for row in links))
    print(json.dumps({key: value for key, value in report.items() if key != "issues"}, ensure_ascii=True))
    if (report["passing_clips"] != 1350 or report["distinct_real_clip_ids"] != 1350
            or report["distinct_normalized_texts"] != 1350):
        raise SystemExit("Audit failed. See audit_report.json for affected IDs.")
    write_review(batch)
    print("Listening page ready:", REVIEW / "review.html")


if __name__ == "__main__":
    main()
