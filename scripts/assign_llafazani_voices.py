"""Freeze Llafazani train/validation voices from the approved local list."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import re
from zipfile import ZipFile


SOURCE = Path("data/interim/generator_assignment_v1/llafazani_train_validation.jsonl")
OUTPUT = Path("data/interim/llafazani_train_validation_001")
PILOT_WAVS = Path("data/interim/llafazani_listening_review")
SOURCE_SHA256 = "441185f10a3a9d10956d4c5964cbfde98363abed5b475d590fe16105c5e424d3"
REVIEW_ZIP_SHA256 = "2a24887c907a2b3951a4a3fc008e663638606f7e3e5f27a75de213b3b08b2010"
SEED = 42
QUOTA = {"train": 600, "validation": 75}


def read_pilot_review(archive_path: Path, local_dir: Path) -> dict:
    """Check candidate bytes and labels against the pinned listening archive."""
    if sha256(archive_path.read_bytes()).hexdigest() != REVIEW_ZIP_SHA256:
        raise ValueError("Listening archive SHA-256 mismatch")
    with ZipFile(archive_path) as archive:
        manifest = re.search(
            rb'<script id="clips" type="application/json">(.*?)</script>',
            archive.read("index.html"),
            re.DOTALL,
        )
        if manifest is None:
            raise ValueError("Listening archive has no clip list")
        clips = json.loads(manifest[1])
        if Counter(clip["voice"] for clip in clips) != {"agon": 25, "dardan": 25}:
            raise ValueError("Unexpected pilot voice counts")
        pilot = {}
        for index, clip in enumerate(clips, start=1):
            pilot_id = clip["pilot_id"]
            expected = f'wav/{index:02}_{pilot_id}_{clip["voice"]}.wav'
            if clip["file"] != expected or pilot_id in pilot:
                raise ValueError(f"Invalid pilot manifest entry: {pilot_id}")
            digest = sha256(archive.read(expected)).hexdigest()
            if sha256((local_dir / expected).read_bytes()).hexdigest() != digest:
                raise ValueError(f"Local pilot WAV differs from listening archive: {pilot_id}")
            pilot[pilot_id] = {**clip, "sha256": digest}
    return pilot


def assign_voices(rows: list[dict], pilot: dict) -> list[dict]:
    """Balance exact word counts and minimize the total word difference."""
    if Counter(row["split"] for row in rows) != {
        split: 2 * quota for split, quota in QUOTA.items()
    }:
        raise ValueError("Unexpected source split counts")
    for key in ("sentence_id", "normalized_text"):
        if len({row[key] for row in rows}) != len(rows):
            raise ValueError(f"Duplicate {key}")
    pilot_ids = [row["llafazani_pilot_id"] for row in rows if row["llafazani_pilot_id"]]
    if len(pilot_ids) != len(pilot) or set(pilot_ids) != set(pilot):
        raise ValueError("Source pilot IDs do not match the listening archive")

    groups = defaultdict(list)
    for row in rows:
        split, length = row["split"], row["word_count"]
        if row["generator"] != "Llafazani" or length != len(row["sentence"].split()):
            raise ValueError(f'Invalid source row: {row["sentence_id"]}')
        pilot_id = row["llafazani_pilot_id"]
        if pilot_id and (split != "train" or row["sentence"] != pilot[pilot_id]["text"]):
            raise ValueError(f"Pilot text or split disagrees: {pilot_id}")
        groups[split, length].append(row)

    voices = {}
    for split, quota in QUOTA.items():
        buckets = {length: group for (name, length), group in groups.items() if name == split}
        agon_counts = {length: len(group) // 2 for length, group in buckets.items()}
        odd_lengths = sorted(length for length, group in buckets.items() if len(group) % 2)
        words = sum(length * len(group) for length, group in buckets.items())
        agon_words = sum(length * total for length, total in agon_counts.items())
        # Each odd bucket has one extra row. Plan which voice gets each extra.
        extra_agon = min(
            combinations(odd_lengths, quota - sum(agon_counts.values())),
            key=lambda choice: (
                abs(2 * (agon_words + sum(choice)) - words),
                sha256(f"{SEED}|{split}|{choice}".encode("utf-8")).digest(),
            ),
        )
        for length, group in sorted(buckets.items()):
            reserved = Counter()
            remaining = []
            for row in group:
                pilot_id = row["llafazani_pilot_id"]
                if pilot_id:
                    voice = pilot[pilot_id]["voice"].capitalize()
                    reserved[voice] += 1
                    voices[row["sentence_id"]] = voice
                else:
                    remaining.append(row["sentence_id"])

            agon_remaining = agon_counts[length] + (length in extra_agon) - reserved["Agon"]
            if not 0 <= agon_remaining <= len(remaining):
                raise ValueError(f"Pilot reservations prevent balance at {split}/{length}")
            remaining.sort(key=lambda item: (sha256(f"{SEED}|{split}|{item}".encode()).digest(), item))
            for index, sentence_id in enumerate(remaining):
                voices[sentence_id] = "Agon" if index < agon_remaining else "Dardan"

    return [{**row, "voice": voices[row["sentence_id"]]} for row in rows]


def save_frozen(path: Path, data: bytes) -> None:
    """Accept an identical rerun and report divergence without replacing a plan."""
    try:
        with path.open("xb") as output:
            output.write(data)
    except FileExistsError:
        if path.read_bytes() != data:
            raise ValueError(f"Existing record differs: {path}") from None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review-zip", required=True, type=Path)
    args = parser.parse_args()
    source = SOURCE.read_bytes()
    if sha256(source).hexdigest() != SOURCE_SHA256:
        raise ValueError("Approved list SHA-256 mismatch")
    pilot = read_pilot_review(args.review_zip, PILOT_WAVS)
    rows = assign_voices([json.loads(line) for line in source.splitlines()], pilot)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    assignment = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode("utf-8")
    save_frozen(OUTPUT / "voice_assignment.jsonl", assignment)
    audit = {
        "source": SOURCE.as_posix(),
        "source_sha256": SOURCE_SHA256,
        "assignment_sha256": sha256(assignment).hexdigest(),
        "seed": SEED,
        "review_zip_sha256": REVIEW_ZIP_SHA256,
        "pilot_review_wavs": pilot,
        "pilot_synthesis_provenance": "pending",
        "balance": {},
    }
    for split in QUOTA:
        audit["balance"][split] = {}
        for voice in ("Agon", "Dardan"):
            lengths = Counter(
                row["word_count"] for row in rows
                if row["split"] == split and row["voice"] == voice
            )
            audit["balance"][split][voice] = {
                "clips": lengths.total(),
                "total_words": sum(length * count for length, count in lengths.items()),
                "counts_by_word_length": dict(sorted(lengths.items())),
            }
    save_frozen(
        OUTPUT / "assignment_audit.json",
        (json.dumps(audit, ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
    )
    print(audit["assignment_sha256"])
    print(json.dumps(audit["balance"], indent=2))


if __name__ == "__main__":
    main()
