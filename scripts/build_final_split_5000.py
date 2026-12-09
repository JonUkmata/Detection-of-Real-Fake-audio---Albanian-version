"""Reproduce or verify the final 5,000-sentence manifest, version 1."""

import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

from scripts.audit_common_voice import discover_root, normalized_text, read_tsv, sha256
from scripts.audit_real_pilot_audio import duration_seconds
from scripts.cosyvoice3_listening_review import load_batch, read_csv


ROOT = Path(__file__).resolve().parents[1]
INTERIM = ROOT / "data/interim"
OUTPUT = ROOT / "data/manifests/final_split_5000_v1.jsonl"
PROVISIONAL = INTERIM / "provisional_split_1500_001/manifest.jsonl"
PROVISIONAL_SHA256 = "d1f6a7d08056fc0ea76a0bfc34c528b280b518e588eaed5ad58ed618581925f8"
BASELINE = INTERIM / "baseline_audio_1500_001/audio_manifest.jsonl"
BASELINE_SHA256 = "10314d8645bf15420923678dd20d61a3a8cd9477358779f202fc9a1ecd1618dd"
TARGETS = {"train": 4000, "validation": 500, "test": 500}
HISTORICAL_TEST_SENTENCES = 75
SOURCES = {"MMS-TTS", "CosyVoice3"}
AUDIO_FIELDS = ("sentence_id", "sentence", "speaker_id", "real_audio_path")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def audio_fields(clip: dict, raw: Path) -> dict:
    return {
        "sentence_id": clip["sentence_id"],
        "sentence": clip["sentence"],
        "speaker_id": clip["client_id"],
        "real_audio_path": (raw / "clips" / clip["path"]).relative_to(ROOT).as_posix(),
    }


def load_pool() -> tuple[Path, dict, dict]:
    if sha256(PROVISIONAL) != PROVISIONAL_SHA256:
        raise ValueError("The provisional manifest differs from its pinned version.")
    provisional = read_jsonl(PROVISIONAL)
    anchors = {row["normalized_text"]: row for row in provisional}
    if len(provisional) != 1500 or len(anchors) != len(provisional):
        raise ValueError("Expected 1,500 distinct provisional texts.")

    raw = discover_root(ROOT / "data/raw/common_voice_27_sq")
    audit = read_json(ROOT / "reports/common_voice_27_sq_metadata_audit.json")
    for name in ("validated.tsv", "clip_durations.tsv"):
        if sha256(raw / name) != audit["files"][name]["sha256"]:
            raise ValueError(f"{name} differs from the Common Voice audit.")
    durations = duration_seconds(*read_tsv(raw / "clip_durations.tsv"))
    available = {path.name for path in (raw / "clips").glob("*.mp3") if path.is_file()}
    pool = defaultdict(list)
    for clip in read_tsv(raw / "validated.tsv")[1]:
        text = normalized_text(clip["sentence"])
        if (text and clip["sentence_id"].strip() and clip["client_id"].strip()
                and clip["path"] in available and durations.get(clip["path"], 0) > 0):
            pool[text].append(clip)
    if len(pool) != 6355 or sum(map(len, pool.values())) != 6374:
        raise ValueError("The technically audited pool has changed.")
    return raw, anchors, pool


def wav_candidate(source: str, path: Path, digest: str) -> dict:
    path = path.resolve()
    if not path.is_relative_to(INTERIM) or path.suffix.lower() != ".wav" or sha256(path) != digest:
        raise ValueError(f"Invalid WAV path or hash for {source}: {path.name}")
    return {"source": source, "path": path.relative_to(ROOT).as_posix(), "sha256": digest}


def load_candidates(anchors: dict) -> dict[str, list[dict]]:
    if sha256(BASELINE) != BASELINE_SHA256:
        raise ValueError("The baseline audio manifest differs from its pinned version.")
    baseline = {row["text_id"]: row for row in anchors.values() if row["baseline"]}
    candidates = defaultdict(dict)
    baseline_sources = Counter()
    for row in read_jsonl(BASELINE):
        parent = baseline[row["text_id"]]
        if any(row[field] != parent[field] for field in ("split", "sentence_id", "shared_test")):
            raise ValueError("The baseline sentence and audio manifests disagree.")
        source = row["source"]
        if source in SOURCES:
            key = parent["normalized_text"]
            baseline_sources[(key, source)] += 1
            candidates[key][source] = wav_candidate(source, ROOT / row["path"], row["sha256"])
        elif source == "Common Voice" and parent["shared_test"]:
            if row["path"] != parent["real_audio_path"] or sha256(ROOT / row["path"]) != row["sha256"]:
                raise ValueError("A historical Common Voice file differs from the baseline.")
    if len(baseline) != 500 or len(baseline_sources) != 1000 or set(baseline_sources.values()) != {1}:
        raise ValueError("Expected one baseline WAV per generator on each of 500 texts.")

    selected_path = INTERIM / "mms_tts_pilot_candidates/selected_texts.csv"
    selected = {row["candidate_id"]: row["original_text"] for row in read_csv(selected_path)}
    pilot = {row["pilot_text_id"]: row for row in anchors.values() if row["pilot_text_id"]}
    if len(selected) != 50 or selected.keys() != pilot.keys():
        raise ValueError("Expected the same 50 pilot IDs in both inputs.")
    mms = INTERIM / "mms_tts_pilot_batch_001"
    if sha256(selected_path) != read_json(mms / "config.json")["selected_texts_sha256"]:
        raise ValueError("The approved texts differ from the MMS-TTS pilot input.")

    def link_pilot(pilot_id, source, text, path, digest):
        anchor = pilot[pilot_id]
        if text != selected[pilot_id] or text != anchor["sentence"]:
            raise ValueError(f"Original text mismatch for {source} pilot {pilot_id}.")
        option = wav_candidate(source, path, digest)
        slots = candidates[anchor["normalized_text"]]
        if slots.setdefault(source, option)["sha256"] != digest:
            raise ValueError(f"The baseline and pilot WAV bytes differ for {source} {pilot_id}.")

    mms_results = read_csv(mms / "results.csv")
    if len(mms_results) != 50 or {row["candidate_id"] for row in mms_results} != selected.keys():
        raise ValueError("The MMS-TTS pilot result IDs differ from the approved IDs.")
    for row in mms_results:
        path = mms / row["audio_path"]
        metadata = read_json(path.with_name("metadata.json"))
        if (row["generation_status"] != "success" or metadata["candidate_id"] != row["candidate_id"]
                or row["wav_sha256"] != metadata["wav_sha256"]):
            raise ValueError("MMS-TTS pilot metadata and result differ.")
        link_pilot(row["candidate_id"], "MMS-TTS", metadata["original_text"], path, row["wav_sha256"])

    cosy_rows, cosy_paths, _ = load_batch()
    cosy_report = INTERIM / "cosyvoice3_albanian_pilot/local_cpu_batch_001/result.json"
    cosy_hashes = {row["text_id"]: row["sha256"] for row in read_json(cosy_report)["samples"]}
    for row in cosy_rows:
        link_pilot(row["text_id"], "CosyVoice3", row["text"], cosy_paths[row["audio"]],
                   cosy_hashes[row["text_id"]])
    if len(candidates) != 530 or any(options.keys() != SOURCES for options in candidates.values()):
        raise ValueError("Expected two alternatives on each of 530 reusable texts.")
    return {text: [options[source] for source in sorted(SOURCES)] for text, options in candidates.items()}


def rank(clip: dict) -> tuple:
    return int(clip["down_votes"]), -int(clip["up_votes"]), clip["path"]


def choose_representatives(raw: Path, anchors: dict, pool: dict) -> dict:
    chosen = {}
    for text, clips in pool.items():
        if text in anchors:
            match, = (clip for clip in clips if audio_fields(clip, raw) ==
                      {field: anchors[text][field] for field in AUDIO_FIELDS})
            chosen[text] = match
        else:
            chosen[text] = min(clips, key=rank)

    dominant = Counter(clip["client_id"] for clip in chosen.values()).most_common(1)[0][0]
    for text, clips in pool.items():
        if text not in anchors and chosen[text]["client_id"] == dominant:
            alternatives = [clip for clip in clips if clip["client_id"] != dominant]
            if alternatives:
                chosen[text] = min(alternatives, key=rank)
    return chosen


def solve(anchors: dict, pool: dict, representatives: dict) -> dict[str, list[tuple]]:
    by_speaker = defaultdict(list)
    for text, clip in representatives.items():
        by_speaker[clip["client_id"]].append((text, clip))
    speakers = sorted(by_speaker)
    minimum = Counter(row["speaker_id"] for row in anchors.values())
    historic = {row["speaker_id"] for row in anchors.values() if row["shared_test"]}
    pilot = {clip["client_id"] for text, row in anchors.items() if row["pilot_text_id"] for clip in pool[text]}
    old_baseline = Counter(row["speaker_id"] for row in anchors.values()
                           if row["baseline"] and not row["shared_test"])

    # For each speaker/split pair the first block assigns the split, the second counts retained clips.
    width = len(TARGETS)
    pairs = width * len(speakers)
    peak = 2 * pairs
    matrix = lil_matrix((8 * len(speakers) + width, peak + 1))
    lhs = np.full(matrix.shape[0], -np.inf)
    rhs = np.full(matrix.shape[0], np.inf)
    lower = np.zeros(peak + 1)
    upper = np.full(peak + 1, np.inf)
    upper[:pairs] = 1
    fresh_objective = np.zeros(peak + 1)
    row = 0
    for i, speaker in enumerate(speakers):
        first = width * i
        matrix[row, first:first + width] = 1
        lhs[row] = rhs[row] = 1
        row += 1
        if speaker in historic:
            lower[first + 2] = 1
        if speaker in pilot:
            lower[first] = 1
        fresh_objective[first + 2] = old_baseline[speaker]
        for split in range(width):
            assignment = first + split
            count = pairs + assignment
            matrix[row, count] = 1
            matrix[row, assignment] = -len(by_speaker[speaker])
            rhs[row] = 0
            row += 1
            matrix[row, count] = 1
            matrix[row, assignment] = -minimum[speaker]
            lhs[row] = 0
            row += 1
        matrix[row, pairs + first] = 1
        matrix[row, peak] = -1
        rhs[row] = 0
        row += 1
    for split, target in enumerate(TARGETS.values()):
        matrix[row + split, pairs + split:peak:width] = 1
        lhs[row + split] = rhs[row + split] = target

    constraints = LinearConstraint(matrix.tocsc(), lhs, rhs)
    integral = np.ones(peak + 1)
    objective = np.zeros(peak + 1)
    objective[peak] = 1
    first_pass = milp(objective, integrality=integral, bounds=Bounds(lower, upper), constraints=constraints)
    if not first_pass.success:
        raise ValueError(f"Could not minimize concentration: {first_pass.message}")
    upper[peak] = round(first_pass.x[peak])
    second_pass = milp(fresh_objective, integrality=integral, bounds=Bounds(lower, upper), constraints=constraints)
    if not second_pass.success:
        raise ValueError(f"Could not maximize baseline-unseen test texts: {second_pass.message}")

    result = {split: [] for split in TARGETS}
    for i, speaker in enumerate(speakers):
        items = sorted(by_speaker[speaker], key=lambda entry: (entry[0] not in anchors, rank(entry[1])))
        for k, split in enumerate(TARGETS):
            count = round(second_pass.x[pairs + width * i + k])
            result[split].extend(items[:count])
    return result


def build(raw: Path, anchors: dict, pool: dict, candidates: dict) -> list[dict]:
    groups = solve(anchors, pool, choose_representatives(raw, anchors, pool))
    return [
        {
            **audio_fields(clip, raw),
            "normalized_text": text,
            "split": split,
            "historical_test": anchors.get(text, {}).get("shared_test", False),
            "reusable_wav_candidates": candidates.get(text, []),
        }
        for split, group in groups.items()
        for text, clip in sorted(group, key=lambda entry: entry[0])
    ]


def verify(rows: list[dict], raw: Path, anchors: dict, pool: dict, candidates: dict) -> dict:
    counts = Counter()
    speakers = {split: Counter() for split in TARGETS}
    reused = Counter()
    texts = {}
    historical_test = 0
    other_baseline_test = 0
    for row in rows:
        text, split, speaker = row["normalized_text"], row["split"], row["speaker_id"]
        if split not in TARGETS or text in texts or text != normalized_text(row["sentence"]):
            raise ValueError("Duplicate or incorrectly normalized text, or invalid split.")
        fields = {field: row[field] for field in AUDIO_FIELDS}
        if not any(fields == audio_fields(clip, raw) for clip in pool.get(text, ())):
            raise ValueError("The real clip does not match eligible Common Voice metadata.")
        anchor = anchors.get(text, {})
        is_historical = anchor.get("shared_test", False)
        if row["historical_test"] is not is_historical or (is_historical and split != "test"):
            raise ValueError("The historical baseline test was not preserved in test.")
        if anchor and fields != {field: anchor[field] for field in AUDIO_FIELDS}:
            raise ValueError("A provisional real clip or its metadata changed.")
        if anchor.get("pilot_text_id") and split != "train":
            raise ValueError("A pilot text is outside train.")
        if row["reusable_wav_candidates"] != candidates.get(text, []):
            raise ValueError("WAV candidates differ from the verified inventory.")
        texts[text] = split
        counts[split] += 1
        speakers[split][speaker] += 1
        reused[split] += bool(row["reusable_wav_candidates"])
        historical_test += int(is_historical)
        other_baseline_test += int(split == "test" and anchor.get("baseline", False) and not is_historical)

    for left, right in combinations(TARGETS, 2):
        if speakers[left].keys() & speakers[right].keys():
            raise ValueError(f"Speaker overlap between {left} and {right}.")
    pilot_speakers = {clip["client_id"] for text, row in anchors.items()
                      if row["pilot_text_id"] for clip in pool[text]}
    if (counts != TARGETS or not anchors.keys() <= texts.keys()
            or historical_test != HISTORICAL_TEST_SENTENCES
            or not pilot_speakers <= speakers["train"].keys()
            or sum(reused.values()) != len(candidates)):
        raise ValueError("Split sizes, anchors, historical test, pilot speakers or WAV coverage differ.")
    return {
        "sentences": dict(counts),
        "speakers": {split: len(counts) for split, counts in speakers.items()},
        "reusable_wav_sentences": dict(reused),
        "dominant_train_speaker_clips": max(speakers["train"].values()),
        "historical_test_sentences": historical_test,
        "test_sentences_seen_elsewhere_in_baseline": other_baseline_test,
        "test_sentences_unseen_in_baseline": TARGETS["test"] - historical_test - other_baseline_test,
        "cross_split_normalized_text_overlaps": 0,
        "cross_split_speaker_id_overlaps": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--verify", action="store_true", help="Validate an existing manifest from disk.")
    args = parser.parse_args()
    if not args.verify and args.output.exists():
        parser.error("Output already exists. Use --verify or choose a new --output path.")
    try:
        raw, anchors, pool = load_pool()
        candidates = load_candidates(anchors)
        if not args.verify:
            rows = build(raw, anchors, pool, candidates)
            verify(rows, raw, anchors, pool, candidates)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x", encoding="utf-8", newline="\n") as stream:
                for row in rows:
                    stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        summary = verify(read_jsonl(args.output), raw, anchors, pool, candidates)
        print(json.dumps({"sha256": sha256(args.output), **summary}, indent=2))
    except (KeyError, OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
