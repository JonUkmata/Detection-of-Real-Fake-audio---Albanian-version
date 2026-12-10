"""Diagnose saved seed-42 masked CNN decisions using v1 validation audio only."""
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import random

import numpy as np
import soundfile as sf

from scripts.audio_features import SAMPLE_RATE, load_mono_16khz
from scripts.audit_v1_cnn_errors import ENERGY_DB_BELOW_PEAK, ENERGY_FRAME, EXPECTED_COUNTS, MANIFEST_HASH
from scripts.baseline_cnn import PROJECT_ROOT
from scripts.build_v1_cnn_manifest import MANIFEST, json_bytes, sha256_file, write_file

RUN = Path("runs/v1_cnn_masked_gemini_seed42")
OUTPUT = RUN / "validation_diagnostics"
MODELS = ("control_no_gemini", "with_gemini")
CATEGORIES = ("both_correct", "real_wrong_only", "mms_wrong_only", "both_wrong")
DESCRIPTORS = ("duration_s", "active_s", "active_fraction", "internal_pause_s", "pause_count",
               "edge_quiet_s", "rms_dbfs", "active_rms_dbfs", "near_clip")
ABSOLUTE_GATE_DBFS = -50
MIN_PAUSE_S = 0.20
NEAR_CLIP = 0.999


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_jsonl(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def load_inputs(root):
    comparison = json.loads((root / RUN / "comparison.json").read_bytes())
    require(comparison["status"] == "verified" and comparison["test_audio_decoded"] == 0
            and set(comparison["arms"]) == set(MODELS), "Expected the verified seed-42 comparison")
    require(sha256_file(root / MANIFEST) == MANIFEST_HASH, "Original v1 manifest hash differs")
    rows = [row for row in load_jsonl(root / MANIFEST) if row["split"] == "validation"]
    serialized = b"".join((json.dumps(row, ensure_ascii=False) + "\n").encode() for row in rows)
    require(sha256(serialized).hexdigest() == comparison["validation_rows_sha256"]
            and Counter(row["source"] for row in rows) == EXPECTED_COUNTS
            and len({row["path"] for row in rows}) == 900, "Unexpected validation membership or order")

    metadata = {}
    for name, arm in comparison["arms"].items():
        checkpoint = root / arm["checkpoint"]
        predictions = root / arm["run"] / "validation_predictions.jsonl"
        evidence = arm["verification"]
        selected = arm["selected"]
        threshold = selected["threshold"]
        require(arm["configuration"]["seed"] == 42 and sha256_file(checkpoint) == evidence["checkpoint_sha256"]
                and sha256_file(predictions) == evidence["predictions_sha256"], f"Saved evidence changed for {name}")
        counts = Counter()
        for row, pred in zip(rows, load_jsonl(predictions), strict=True):
            require(all(row[key] == pred[key] for key in ("sentence_id", "path", "label", "source", "sha256")),
                    f"Prediction does not match validation manifest: {pred['path']}")
            score = pred["score_ai"]
            guess = "AI" if score >= threshold else "njeri"
            require(0 <= score <= 1 and guess == pred["prediction"], f"Decision differs from archive: {pred['path']}")
            row[f"{name}_score"] = score
            row[f"{name}_wrong"] = row["label"] != guess
            counts[row["label"], guess] += 1
        matrix = [[counts[a, b] for b in ("njeri", "AI")] for a in ("njeri", "AI")]
        require(matrix == selected["confusion_matrix"], f"Confusion matrix differs for {name}")
        metadata[name] = {"threshold": threshold, "epoch": selected["epoch"], "confusion_matrix": matrix,
                          "checkpoint_sha256": evidence["checkpoint_sha256"],
                          "predictions_sha256": evidence["predictions_sha256"]}
    return rows, metadata, comparison["validation_rows_sha256"]


def to_dbfs(power):
    return float(10 * np.log10(max(power, 1e-12)))


def acoustic_features(waveform, native, native_rate):
    """Measure activity from frame energy and near clipping before downmix/resampling."""
    require(len(waveform) > 0 and native.size > 0 and np.isfinite(waveform).all()
            and np.isfinite(native).all(), "Invalid audio")
    starts = np.arange(0, len(waveform), ENERGY_FRAME)
    widths = np.diff(np.r_[starts, len(waveform)])
    powers = np.add.reduceat(np.square(waveform, dtype=np.float64), starts) / widths
    gate = max(powers.max() * 10 ** (-ENERGY_DB_BELOW_PEAK / 10), 10 ** (ABSOLUTE_GATE_DBFS / 10))
    active = powers > gate
    active_samples = int(widths[active].sum())
    hits = np.flatnonzero(active)
    quiet_run_samples = []
    if len(hits):
        offsets = np.r_[starts, len(waveform)]
        quiet_run_samples = [int(offsets[right] - offsets[left + 1]) for left, right in zip(hits[:-1], hits[1:])
                             if offsets[right] - offsets[left + 1] >= MIN_PAUSE_S * SAMPLE_RATE]
        edge_quiet = int(offsets[hits[0]] + len(waveform) - offsets[hits[-1] + 1])
    else:
        edge_quiet = len(waveform)
    near_clipped = int((np.abs(native) >= NEAR_CLIP).sum())
    return {
        "duration_s": len(native) / native_rate, "active_s": active_samples / SAMPLE_RATE,
        "active_fraction": active_samples / len(waveform), "pause_count": len(quiet_run_samples),
        "internal_pause_s": sum(quiet_run_samples) / SAMPLE_RATE, "edge_quiet_s": edge_quiet / SAMPLE_RATE,
        "rms_dbfs": to_dbfs(np.average(powers, weights=widths)),
        "active_rms_dbfs": to_dbfs(np.average(powers[active], weights=widths[active])) if active_samples else None,
        "near_clip": bool(near_clipped), "near_clip_fraction": near_clipped / native.size,
    }


def decode(row, root):
    path = root / row["path"]
    require(sha256_file(path) == row["sha256"], f"Audio hash mismatch: {row['path']}")
    with sf.SoundFile(path) as stream:
        rate = stream.samplerate
        require((stream.frames, rate) == (row["source_frames"], row["source_sample_rate"]),
                f"Audio header differs: {row['path']}")
        native = stream.read(dtype="float32", always_2d=True)
    # MP3 header duration may include samples omitted by the decoder.
    mono, _ = load_mono_16khz(path)
    return acoustic_features(mono, native, rate)


def outcome(real_wrong, ai_wrong):
    return CATEGORIES[int(real_wrong) + 2 * int(ai_wrong)]


def make_pairs(rows, *, models=MODELS):
    groups = defaultdict(dict)
    for row in rows:
        if row["pair_generator"] == "MMS-TTS":
            require(row["source"] not in groups[row["sentence_id"]], "Duplicate source within an MMS-TTS pair")
            groups[row["sentence_id"]][row["source"]] = row
    require(len(groups) == 150, "Expected 150 MMS-TTS sentence pairs")
    pairs = []
    for sentence, arm in groups.items():
        require(arm.keys() == {"Common Voice", "MMS-TTS"}, f"Unexpected pair: {sentence}")
        real, ai = arm["Common Voice"], arm["MMS-TTS"]
        require(real["text"] == ai["text"] and real["normalized_text"] == ai["normalized_text"],
                f"Pair text differs: {sentence}")
        pair = {"sentence_id": sentence, "text": real["text"], "real_path": real["path"], "mms_path": ai["path"],
                "real_duration_s": real["duration_s"], "mms_duration_s": ai["duration_s"]}
        for model in models:
            real_score, ai_score = real[f"{model}_score"], ai[f"{model}_score"]
            pair.update({f"{model}_real_score": real_score, f"{model}_mms_score": ai_score,
                         f"{model}_outcome": outcome(real[f"{model}_wrong"], ai[f"{model}_wrong"]),
                         f"{model}_score_gap": ai_score - real_score})
        pairs.append(pair)
    return pairs


def measure_groups(rows, *, models=MODELS, descriptors=DESCRIPTORS):
    source_groups = defaultdict(list)
    for row in rows:
        source_groups[row["source"]].append(row)
    comparisons, bins, stratified = [], {}, []
    for source, group in source_groups.items():
        cutoffs = list(map(float, np.quantile([row["duration_s"] for row in group], [0.25, 0.50, 0.75])))
        bins[source] = cutoffs
        for row in group:
            row["duration_quartile"] = int(np.searchsorted(cutoffs, row["duration_s"], side="right")) + 1
        for stratum in ("all", 1, 2, 3, 4):
            items = [row for row in group if stratum == "all" or row["duration_quartile"] == stratum]
            for model in models:
                wrong = [row for row in items if row[f"{model}_wrong"]]
                correct = [row for row in items if not row[f"{model}_wrong"]]
                base = {"model": model, "source": source, "duration_quartile": stratum}
                summary = {**base, "n": len(items), "errors": len(wrong),
                           "error_rate": len(wrong) / len(items) if items else None}
                for descriptor in descriptors:
                    for name, subset in (("correct", correct), ("wrong", wrong)):
                        values = [row[descriptor] for row in subset if row[descriptor] is not None]
                        summary[f"{name}_{descriptor}"] = (float(np.median(values)) if descriptor != "near_clip"
                                                              else sum(values)) if values else None
                    if not items:
                        continue
                    measured = [row for row in items if row[descriptor] is not None]
                    if not measured:
                        continue
                    split = 0 if descriptor == "near_clip" else float(np.median([row[descriptor] for row in measured]))
                    for band in ("low", "high"):
                        subset = [row for row in measured if (row[descriptor] > split) == (band == "high")]
                        errors = sum(row[f"{model}_wrong"] for row in subset)
                        stratified.append({**base, "feature": descriptor, "median_or_binary_cutoff": split, "band": band,
                                           "n": len(subset), "errors": errors,
                                           "error_rate": errors / len(subset) if subset else None})
                comparisons.append(summary)
    return comparisons, stratified, bins


def speaker_analysis(rows):
    real = [row for row in rows if row["source"] == "Common Voice"]
    groups = defaultdict(list)
    for row in real:
        groups[row["speaker_id"]].append(row)
    speakers = []
    for model in MODELS:
        by_length = {i: [row for row in real if row["duration_quartile"] == i] for i in range(1, 5)}
        rates = {i: sum(row[f"{model}_wrong"] for row in group) / len(group)
                 for i, group in by_length.items() if group}
        for speaker_id, group in sorted(groups.items()):
            errors = sum(row[f"{model}_wrong"] for row in group)
            quartiles = {}
            for i in range(1, 5):
                subset = [row for row in group if row["duration_quartile"] == i]
                quartiles.update({f"q{i}_n": len(subset), f"q{i}_errors": sum(row[f"{model}_wrong"] for row in subset)})
            speakers.append({"model": model, "speaker_id": speaker_id, "n": len(group), "errors": errors,
                             "error_rate": errors / len(group),
                             "expected_errors_at_duration_bin_rates": sum(rates[row["duration_quartile"]] for row in group),
                             **quartiles})
    return speakers


def write_csv(path, rows):
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    write_file(path, stream.getvalue().encode("utf-8-sig"), replace=True)


def select_listening_pairs(pairs):
    def center(pair):
        return pair["real_duration_s"] + pair["mms_duration_s"], pair["sentence_id"]

    correct = [p for p in pairs if all(p[f"{model}_outcome"] == "both_correct" for model in MODELS)]
    chosen = {}
    for category in CATEGORIES[1:]:
        candidates = [p for p in pairs if all(p[f"{model}_outcome"] == category for model in MODELS)]
        if candidates:
            ordered = sorted(candidates, key=center)
            chosen[ordered[len(ordered) // 2]["sentence_id"]] = ordered[len(ordered) // 2]
    changed = sorted((p for p in pairs if p[f"{MODELS[0]}_outcome"] != p[f"{MODELS[1]}_outcome"]), key=center)
    if changed:
        chosen[changed[len(changed) // 2]["sentence_id"]] = changed[len(changed) // 2]
    for example in list(chosen.values()):
        matching = [p for p in correct if p["sentence_id"] not in chosen]
        if matching:
            control = min(matching, key=lambda p: (
                abs(p["real_duration_s"] - example["real_duration_s"])
                + abs(p["mms_duration_s"] - example["mms_duration_s"]), p["sentence_id"]))
            chosen[control["sentence_id"]] = control
    result = list(chosen.values())
    random.Random(42).shuffle(result)
    return result


def write_listening(root, output, pairs):
    assets = output / "ab_audio"
    assets.mkdir(exist_ok=True)
    page_data, key = [], []
    rng = random.Random(42)
    for index, pair in enumerate(select_listening_pairs(pairs), 1):
        pair_name = f"{index:02d}"
        sources = ["real", "mms"]
        rng.shuffle(sources)
        page_data.append({"id": pair_name, "text": pair["text"]})
        for slot, source in zip(("A", "B"), sources, strict=True):
            name = f"{pair_name}-{slot}.wav"
            waveform, _ = load_mono_16khz(root / pair[f"{source}_path"])
            sf.write(assets / name, waveform, SAMPLE_RATE, subtype="FLOAT")
            key.append({"pair": pair_name, "slot": slot, "source": source, "original_path": pair[f"{source}_path"], **pair})
    write_csv(output / "listening_key.csv", key)
    template = Path(__file__).with_name("masked_cnn_ab_review.html").read_text(encoding="utf-8")
    data = json.dumps(page_data, ensure_ascii=False).replace("<", "\\u003c")
    write_file(output / "review.html", template.replace("__PAIRS__", data).encode(), replace=True)
    return len(page_data)


def main(root=PROJECT_ROOT):
    output = root / OUTPUT
    output.mkdir(parents=True, exist_ok=True)
    rows, metadata, digest = load_inputs(root)
    for row in rows:
        row.update(decode(row, root))
    pairs = make_pairs(rows)
    comparisons, stratified, bins = measure_groups(rows)
    speakers = speaker_analysis(rows)
    pair_results = {}
    for model in MODELS:
        outcomes = Counter(pair[f"{model}_outcome"] for pair in pairs)
        gaps = np.asarray([pair[f"{model}_score_gap"] for pair in pairs])
        pair_results[model] = {"outcomes": {category: outcomes[category] for category in CATEGORIES},
                               "mms_score_higher": int((gaps > 0).sum()), "ties": int((gaps == 0).sum()),
                               "real_score_higher": int((gaps < 0).sum()), "median_mms_minus_real_score": float(np.median(gaps))}
    for name, records in (("per_clip", rows), ("mms_pairs", pairs), ("acoustic_groups", comparisons),
                          ("stratified_error_rates", stratified), ("common_voice_speakers", speakers)):
        write_csv(output / f"{name}.csv", records)
    listen_count = write_listening(root, output, pairs)
    summary = {
        "validation_examples": len(rows), "validation_rows_sha256": digest, "test_audio_decoded": 0,
        "models": metadata, "mms_pairs": pair_results, "duration_quartile_cutoffs_s": bins,
        "common_voice_speakers": len({row["speaker_id"] for row in speakers}), "listening_pairs": listen_count,
        "acoustic_definition": {
            "active": "Nonoverlapping 20ms RMS above both -50 dBFS and 40 dB below the clip peak frame RMS.",
            "internal_pause": "Consecutive inactive frames >= 200ms between two active frames.",
            "edge_quiet": "Leading plus trailing inactive samples.",
            "energy": "Whole and active-only mono 16 kHz RMS in dBFS.",
            "near_clip": "At least one native channel sample >= 0.999 absolute amplitude; proxy, not proof.",
            "strata": "Source-specific duration quartiles; low <= within-group median; near_clip false vs true.",
        },
    }
    write_file(output / "summary.json", json_bytes(summary), replace=True)
    print(json.dumps(summary, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main()
