"""Compare real false alarms at fixed caps and at equal synthetic recall."""

from collections import Counter
import json
from math import inf, isfinite, nextafter

from scripts.compare_aasist_validation import ROOT, require
from scripts.train_band_stats_cnn import OUTPUT
from scripts.train_masked_cnn_gemini import frozen_jsonl, read_json
from scripts.train_masked_cnn_mms_weighted import VALIDATION_COUNTS, scores_at_false_alarm_cap

MODELS = ("candidate", "weighted", "verispoof")
CAPS = (0, 5, 11, 15, 30, 45, 65)
WEIGHTED_RECALL_TARGET = 395


def measure(rows, threshold):
    """Count decisions directly from saved scores and labels."""
    false_alarms = 0
    hits = Counter()
    for row in rows:
        if row["score_ai"] >= threshold:
            if row["label"] == "AI":
                hits[row["source"]] += 1
            else:
                false_alarms += 1
    synthetic_total = sum(VALIDATION_COUNTS.values()) - VALIDATION_COUNTS["Common Voice"]
    synthetic_detected = hits.total()
    return {
        "false_alarms": false_alarms,
        "real_total": VALIDATION_COUNTS["Common Voice"],
        "synthetic_detected": synthetic_detected,
        "synthetic_total": synthetic_total,
        "synthetic_recall": synthetic_detected / synthetic_total,
        "synthetic_detected_by_generator": {source: hits[source] for source in VALIDATION_COUNTS
                                           if source != "Common Voice"},
    }


def summarize(paired, summary):
    require(Counter(row["source"] for row in paired) == VALIDATION_COUNTS
            and len({(row["sentence_id"], row["source"]) for row in paired}) == len(paired)
            and all(row["label"] == ("njeri" if row["source"] == "Common Voice" else "AI") for row in paired),
            "Paired validation composition differs from protocol.")
    models = {}
    for name in MODELS:
        rows = [{**row, "score_ai": row[f"{name}_score_ai"]} for row in paired]
        require(all(isfinite(row["score_ai"]) for row in rows), f"Nonfinite {name} score.")
        archived = summary["models"][name]
        archived_counts = measure(rows, archived["threshold"])
        require(archived_counts["false_alarms"] == archived["common_voice_false_alarms"]
                and all(archived_counts["synthetic_detected_by_generator"][source] == recall["detected"]
                        for source, recall in archived["recall_by_generator"].items()),
                f"Archived {name} checkpoint metrics do not match saved scores.")

        caps = {}
        for cap in CAPS:
            point = scores_at_false_alarm_cap(rows, cap)
            threshold = point["threshold"]
            counts = measure(rows, threshold)
            predecessor_counts = measure(rows, nextafter(threshold, -inf))
            require(counts["false_alarms"] == point["common_voice_false_alarms"] <= cap
                    < predecessor_counts["false_alarms"] == point["false_alarms_at_immediately_lower_threshold"]
                    and counts["synthetic_detected"] == point["confusion_matrix"][1][1],
                    f"{name} decision recount failed at cap {cap}.")
            caps[str(cap)] = {
                "threshold": threshold,
                "false_alarms_at_immediately_lower_threshold": predecessor_counts["false_alarms"],
                **counts,
            }

        descending_synthetic = sorted((row["score_ai"] for row in rows if row["label"] == "AI"), reverse=True)
        threshold = descending_synthetic[WEIGHTED_RECALL_TARGET - 1]
        equal_recall = measure(rows, threshold)
        higher = measure(rows, nextafter(threshold, inf))
        require(equal_recall["synthetic_detected"] >= WEIGHTED_RECALL_TARGET
                > higher["synthetic_detected"],
                f"{name} threshold is not maximal for the matched recall target.")
        models[name] = {
            "fixed_false_alarm_caps": caps,
            "minimum_false_alarms_at_weighted_recall": {"threshold": threshold, **equal_recall},
        }
    require(models["weighted"]["fixed_false_alarm_caps"]["65"]["synthetic_detected"] == WEIGHTED_RECALL_TARGET,
            "The fixed recall target no longer matches the archived weighted CNN at cap 65.")
    return {
        "scope": "exploratory same-validation threshold selection and evaluation",
        "paired_predictions_sha256": summary["paired_predictions_sha256"],
        "verified_clips": len(paired),
        "matched_synthetic_detected_target": WEIGHTED_RECALL_TARGET,
        "models": models,
    }


def main():
    run = ROOT / OUTPUT
    summary = read_json(run / "summary.json")
    paired = frozen_jsonl(run / "paired_predictions.jsonl", summary["paired_predictions_sha256"])
    report = summarize(paired, summary)
    output = run / "real_voice_tradeoff.json"
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"Verified real-voice tradeoff saved to {output}.")


if __name__ == "__main__":
    main()
