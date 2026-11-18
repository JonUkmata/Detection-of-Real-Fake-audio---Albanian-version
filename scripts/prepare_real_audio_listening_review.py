"""Prepare an ignored, local review page; never play or rewrite audio.

Run: python -B -m scripts.prepare_real_audio_listening_review
The notebook imports only the pure manifest/export validators below.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess

from scripts.audit_common_voice import discover_root, read_tsv, sha256


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = PROJECT_ROOT / "data/interim/real_audio_listening_review_001"
ANSWERS = ("matches", "differs", "uncertain")


def manifest_text(payload: dict) -> str:
    """One canonical representation for the file, HTML and SHA-256."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).replace("<", "\\u003c")


def manifest_hash(payload: dict) -> str:
    return hashlib.sha256(manifest_text(payload).encode("utf-8")).hexdigest()


def validate_manifest(manifest: dict) -> dict:
    payload = manifest["payload"]
    if manifest["sha256"] != manifest_hash(payload) or payload["schema_version"] != 1:
        raise ValueError("Manifest hash/version mismatch.")
    rows = payload["recordings"]
    if len(rows) != 51 or len({r["recording_id"] for r in rows}) != 51:
        raise ValueError("Expected 51 unique recording IDs.")
    if len({r["audio_path"] for r in rows}) != 51 or len({r["candidate_id"] for r in rows}) != 50:
        raise ValueError("Expected 51 unique paths and 50 text groups.")
    for row in rows:
        path = Path(row["audio_path"])
        if path.is_absolute() or ":" in row["audio_path"] or ".." in path.parts:
            raise ValueError("Unsafe relative audio path.")
        if not isinstance(row["original_text"], str) or not row["original_text"].strip():
            raise ValueError("Missing original transcript.")
    return payload


def validate_export(data: dict, manifest: dict) -> list[dict]:
    """Reject missing, duplicated, reordered or mismatched identities and invalid answers."""
    payload = validate_manifest(manifest)
    if data["schema_version"] != 1 or data["manifest_sha256"] != manifest["sha256"]:
        raise ValueError("Export belongs to another manifest/version.")
    rows = data["rows"]
    expected = [(r["recording_id"], r["candidate_id"]) for r in payload["recordings"]]
    if [(r["recording_id"], r["candidate_id"]) for r in rows] != expected:
        raise ValueError("Export must match all 51 identities and their order.")
    fields = {"recording_id", "candidate_id", "review_status", "answer", "note", "playback_error"}
    for row in rows:
        if set(row) != fields or not isinstance(row["note"], str) or type(row["playback_error"]) is not bool:
            raise ValueError("Invalid export fields/types.")
        if row["review_status"] == "pending":
            if row["answer"] != "":
                raise ValueError("Pending row has an answer.")
        elif row["review_status"] == "reviewed":
            if row["answer"] not in ANSWERS:
                raise ValueError("Reviewed row requires an answer.")
            if row["answer"] != "matches" and not row["note"].strip():
                raise ValueError("A difference or uncertainty requires a note.")
        else:
            raise ValueError("Unknown review status.")
    return rows


def prepare(output: Path) -> dict:
    # Import existing linkage validation only here; no audio inspection is called.
    from scripts.audit_real_pilot_audio import resolve_recordings

    output = output.resolve()
    if output.exists():
        raise FileExistsError("Output exists; preserve existing progress and artifacts.")
    if not output.is_relative_to(PROJECT_ROOT / "data/interim"):
        raise ValueError("Use an ignored directory under data/interim.")
    if subprocess.run(["git", "check-ignore", "--quiet", "--", str(output.relative_to(PROJECT_ROOT) / "index.html")], cwd=PROJECT_ROOT).returncode:
        raise ValueError("The local review output must be ignored.")
    base = PROJECT_ROOT / "data/interim/mms_tts_pilot_candidates"
    root = discover_root(PROJECT_ROOT / "data/raw/common_voice_27_sq")
    sources = [base / "selected_texts.csv", base / "provenance.json", root / "validated.tsv",
               PROJECT_ROOT / "data/interim/real_pilot_audio_audit_001/audit.json"]
    before = {p.relative_to(PROJECT_ROOT).as_posix(): sha256(p) for p in sources}
    with sources[0].open(encoding="utf-8-sig", newline="") as stream:
        selected = list(csv.DictReader(stream))
    provenance = json.loads(sources[1].read_text(encoding="utf-8-sig"))
    _, validated = read_tsv(sources[2])
    links = resolve_recordings(selected, provenance, validated)
    audit = json.loads(sources[3].read_text(encoding="utf-8-sig"))
    historical = {(r["candidate_id"], r["clip_path"]): r for r in audit["recordings"]}
    if len(historical) != len(links) or set(historical) != {(r["candidate_id"], r["clip_path"]) for r in links}:
        raise ValueError("Technical audit/provenance links differ.")
    for relative, digest in before.items():
        if relative in audit["manifest_sha256_before"] and audit["manifest_sha256_before"][relative] != digest:
            raise ValueError("Source manifest differs from technical audit.")
    by_path = {r["path"]: r for r in validated}
    rows = []
    for link in links:
        path = (root / "clips" / link["clip_path"]).resolve()
        if not path.is_relative_to((root / "clips").resolve()) or not path.is_file():
            raise ValueError("Linked audio missing or outside clips directory.")
        identity = link["candidate_id"] + "\0" + link["clip_path"]
        rows.append({"recording_id": "real-" + hashlib.sha256(identity.encode()).hexdigest(),
                     "candidate_id": link["candidate_id"],
                     "audio_path": path.relative_to(PROJECT_ROOT).as_posix(),
                     "original_text": by_path[link["clip_path"]]["sentence"]})
    payload = {"schema_version": 1, "source_sha256": before, "recordings": rows,
               "ordering": "selected CSV order, then existing provenance recording order"}
    manifest = {"sha256": manifest_hash(payload), "payload": payload}
    validate_manifest(manifest)
    template = Path(__file__).with_name("real_audio_listening_review.html").read_text(encoding="utf-8")
    page = template.replace("__MANIFEST_JSON__", manifest_text(payload)).replace("__MANIFEST_SHA256__", manifest["sha256"])
    if before != {p.relative_to(PROJECT_ROOT).as_posix(): sha256(p) for p in sources}:
        raise ValueError("Inputs changed during preparation.")
    output.mkdir(parents=True, exist_ok=False)
    with (output / "manifest.json").open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(manifest, ensure_ascii=True, indent=2) + "\n")
    with (output / "index.html").open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(page)
    return {"groups": 50, "recordings": len(rows), "manifest_sha256": manifest["sha256"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-directory", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    print(json.dumps(prepare(args.output_directory), indent=2))


if __name__ == "__main__":
    main()
